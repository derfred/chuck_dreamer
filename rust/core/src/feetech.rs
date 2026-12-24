//! Budgeted measurement of the SO-101's six STS3215 servos.
//!
//! The control table puts position, velocity, load, voltage and temperature in
//! one contiguous span. A sync-read costs mostly round trips rather than
//! payload, so that span is read in a single transaction, every tick; only the
//! motor current sits elsewhere and needs a second one, which is decimated and
//! skipped when the budget is short. Both transactions measure their own cost,
//! so the schedule fits whatever adapter is plugged in.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use thiserror::Error;

use crate::channel::lock;
use crate::clock;
use crate::state::{ControlState, faults};

pub const N_SERVOS: usize = 6;

#[derive(Debug, Clone, Error, PartialEq)]
pub enum BusError {
    /// The bus or servo can never serve this read, as opposed to a glitch.
    #[error("{0}")]
    Unsupported(String),
    #[error("{0}")]
    Failed(String),
}

/// The six servos in follower order, over whatever carries the bytes.
pub trait ServoBus: Send {
    /// `len` bytes from `addr` of every servo, in one transaction.
    fn read_block(&mut self, addr: u8, len: u8) -> Result<Vec<Vec<u8>>, BusError>;
    /// Position counts to radians, by the arm's calibration.
    fn to_radians(&mut self, counts: &[i32]) -> Result<Vec<f64>, BusError>;
    /// Positions in radians by themselves, for a bus without block reads.
    fn read_positions(&mut self) -> Result<Vec<f64>, BusError>;
    fn write_positions(&mut self, q: &[f64]) -> Result<(), BusError>;
    /// Let the arm go limp.
    fn disable_torque(&mut self) -> Result<(), BusError>;
}

/// One register within a block, as the STS3215 lays it out. A transport must
/// refuse a block whose registers differ on the servo it talks to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Register {
    /// As rustypot's servo definition spells it.
    pub name: &'static str,
    pub addr: u8,
    pub size: u8,
    /// Bit that carries the sign over a magnitude; `None`: unsigned.
    pub sign_bit: Option<u8>,
}

const fn reg(name: &'static str, addr: u8, size: u8, sign_bit: Option<u8>) -> Register {
    Register {
        name,
        addr,
        size,
        sign_bit,
    }
}

const POSITION: Register = reg("present_position", 56, 2, Some(15));
const VELOCITY: Register = reg("present_velocity", 58, 2, Some(15));
const LOAD: Register = reg("present_load", 60, 2, Some(10));
const VOLTAGE: Register = reg("present_voltage", 62, 1, None);
const TEMPERATURE: Register = reg("present_temperature", 63, 1, None);
const CURRENT: Register = reg("present_current", 69, 2, None);

/// Registers read together; contiguous and in address order.
pub type Block = &'static [Register];
pub const FAST: Block = &[POSITION, VELOCITY, LOAD, VOLTAGE, TEMPERATURE];
pub const SLOW: Block = &[CURRENT];

/// The block that starts at `addr`.
pub fn block_at(addr: u8) -> Option<Block> {
    [FAST, SLOW].into_iter().find(|b| b[0].addr == addr)
}

fn span(block: Block) -> (u8, u8) {
    let last = block[block.len() - 1];
    (block[0].addr, last.addr + last.size - block[0].addr)
}

impl Register {
    /// This register's value in the bytes of a span starting at `start`.
    pub(crate) fn decode(&self, start: u8, bytes: &[u8]) -> i32 {
        let at = usize::from(self.addr - start);
        let raw = (0..usize::from(self.size))
            .rev()
            .fold(0_i32, |v, i| v << 8 | i32::from(bytes[at + i]));
        match self.sign_bit {
            None => raw,
            Some(bit) => {
                let magnitude = raw & ((1 << bit) - 1);
                if raw >> bit & 1 == 1 {
                    -magnitude
                } else {
                    magnitude
                }
            }
        }
    }
}

const VEL_RAD_PER_COUNT: f64 = 2.0 * std::f64::consts::PI / 4096.0;
const LOAD_FULL_SCALE: f64 = 1000.0;
const VOLT_PER_COUNT: f64 = 0.1;
const AMP_PER_COUNT: f64 = 0.0065;

/// High-water estimate of a transaction's cost: up at once, down slowly.
/// Budgeting on the mean would overrun on about half of all ticks.
fn observe(cost: &mut f64, elapsed: f64) {
    const DECAY: f64 = 0.02;
    if elapsed > *cost {
        *cost = elapsed;
    } else {
        *cost += DECAY * (elapsed - *cost);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FeetechConfig {
    /// Ticks between reads of the slow block.
    pub slow_decimation: u32,
    /// Budget-denied slow reads before one is forced through: noticing an
    /// overcurrent late is worse than one late tick.
    pub slow_max_skips: u32,
    /// Age at which a cached position is reported stale.
    pub stale_after_s: f64,
    pub temp_limit_c: f64,
    pub load_limit: f64,
    pub volt_min: f64,
}

/// How the driver currently reads the bus.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BusStatus {
    pub fast_cost_s: f64,
    pub slow_cost_s: f64,
    /// Cleared for good once the bus turns out not to serve a block.
    pub fast_supported: bool,
    pub slow_supported: bool,
}

#[derive(Debug, Clone, Default)]
struct Diagnostics {
    qd: Option<Vec<f64>>,
    load: Option<Vec<f64>>,
    volt: Option<Vec<f64>>,
    temp: Option<Vec<f64>>,
    curr: Option<Vec<f64>>,
}

/// The latest measured positions, readable without waiting for the bus.
pub type LastPositions = Arc<Mutex<Option<Vec<f64>>>>;

pub struct Feetech<B> {
    bus: B,
    cfg: FeetechConfig,
    last: LastPositions,
    diag: Diagnostics,
    /// When the fast and slow blocks were last read.
    fast_t: f64,
    slow_t: f64,
    slow_count: u32,
    slow_skips: u32,
    status: BusStatus,
    note: String,
}

impl<B: ServoBus> Feetech<B> {
    pub fn new(bus: B, cfg: FeetechConfig) -> Self {
        Self {
            bus,
            cfg,
            last: LastPositions::default(),
            diag: Diagnostics::default(),
            fast_t: f64::NEG_INFINITY,
            slow_t: f64::NEG_INFINITY,
            slow_count: 0,
            slow_skips: 0,
            // Seeds, replaced by the first measurements.
            status: BusStatus {
                fast_cost_s: 0.004,
                slow_cost_s: 0.003,
                fast_supported: true,
                slow_supported: true,
            },
            note: String::new(),
        }
    }

    pub fn last_positions(&self) -> LastPositions {
        Arc::clone(&self.last)
    }

    pub fn status(&self) -> BusStatus {
        self.status
    }

    pub fn bus(&mut self) -> &mut B {
        &mut self.bus
    }

    /// Measure the arm within `budget_s`, positions first.
    ///
    /// A bus error is a flag on the cached positions, not an error: one corrupt
    /// packet must not end the control loop. Only an arm that has never been
    /// read has nothing to fall back on.
    pub fn read_state(&mut self, budget_s: f64) -> Result<ControlState, BusError> {
        self.read_at(clock::monotonic(), budget_s)
    }

    fn read_at(&mut self, now: f64, budget_s: f64) -> Result<ControlState, BusError> {
        let started = Instant::now();
        let mut flags = 0;

        let primed = lock(&self.last).is_some();
        if budget_s >= self.status.fast_cost_s || !primed {
            flags |= self.read_fast(now);
        } else {
            flags |= faults::READ_STARVED;
        }
        let Some(q) = lock(&self.last).clone() else {
            let note = std::mem::take(&mut self.note);
            return Err(BusError::Failed(format!(
                "could not obtain any position: {note}"
            )));
        };
        let q_age = (now - self.fast_t).max(0.0);
        if q_age > self.cfg.stale_after_s {
            flags |= faults::STALE_Q;
        }

        self.slow_count += 1;
        if self.slow_count >= self.cfg.slow_decimation {
            // The fast block is charged at its estimate, not at what it cost
            // this time: one quick transaction should not talk the scheduler
            // into work the next tick cannot afford.
            let left = budget_s - self.status.fast_cost_s;
            if self.slow_skips >= self.cfg.slow_max_skips || left >= self.status.slow_cost_s {
                self.slow_count = 0;
                flags |= self.read_slow(now);
            } else {
                self.slow_skips += 1;
                flags |= faults::SLOW_DEFERRED;
            }
        }
        flags |= self.health();

        let diag = self.diag.clone();
        Ok(ControlState {
            q_age,
            qd: diag.qd,
            load: diag.load,
            volt: diag.volt,
            temp: diag.temp,
            curr: diag.curr,
            slow_age: (now - self.slow_t).max(0.0),
            read_s: started.elapsed().as_secs_f64(),
            faults: flags,
            note: std::mem::take(&mut self.note),
            ..ControlState::at(now, q)
        })
    }

    pub fn write_positions(&mut self, q: &[f64]) -> Result<(), BusError> {
        if q.len() != N_SERVOS || !crate::all_finite(q) {
            return Err(BusError::Failed(format!(
                "expected {N_SERVOS} finite joint positions, got {q:?}"
            )));
        }
        self.bus.write_positions(q)
    }

    /// One transaction for `block`; per register, every servo's value.
    fn read_block(&mut self, block: Block) -> Result<Vec<Vec<i32>>, BusError> {
        let (addr, len) = span(block);
        let started = Instant::now();
        let answers = self.bus.read_block(addr, len)?;
        let elapsed = started.elapsed().as_secs_f64();
        if answers.len() != N_SERVOS || answers.iter().any(|a| a.len() != usize::from(len)) {
            return Err(BusError::Failed(format!("short answer to @{addr}+{len}")));
        }
        let cost = if addr == FAST[0].addr {
            &mut self.status.fast_cost_s
        } else {
            &mut self.status.slow_cost_s
        };
        observe(cost, elapsed);
        Ok(block
            .iter()
            .map(|r| answers.iter().map(|a| r.decode(addr, a)).collect())
            .collect())
    }

    fn read_fast(&mut self, now: f64) -> u32 {
        if self.status.fast_supported {
            match self.try_fast() {
                Ok(()) => {}
                Err(BusError::Unsupported(e)) => {
                    self.add_note(&format!(
                        "block read unsupported, reading positions only: {e}"
                    ));
                    self.status.fast_supported = false;
                }
                Err(BusError::Failed(e)) => return self.bus_error("fast block", &e),
            }
        }
        if !self.status.fast_supported {
            match self.bus.read_positions() {
                Ok(q) => *lock(&self.last) = Some(q),
                Err(e) => return self.bus_error("position", &e.to_string()),
            }
            // Nothing refreshes these any more, and an old value reported as
            // current is worse than an absent one.
            self.diag = Diagnostics::default();
        }
        self.fast_t = now;
        if self.slow_t == f64::NEG_INFINITY {
            self.slow_t = now;
        }
        0
    }

    fn try_fast(&mut self) -> Result<(), BusError> {
        let values = self.read_block(FAST)?;
        let scaled = |i: usize, k: f64| -> Option<Vec<f64>> {
            Some(values[i].iter().map(|&v| f64::from(v) * k).collect())
        };
        let q = self.bus.to_radians(&values[0])?;
        self.diag.qd = scaled(1, VEL_RAD_PER_COUNT);
        self.diag.load = scaled(2, 1.0 / LOAD_FULL_SCALE);
        self.diag.volt = scaled(3, VOLT_PER_COUNT);
        self.diag.temp = scaled(4, 1.0);
        *lock(&self.last) = Some(q);
        Ok(())
    }

    fn read_slow(&mut self, now: f64) -> u32 {
        if !(self.status.fast_supported && self.status.slow_supported) {
            return 0;
        }
        match self.read_block(SLOW) {
            Ok(values) => {
                let amps = values[0].iter().map(|&v| f64::from(v) * AMP_PER_COUNT);
                self.diag.curr = Some(amps.collect());
                self.slow_t = now;
                self.slow_skips = 0;
                0
            }
            Err(BusError::Unsupported(e)) => {
                self.add_note(&format!("current unsupported, reading without it: {e}"));
                self.status.slow_supported = false;
                0
            }
            Err(BusError::Failed(e)) => self.bus_error("slow block", &e),
        }
    }

    fn bus_error(&mut self, what: &str, error: &str) -> u32 {
        self.add_note(&format!(
            "{what} read failed, reusing the last one: {error}"
        ));
        faults::BUS_ERROR
    }

    fn add_note(&mut self, note: &str) {
        if !self.note.is_empty() {
            self.note.push_str("; ");
        }
        self.note.push_str(note);
    }

    /// Only what was measured is judged: no reading is no verdict.
    fn health(&self) -> u32 {
        let any = |v: &Option<Vec<f64>>, bad: &dyn Fn(f64) -> bool| {
            v.as_ref().is_some_and(|v| v.iter().any(|&x| bad(x)))
        };
        let mut flags = 0;
        if any(&self.diag.temp, &|t| t > self.cfg.temp_limit_c) {
            flags |= faults::OVER_TEMP;
        }
        if any(&self.diag.load, &|l| l.abs() > self.cfg.load_limit) {
            flags |= faults::OVER_LOAD;
        }
        if any(&self.diag.volt, &|v| v < self.cfg.volt_min) {
            flags |= faults::UNDER_VOLT;
        }
        flags
    }
}

impl<T: ServoBus + ?Sized> ServoBus for Box<T> {
    fn read_block(&mut self, addr: u8, len: u8) -> Result<Vec<Vec<u8>>, BusError> {
        (**self).read_block(addr, len)
    }
    fn to_radians(&mut self, counts: &[i32]) -> Result<Vec<f64>, BusError> {
        (**self).to_radians(counts)
    }
    fn read_positions(&mut self) -> Result<Vec<f64>, BusError> {
        (**self).read_positions()
    }
    fn write_positions(&mut self, q: &[f64]) -> Result<(), BusError> {
        (**self).write_positions(q)
    }
    fn disable_torque(&mut self) -> Result<(), BusError> {
        (**self).disable_torque()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Six servos with the same registers; position counts are the radians.
    struct Stub {
        /// Start addresses of the transactions made.
        reads: Vec<u8>,
        fail: Option<u8>,
        unsupported: Option<u8>,
        velocity: u16,
        load: u16,
    }

    impl ServoBus for Stub {
        fn read_block(&mut self, addr: u8, len: u8) -> Result<Vec<Vec<u8>>, BusError> {
            if self.unsupported == Some(addr) {
                return Err(BusError::Unsupported("moved".into()));
            }
            self.reads.push(addr);
            if self.fail == Some(addr) {
                return Err(BusError::Failed("no answer".into()));
            }
            let mut bytes = match addr {
                56 => vec![5, 0],
                _ => 40_u16.to_le_bytes().to_vec(),
            };
            if addr == 56 {
                bytes.extend(self.velocity.to_le_bytes());
                bytes.extend(self.load.to_le_bytes());
                bytes.extend([120, 31]);
            }
            assert_eq!(bytes.len(), usize::from(len));
            Ok(vec![bytes; N_SERVOS])
        }
        fn to_radians(&mut self, counts: &[i32]) -> Result<Vec<f64>, BusError> {
            Ok(counts.iter().map(|&c| f64::from(c)).collect())
        }
        fn read_positions(&mut self) -> Result<Vec<f64>, BusError> {
            self.reads.push(0);
            Ok(vec![7.0; N_SERVOS])
        }
        fn write_positions(&mut self, _: &[f64]) -> Result<(), BusError> {
            Ok(())
        }
        fn disable_torque(&mut self) -> Result<(), BusError> {
            Ok(())
        }
    }

    fn driver(slow_decimation: u32, slow_max_skips: u32) -> Feetech<Stub> {
        let stub = Stub {
            reads: vec![],
            fail: None,
            unsupported: None,
            velocity: 100,
            load: 250,
        };
        let cfg = FeetechConfig {
            slow_decimation,
            slow_max_skips,
            stale_after_s: 0.1,
            temp_limit_c: 65.0,
            load_limit: 0.9,
            volt_min: 9.0,
        };
        Feetech::new(stub, cfg)
    }

    /// Fix the estimates the stub's instant answers would pull down.
    fn pin_costs(d: &mut Feetech<Stub>) {
        (d.status.fast_cost_s, d.status.slow_cost_s) = (0.004, 0.003);
    }

    const MAX: f64 = f64::INFINITY;

    #[test]
    fn one_transaction_yields_positions_and_diagnostics_in_physical_units() {
        let mut d = driver(25, 200);
        let s = d.read_at(10.0, MAX).unwrap();
        assert_eq!(d.bus.reads, [56]);
        assert_eq!((s.q[0], s.q_age, s.faults, s.now), (5.0, 0.0, 0, 10.0));
        assert!((s.qd.unwrap()[0] - 100.0 * VEL_RAD_PER_COUNT).abs() < 1e-12);
        assert!((s.load.unwrap()[0] - 0.25).abs() < 1e-12);
        assert!((s.volt.unwrap()[0] - 12.0).abs() < 1e-12);
        assert_eq!((s.temp.unwrap()[0], s.curr), (31.0, None));
    }

    #[test]
    fn velocity_and_load_are_sign_magnitude() {
        let mut d = driver(25, 200);
        (d.bus.velocity, d.bus.load) = (100 | 1 << 15, 500 | 1 << 10);
        let s = d.read_at(0.0, MAX).unwrap();
        assert!((s.qd.unwrap()[0] + 100.0 * VEL_RAD_PER_COUNT).abs() < 1e-12);
        assert!((s.load.unwrap()[0] + 0.5).abs() < 1e-12);
    }

    #[test]
    fn a_starved_read_reuses_the_cache_and_ages_it() {
        let mut d = driver(25, 200);
        // The first read ignores the budget: there is nothing to fall back on.
        assert_eq!(d.read_at(0.0, 0.0).unwrap().faults, 0);
        d.bus.reads.clear();
        let s = d.read_at(0.05, 0.0).unwrap();
        assert_eq!((s.faults, s.q[0]), (faults::READ_STARVED, 5.0));
        let s = d.read_at(0.2, 0.0).unwrap();
        assert_eq!(s.faults, faults::READ_STARVED | faults::STALE_Q);
        assert!(s.stale() && s.q_age == 0.2 && d.bus.reads.is_empty());
    }

    #[test]
    fn the_slow_block_is_decimated() {
        let mut d = driver(4, 200);
        for i in 0..8 {
            d.read_at(f64::from(i), MAX).unwrap();
        }
        assert_eq!(d.bus.reads.iter().filter(|&&a| a == 69).count(), 2);
    }

    #[test]
    fn a_tight_budget_defers_the_slow_block_but_not_forever() {
        let mut d = driver(1, 3);
        d.read_at(0.0, 0.0).unwrap();
        // The first read was denied too: 0.0 covers nothing.
        for _ in 0..2 {
            pin_costs(&mut d);
            let s = d.read_at(0.0, 0.005).unwrap();
            assert_eq!((s.faults, s.curr), (faults::SLOW_DEFERRED, None));
        }
        pin_costs(&mut d);
        let s = d.read_at(0.0, 0.005).unwrap();
        assert!(s.faults == 0 && (s.curr.unwrap()[0] - 0.26).abs() < 1e-12);
    }

    #[test]
    fn a_bus_error_is_a_flag_with_a_note() {
        let mut d = driver(25, 200);
        d.bus.fail = Some(56);
        assert!(d.read_at(0.0, MAX).is_err(), "nothing cached yet");
        d.bus.fail = None;
        d.read_at(0.0, MAX).unwrap();
        d.bus.fail = Some(56);
        let s = d.read_at(0.01, MAX).unwrap();
        assert_eq!((s.faults, s.q[0]), (faults::BUS_ERROR, 5.0));
        assert!(s.note.contains("no answer"));
        d.bus.fail = None;
        assert!(d.read_at(0.02, MAX).unwrap().note.is_empty());
    }

    #[test]
    fn without_block_reads_only_positions_remain() {
        let mut d = driver(1, 200);
        d.bus.unsupported = Some(56);
        let s = d.read_at(0.0, MAX).unwrap();
        assert_eq!((s.faults, s.q[0], &s.qd, &s.curr), (0, 7.0, &None, &None));
        assert!(s.note.contains("moved"));
        // Latched off, not retried or announced on every tick.
        assert!(d.read_at(0.01, MAX).unwrap().note.is_empty());
        assert_eq!(d.bus.reads, [0, 0]);
    }

    #[test]
    fn an_unsupported_current_register_costs_only_the_current() {
        let mut d = driver(1, 200);
        d.bus.unsupported = Some(69);
        for i in 0..3 {
            let s = d.read_at(f64::from(i), MAX).unwrap();
            assert!(s.faults == 0 && s.qd.is_some() && s.curr.is_none());
        }
        assert!(!d.status().slow_supported && d.status().fast_supported);
    }

    #[test]
    fn diagnostics_beyond_the_limits_raise_flags() {
        let mut d = driver(25, 200);
        (d.cfg.temp_limit_c, d.cfg.load_limit, d.cfg.volt_min) = (30.0, 0.1, 13.0);
        let want = faults::OVER_TEMP | faults::OVER_LOAD | faults::UNDER_VOLT;
        assert_eq!(d.read_at(0.0, MAX).unwrap().faults, want);
    }

    #[test]
    fn the_cost_rises_at_once_and_decays_slowly() {
        let mut c = 0.001;
        observe(&mut c, 0.010);
        assert_eq!(c, 0.010);
        observe(&mut c, 0.001);
        assert!(c > 0.009 && c < 0.010);
    }
}
