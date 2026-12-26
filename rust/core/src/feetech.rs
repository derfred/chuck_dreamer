//! Budgeted measurement of the SO-101's six STS3215 servos.
//!
//! The control table puts position, velocity, load, voltage and temperature in
//! one contiguous span. A sync-read costs mostly round trips rather than
//! payload, so that span is read in a single transaction, every tick; only the
//! motor current sits elsewhere and needs a second one, which is decimated and
//! skipped when the budget is short. Both transactions measure their own cost,
//! so the schedule fits whatever adapter is plugged in.

use std::time::Instant;

use thiserror::Error;

use crate::clock;
use crate::control::{Backend, BackendError};
use crate::state::{ControlState, faults};

pub const N_SERVOS: usize = 6;

#[derive(Debug, Clone, Error, PartialEq)]
#[error("{0}")]
pub struct BusError(pub String);

/// The six servos in follower order, over whatever carries the bytes.
pub trait ServoBus: Send {
    /// `len` bytes from `addr` of every servo, in one transaction.
    fn read_block(&mut self, addr: u8, len: u8) -> Result<Vec<Vec<u8>>, BusError>;
    /// Position counts to radians, by the arm's calibration.
    fn to_radians(&self, counts: &[i32]) -> Vec<f64>;
    fn write_positions(&mut self, q: &[f64]) -> Result<(), BusError>;
    /// Let the arm go limp.
    fn disable_torque(&mut self) -> Result<(), BusError>;
    /// Have a limp arm hold the pose it is in.
    fn hold(&mut self) -> Result<(), BusError>;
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
    /// Without a position for this long the arm counts as lost, which ends the
    /// control loop: servos that were without power have lost their settings
    /// and their torque, and must not be driven on as if nothing had happened.
    pub lost_after_s: f64,
    pub temp_limit_c: f64,
    pub load_limit: f64,
    pub volt_min: f64,
    /// Let the arm go limp when the control loop is asked to end. It never does
    /// after a failure.
    pub limp_on_exit: bool,
}

#[derive(Debug, Clone, Default)]
struct Diagnostics {
    qd: Option<Vec<f64>>,
    load: Option<Vec<f64>>,
    volt: Option<Vec<f64>>,
    temp: Option<Vec<f64>>,
    curr: Option<Vec<f64>>,
}

/// Tries of the very first read, before there is a position to fall back on.
const FIRST_READ_TRIES: usize = 5;

pub struct Feetech<B> {
    bus: B,
    cfg: FeetechConfig,
    q: Option<Vec<f64>>,
    diag: Diagnostics,
    /// When the fast and slow blocks were last read.
    fast_t: f64,
    slow_t: f64,
    slow_count: u32,
    slow_skips: u32,
    /// What the blocks cost, seconds.
    fast_cost: f64,
    slow_cost: f64,
    /// What has gone wrong since the last state.
    errors: Vec<String>,
}

impl<B: ServoBus> Feetech<B> {
    pub fn new(bus: B, cfg: FeetechConfig) -> Self {
        Self {
            bus,
            cfg,
            q: None,
            diag: Diagnostics::default(),
            fast_t: f64::NEG_INFINITY,
            slow_t: f64::NEG_INFINITY,
            slow_count: 0,
            slow_skips: 0,
            // Seeds, replaced by the first measurements.
            fast_cost: 0.004,
            slow_cost: 0.003,
            errors: Vec::new(),
        }
    }

    /// Measure the arm within `budget_s`, positions first.
    ///
    /// A bus error is a flag on the cached positions, not an error: one corrupt
    /// packet must not end the control loop. Only an arm that has never been
    /// read has nothing to fall back on.
    fn read_at(&mut self, now: f64, budget_s: f64) -> Result<ControlState, BusError> {
        let started = Instant::now();
        // A goal that was not written is repeated by the next tick.
        let mut flags = if self.errors.is_empty() {
            0
        } else {
            faults::BUS_ERROR
        };

        if self.q.is_none() {
            for _ in 0..FIRST_READ_TRIES {
                flags = self.read_fast(now);
                if self.q.is_some() {
                    self.errors.clear();
                    break;
                }
            }
        } else if budget_s >= self.fast_cost {
            flags |= self.read_fast(now);
        } else {
            flags |= faults::READ_STARVED;
        }
        let silent = now - self.fast_t;
        let q = match &self.q {
            Some(q) if silent <= self.cfg.lost_after_s => q.clone(),
            _ => {
                let why = self
                    .errors
                    .pop()
                    .unwrap_or("not enough time to read".into());
                let since = if silent.is_finite() {
                    format!(" for {silent:.1} s")
                } else {
                    String::new()
                };
                return Err(BusError(format!("no position from the arm{since}: {why}")));
            }
        };
        let q_age = silent.max(0.0);
        if q_age > self.cfg.stale_after_s {
            flags |= faults::STALE_Q;
        }

        self.slow_count += 1;
        if self.slow_count >= self.cfg.slow_decimation {
            // The fast block is charged at its estimate, not at what it cost
            // this time: one quick transaction should not talk the scheduler
            // into work the next tick cannot afford.
            let left = budget_s - self.fast_cost;
            if self.slow_skips >= self.cfg.slow_max_skips || left >= self.slow_cost {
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
            note: std::mem::take(&mut self.errors).join("; "),
            ..ControlState::at(now, q)
        })
    }

    /// One transaction for `block`; per register, every servo's value.
    fn read_block(&mut self, block: Block) -> Result<Vec<Vec<i32>>, BusError> {
        let (addr, len) = span(block);
        let started = Instant::now();
        let answers = self.bus.read_block(addr, len)?;
        let elapsed = started.elapsed().as_secs_f64();
        if answers.len() != N_SERVOS || answers.iter().any(|a| a.len() != usize::from(len)) {
            return Err(BusError(format!("short answer to @{addr}+{len}")));
        }
        observe(
            if addr == FAST[0].addr {
                &mut self.fast_cost
            } else {
                &mut self.slow_cost
            },
            elapsed,
        );
        Ok(block
            .iter()
            .map(|r| answers.iter().map(|a| r.decode(addr, a)).collect())
            .collect())
    }

    fn read_fast(&mut self, now: f64) -> u32 {
        let values = match self.read_block(FAST) {
            Ok(values) => values,
            Err(e) => return self.bus_error("position", &e),
        };
        let scaled = |i: usize, k: f64| -> Option<Vec<f64>> {
            Some(values[i].iter().map(|&v| f64::from(v) * k).collect())
        };
        self.q = Some(self.bus.to_radians(&values[0]));
        self.diag.qd = scaled(1, VEL_RAD_PER_COUNT);
        self.diag.load = scaled(2, 1.0 / LOAD_FULL_SCALE);
        self.diag.volt = scaled(3, VOLT_PER_COUNT);
        self.diag.temp = scaled(4, 1.0);
        self.fast_t = now;
        if self.slow_t == f64::NEG_INFINITY {
            self.slow_t = now;
        }
        0
    }

    fn read_slow(&mut self, now: f64) -> u32 {
        let values = match self.read_block(SLOW) {
            Ok(values) => values,
            Err(e) => return self.bus_error("current", &e),
        };
        let amps = values[0].iter().map(|&v| f64::from(v) * AMP_PER_COUNT);
        self.diag.curr = Some(amps.collect());
        self.slow_t = now;
        self.slow_skips = 0;
        0
    }

    fn bus_error(&mut self, what: &str, error: &BusError) -> u32 {
        self.errors.push(format!("reading the {what}: {error}"));
        faults::BUS_ERROR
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

impl<B: ServoBus> Backend for Feetech<B> {
    fn read_state(&mut self, budget_s: f64) -> Result<ControlState, BackendError> {
        Ok(self.read_at(clock::monotonic(), budget_s)?)
    }

    /// A write that fails shows up in the next state's faults. If the bus is
    /// gone for good, so are the positions, and that ends the loop.
    fn write_positions(&mut self, q: &[f64]) -> Result<(), BackendError> {
        if q.len() != N_SERVOS || !crate::all_finite(q) {
            return Err(format!("expected {N_SERVOS} finite joint positions, got {q:?}").into());
        }
        if let Err(e) = self.bus.write_positions(q) {
            self.errors.push(format!("writing the goals: {e}"));
        }
        Ok(())
    }

    fn set_limp(&mut self, limp: bool) -> Result<(), BackendError> {
        if limp {
            self.bus.disable_torque()?;
        } else {
            self.bus.hold()?;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), BackendError> {
        if self.cfg.limp_on_exit {
            self.bus.disable_torque()?;
        }
        Ok(())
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
        fail_writes: bool,
        limp: bool,
        velocity: u16,
        load: u16,
    }

    impl ServoBus for Stub {
        fn read_block(&mut self, addr: u8, len: u8) -> Result<Vec<Vec<u8>>, BusError> {
            self.reads.push(addr);
            if self.fail == Some(addr) {
                return Err(BusError("no answer".into()));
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
        fn to_radians(&self, counts: &[i32]) -> Vec<f64> {
            counts.iter().map(|&c| f64::from(c)).collect()
        }
        fn write_positions(&mut self, _: &[f64]) -> Result<(), BusError> {
            if self.fail_writes {
                return Err(BusError("cable gone".into()));
            }
            Ok(())
        }
        fn disable_torque(&mut self) -> Result<(), BusError> {
            self.limp = true;
            Ok(())
        }
        fn hold(&mut self) -> Result<(), BusError> {
            self.limp = false;
            Ok(())
        }
    }

    fn driver(slow_decimation: u32, slow_max_skips: u32) -> Feetech<Stub> {
        let stub = Stub {
            reads: vec![],
            fail: None,
            fail_writes: false,
            limp: false,
            velocity: 100,
            load: 250,
        };
        let cfg = FeetechConfig {
            slow_decimation,
            slow_max_skips,
            stale_after_s: 0.1,
            lost_after_s: 1.0,
            limp_on_exit: true,
            temp_limit_c: 65.0,
            load_limit: 0.9,
            volt_min: 9.0,
        };
        Feetech::new(stub, cfg)
    }

    /// Fix the estimates the stub's instant answers would pull down.
    fn pin_costs(d: &mut Feetech<Stub>) {
        (d.fast_cost, d.slow_cost) = (0.004, 0.003);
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
    fn an_arm_silent_for_too_long_is_lost() {
        let mut d = driver(25, 200);
        d.read_at(0.0, MAX).unwrap();
        d.bus.fail = Some(56);
        assert!(d.read_at(0.9, MAX).unwrap().stale());
        let e = d.read_at(1.1, MAX).unwrap_err().to_string();
        assert!(e.contains("1.1 s") && e.contains("no answer"), "{e}");
    }

    #[test]
    fn a_failed_write_shows_in_the_next_state_only() {
        let mut d = driver(25, 200);
        d.read_at(0.0, MAX).unwrap();
        d.bus.fail_writes = true;
        d.write_positions(&[0.0; 6]).unwrap();
        let s = d.read_at(0.01, MAX).unwrap();
        assert_eq!((s.faults, s.q_age), (faults::BUS_ERROR, 0.0));
        assert!(s.note.contains("cable gone"));
        assert_eq!(d.read_at(0.02, MAX).unwrap().faults, 0);
        assert!(d.write_positions(&[f64::NAN; 6]).is_err());
    }

    #[test]
    fn the_arm_goes_limp_at_the_end_if_so_configured() {
        for limp in [true, false] {
            let mut d = driver(25, 200);
            d.cfg.limp_on_exit = limp;
            d.finish().unwrap();
            assert_eq!(d.bus.limp, limp);
        }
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
