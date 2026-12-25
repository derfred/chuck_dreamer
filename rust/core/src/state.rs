//! One measurement of the arm.

/// Bits of [`ControlState::faults`].
pub mod faults {
    /// `q` is older than the configured staleness bound.
    pub const STALE_Q: u32 = 1 << 0;
    /// The budget did not cover even a position read.
    pub const READ_STARVED: u32 = 1 << 1;
    /// A transaction failed; cached values were reused.
    pub const BUS_ERROR: u32 = 1 << 2;
    /// The slow block was due but did not fit the budget.
    pub const SLOW_DEFERRED: u32 = 1 << 3;
    pub const OVER_TEMP: u32 = 1 << 4;
    pub const OVER_LOAD: u32 = 1 << 5;
    pub const UNDER_VOLT: u32 = 1 << 6;

    /// The names of the bits set.
    pub fn names(bits: u32) -> Vec<&'static str> {
        [
            (STALE_Q, "STALE_Q"),
            (READ_STARVED, "READ_STARVED"),
            (BUS_ERROR, "BUS_ERROR"),
            (SLOW_DEFERRED, "SLOW_DEFERRED"),
            (OVER_TEMP, "OVER_TEMP"),
            (OVER_LOAD, "OVER_LOAD"),
            (UNDER_VOLT, "UNDER_VOLT"),
        ]
        .into_iter()
        .filter(|(bit, _)| bits & bit != 0)
        .map(|(_, name)| name)
        .collect()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ControlState {
    /// Monotonic clock at the start of the read.
    pub now: f64,
    /// Joint positions, rad.
    pub q: Vec<f64>,
    /// Seconds since `q` was measured on the wire.
    pub q_age: f64,
    pub qd: Option<Vec<f64>>,
    /// Normalised torque, [-1, 1].
    pub load: Option<Vec<f64>>,
    pub volt: Option<Vec<f64>>,
    pub temp: Option<Vec<f64>>,
    pub curr: Option<Vec<f64>>,
    /// Seconds since the slow diagnostics were read.
    pub slow_age: f64,
    /// Wall cost of this read.
    pub read_s: f64,
    pub faults: u32,
    pub tick: i64,
    /// What went wrong on the bus, for the log; empty when nothing did.
    pub note: String,
}

impl ControlState {
    /// A fresh, fault-free position measurement.
    pub fn at(now: f64, q: Vec<f64>) -> Self {
        Self {
            now,
            q,
            q_age: 0.0,
            qd: None,
            load: None,
            volt: None,
            temp: None,
            curr: None,
            slow_age: f64::INFINITY,
            read_s: 0.0,
            faults: 0,
            tick: -1,
            note: String::new(),
        }
    }

    /// Whether the safety layer must treat `q` as untrustworthy.
    pub fn stale(&self) -> bool {
        self.faults & (faults::STALE_Q | faults::READ_STARVED) != 0
    }
}
