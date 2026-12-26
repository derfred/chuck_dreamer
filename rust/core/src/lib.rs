//! Control-path core of the runtime: the loop, its planner, mode machine and
//! limiters.
//!
//! This crate knows nothing about clients or sessions; `chuckd` adds those.
//! Non-finite joint values are errors everywhere rather than values that
//! compare false and slip past a limit.

pub mod channel;
pub mod clock;
pub mod control;
pub mod feetech;
pub mod fk;
pub mod ik;
pub mod mode;
pub mod safety;
pub mod serial;
pub mod state;
pub mod telemetry;
pub mod trajectory;
pub mod workspace;

/// Whether every value is finite.
pub(crate) fn all_finite(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite())
}
