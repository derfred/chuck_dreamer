//! The arms the control loop can drive.

use chuck_rt_core::clock;
use chuck_rt_core::control::{Backend, BackendError};
use chuck_rt_core::state::ControlState;

use crate::config::{Arm, Driver};

pub fn open(arm: &Arm) -> Box<dyn Backend> {
    match arm.driver {
        Driver::Fake => Box::new(Fake(arm.fake_start.unwrap_or(arm.home).to_vec())),
    }
}

/// Lands on every command.
struct Fake(Vec<f64>);

impl Backend for Fake {
    fn read_state(&mut self, _: f64) -> Result<ControlState, BackendError> {
        Ok(ControlState::at(clock::monotonic(), self.0.clone()))
    }

    fn write_positions(&mut self, q: &[f64]) -> Result<(), BackendError> {
        self.0 = q.to_vec();
        Ok(())
    }
}
