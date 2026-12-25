//! The arms the control loop can drive.

use chuck_rt_core::clock;
use chuck_rt_core::control::{Backend, BackendError};
use chuck_rt_core::feetech::Feetech;
use chuck_rt_core::serial::SerialBus;
use chuck_rt_core::state::ControlState;

use crate::config::{Arm, Error, Servos};

/// Take over the arm. It holds the pose it is in.
pub fn open(arm: &Arm) -> Result<Box<dyn Backend>, Error> {
    Ok(match arm.servos()? {
        None => Box::new(Fake(arm.fake_start.unwrap_or(arm.home).to_vec())),
        Some(servos) => {
            let within = |e: Error| format!("{}: {e}", servos.port);
            let bus = open_bus(arm, servos).map_err(within)?;
            Box::new(Feetech::new(bus, servos.schedule()))
        }
    })
}

fn open_bus(arm: &Arm, servos: &Servos) -> Result<SerialBus, Error> {
    let (calibration, homing) = servos.calibration(arm)?;
    let timeout = servos.timeout()?;
    let mut bus = SerialBus::open(&servos.port, servos.baudrate, timeout, calibration)?;
    bus.check_calibration(&homing)?;
    if bus.configure_follower(servos.gains())? {
        eprintln!("chuckd: the servos have been set up and hold their pose");
    } else {
        eprintln!("chuckd: took over an arm that was holding already");
    }
    Ok(bus)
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

    /// Nobody can move it by hand.
    fn set_limp(&mut self, _: bool) -> Result<(), BackendError> {
        Ok(())
    }
}
