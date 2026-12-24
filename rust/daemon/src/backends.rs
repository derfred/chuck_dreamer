//! The arms the control loop can drive.

use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use chuck_rt_core::clock;
use chuck_rt_core::control::{Backend, BackendError};
use chuck_rt_core::feetech::{Feetech, FeetechConfig, ServoBus};
use chuck_rt_core::serial::SerialBus;
use chuck_rt_core::state::ControlState;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::Error;
use crate::config::{Arm, Config, seconds};
use crate::wire::Message;

/// Longest a provider may take to answer before the arm is e-stopped.
const PROVIDER_TIMEOUT: Duration = Duration::from_secs(1);

/// The configured backend. Dropping it with `limp` set lets a real arm go limp.
pub fn open(cfg: &Config, limp: &Arc<AtomicBool>) -> Result<Box<dyn Backend>, Error> {
    use crate::config::Backend as B;
    Ok(match &cfg.backend {
        B::Fake => Box::new(Fake(cfg.home.clone())),
        B::Provider { socket } => Box::new(Provider::connect(socket)?),
        B::Feetech { .. } => {
            let (arm, schedule, gains, limp_on_exit) =
                cfg.backend.feetech().expect("matched as feetech");
            let mut bus = open_bus(arm)?;
            if bus.configure_follower(gains)? {
                eprintln!("chuckd: the servos were configured and hold their pose");
            } else {
                eprintln!("chuckd: took over an arm that was already holding");
            }
            Box::new(Follower {
                driver: Feetech::new(bus, schedule),
                limp: limp_on_exit.then(|| Arc::clone(limp)),
            })
        }
    })
}

/// The arm's bus, once it is known to be the arm that was calibrated.
fn open_bus(arm: &Arm) -> Result<SerialBus, Error> {
    let timeout = seconds("timeout_s", arm.timeout_s)?;
    let mut bus = SerialBus::open(&arm.port, arm.baudrate, timeout, arm.calibration()?)?;
    bus.check_calibration(&arm.homing())
        .map_err(|e| format!("{}: {e}", arm.port))?;
    Ok(bus)
}

/// A leader arm, limp and ready to be read.
pub fn open_leader(arm: &Arm) -> Result<Feetech<SerialBus>, Error> {
    let mut bus = open_bus(arm)?;
    bus.configure_leader()?;
    let positions_only = FeetechConfig {
        slow_decimation: u32::MAX,
        slow_max_skips: u32::MAX,
        stale_after_s: f64::INFINITY,
        temp_limit_c: f64::INFINITY,
        load_limit: f64::INFINITY,
        volt_min: 0.0,
    };
    Ok(Feetech::new(bus, positions_only))
}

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

struct Follower {
    driver: Feetech<SerialBus>,
    limp: Option<Arc<AtomicBool>>,
}

impl Backend for Follower {
    fn read_state(&mut self, budget_s: f64) -> Result<ControlState, BackendError> {
        Ok(self.driver.read_state(budget_s)?)
    }
    fn write_positions(&mut self, q: &[f64]) -> Result<(), BackendError> {
        // A lost write is repeated by the next tick, and a dead bus shows up
        // as a stale measurement, which stops the motion.
        if let Err(e) = self.driver.write_positions(q) {
            eprintln!("chuckd: a goal write failed: {e}");
        }
        Ok(())
    }
}

impl Drop for Follower {
    fn drop(&mut self) {
        // Only on an orderly end: a loop that failed must not drop the arm.
        if self
            .limp
            .as_ref()
            .is_some_and(|l| l.load(Ordering::Relaxed))
            && let Err(e) = self.driver.bus().disable_torque()
        {
            eprintln!("chuckd: the arm may still be under torque: {e}");
        }
    }
}

/// One connection to a device provider.
pub struct Provider(UnixStream);

#[derive(Deserialize)]
struct Reading {
    q: Vec<f64>,
    #[serde(default)]
    q_age: f64,
    qd: Option<Vec<f64>>,
    load: Option<Vec<f64>>,
    volt: Option<Vec<f64>>,
    temp: Option<Vec<f64>>,
    curr: Option<Vec<f64>>,
    slow_age: Option<f64>,
    #[serde(default)]
    read_s: f64,
    #[serde(default)]
    faults: u32,
}

impl Provider {
    pub fn connect(socket: &Path) -> Result<Self, Error> {
        let stream = UnixStream::connect(socket)
            .map_err(|e| format!("no device provider on {}: {e}", socket.display()))?;
        stream.set_read_timeout(Some(PROVIDER_TIMEOUT))?;
        stream.set_write_timeout(Some(PROVIDER_TIMEOUT))?;
        Ok(Self(stream))
    }

    /// For answers nothing is waiting on, such as a rendered image.
    pub fn patient(self, timeout: Duration) -> Result<Self, Error> {
        self.0.set_read_timeout(Some(timeout))?;
        Ok(self)
    }

    pub fn ask(&mut self, request: Value) -> Result<Message, BackendError> {
        let what = request["op"].as_str().unwrap_or_default().to_owned();
        let gone = |e: std::io::Error| format!("the device provider failed to {what}: {e}");
        Message::new(request).write(&mut self.0).map_err(gone)?;
        let answer = Message::read(&mut self.0)
            .map_err(gone)?
            .ok_or("the device provider has ended")?;
        match answer.header.get("error") {
            Some(e) => Err(format!("the device provider failed to {what}: {e}").into()),
            None => Ok(answer),
        }
    }
}

impl Backend for Provider {
    fn read_state(&mut self, budget_s: f64) -> Result<ControlState, BackendError> {
        let budget = budget_s.is_finite().then_some(budget_s);
        let now = clock::monotonic();
        let answer = self.ask(json!({"op": "read", "budget_s": budget}))?;
        let r: Reading = serde_json::from_value(Value::Object(answer.header))?;
        Ok(ControlState {
            q_age: r.q_age,
            qd: r.qd,
            load: r.load,
            volt: r.volt,
            temp: r.temp,
            curr: r.curr,
            slow_age: r.slow_age.unwrap_or(f64::INFINITY),
            read_s: r.read_s,
            faults: r.faults,
            ..ControlState::at(now, r.q)
        })
    }
    fn write_positions(&mut self, q: &[f64]) -> Result<(), BackendError> {
        self.ask(json!({"op": "write", "q": q})).map(|_| ())
    }
}
