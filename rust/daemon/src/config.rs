//! What the daemon is started with: one JSON file, already composed, resolved
//! and checked by `chuck_dreamer/runtime/daemon/config.py`.

use std::path::PathBuf;
use std::time::Duration;

use chuck_rt_core::control::LoopConfig;
use chuck_rt_core::feetech::{FeetechConfig, N_SERVOS};
use chuck_rt_core::fk::ArmFk;
use chuck_rt_core::safety::SafetyLimiter;
use chuck_rt_core::serial::{Calibration, CalibrationError, Gains, ServoCalibration};
use chuck_rt_core::trajectory::TrajectoryConfig;
use chuck_rt_core::workspace::{ConvexPiece, LimiterConfig, Wall, WorkspaceLimiter};
use serde::Deserialize;

use crate::Error;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub socket: PathBuf,
    pub control: Control,
    pub backend: Backend,
    /// The arm's rest pose: what a policy is reset to.
    pub home: Vec<f64>,
    pub leader: Option<Arm>,
    pub cameras: Vec<Camera>,
    /// How often to ask the provider for its sensors; `None`: it has none.
    pub provider_sensor_hz: Option<f64>,
    /// Modalities the sensors above produce, for clients to check against.
    pub modalities: Vec<String>,
    pub status: Option<Status>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Control {
    pub rate_hz: f64,
    /// `null`: no limit.
    pub budget_s: Option<f64>,
    pub stale_hold_s: f64,
    pub policy_rate_hz: f64,
    pub coast_s: Option<f64>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub v_max: Vec<f64>,
    pub a_max: Vec<f64>,
    pub urdf: PathBuf,
    pub dq: [f64; 5],
    pub workspace: Option<Workspace>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Workspace {
    /// Convex pieces, each a list of walls `(normal, offset, open)`.
    pub pieces: Vec<Vec<([f64; 3], f64, bool)>>,
    pub margin_m: f64,
    pub inset_m: f64,
    pub breach_tol_m: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Backend {
    /// An arm that lands on every command.
    Fake,
    Feetech {
        arm: Arm,
        gains: [u8; 3],
        /// Let the arm go limp when the daemon is asked to end.
        limp_on_exit: bool,
        slow_decimation: u32,
        slow_max_skips: u32,
        stale_after_s: f64,
        temp_limit_c: f64,
        load_limit: f64,
        volt_min: f64,
    },
    /// Another process, serving a Python backend on this socket.
    Provider { socket: PathBuf },
}

/// Six STS3215 on a serial port, with lerobot's calibration of them.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Arm {
    pub port: String,
    pub baudrate: u32,
    pub timeout_s: f64,
    pub servos: [Servo; N_SERVOS],
    /// What the jaw's range maps to, radians.
    pub jaw: (f64, f64),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Servo {
    pub id: u8,
    pub range_min: i32,
    pub range_max: i32,
    pub homing_offset: i32,
    pub inverted: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Camera {
    pub modality: String,
    /// An index or a path.
    pub device: String,
    pub width: u32,
    pub height: u32,
    pub fps: Option<f64>,
    pub fourcc: Option<String>,
    pub stale_after_s: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Status {
    pub host: String,
    pub port: u16,
}

/// Seconds from the config, which must be positive.
pub fn seconds(what: &str, s: f64) -> Result<Duration, Error> {
    match Duration::try_from_secs_f64(s) {
        Ok(d) if !d.is_zero() => Ok(d),
        _ => Err(format!("{what} must be a positive number, got {s}").into()),
    }
}

impl Config {
    pub fn check(&self) -> Result<(), Error> {
        let (n, home) = (self.control.lower.len(), &self.home);
        if home.len() != n || !home.iter().all(|q| q.is_finite()) {
            return Err(format!("home must be {n} finite joint positions, got {home:?}").into());
        }
        Ok(())
    }
}

impl Control {
    pub fn build(&self) -> Result<LoopConfig, Error> {
        let period = seconds("the control period", 1.0 / self.rate_hz)?;
        let mut trajectory = TrajectoryConfig::new(
            self.v_max.clone(),
            self.a_max.clone(),
            1.0 / self.policy_rate_hz,
        );
        if let Some(coast) = self.coast_s {
            trajectory.t_brake = coast;
        }
        trajectory.validate()?;
        let fk = ArmFk::from_urdf_file(&self.urdf, self.dq)?;
        let workspace = match &self.workspace {
            None => None,
            Some(w) => Some(w.build(fk.clone())?),
        };
        let safety = SafetyLimiter::new(
            self.lower.clone(),
            self.upper.clone(),
            self.v_max.clone(),
            self.stale_hold_s,
            workspace,
        )?;
        if self.budget_s.is_some_and(|b| b.is_nan() || b < 0.0) {
            return Err("budget_s must be >= 0".into());
        }
        Ok(LoopConfig {
            period,
            budget_s: self.budget_s.unwrap_or(f64::INFINITY),
            trajectory,
            safety,
            fk: Some(fk),
        })
    }
}

impl Workspace {
    fn build(&self, fk: ArmFk) -> Result<WorkspaceLimiter<ArmFk>, Error> {
        let wall = |&(normal, offset, open): &([f64; 3], f64, bool)| Wall {
            normal: normal.into(),
            offset,
            open,
        };
        let pieces = self
            .pieces
            .iter()
            .map(|walls| ConvexPiece::new(walls.iter().map(wall).collect()))
            .collect::<Result<_, _>>()?;
        let cfg = LimiterConfig {
            margin_m: self.margin_m,
            inset_m: self.inset_m,
            breach_tol_m: self.breach_tol_m,
            verify_iters: 8,
        };
        Ok(WorkspaceLimiter::new(fk, pieces, cfg)?)
    }
}

impl Arm {
    pub fn calibration(&self) -> Result<Calibration, CalibrationError> {
        let servos = self.servos.clone().map(|s| ServoCalibration {
            id: s.id,
            range_min: s.range_min,
            range_max: s.range_max,
            inverted: s.inverted,
        });
        Calibration::new(servos, self.jaw)
    }

    pub fn homing(&self) -> [i32; N_SERVOS] {
        self.servos.clone().map(|s| s.homing_offset)
    }
}

impl Backend {
    /// The driver's schedule and gains, for the one backend that has them.
    pub fn feetech(&self) -> Option<(&Arm, FeetechConfig, Gains, bool)> {
        let Self::Feetech {
            arm,
            gains: [p, i, d],
            limp_on_exit,
            slow_decimation,
            slow_max_skips,
            stale_after_s,
            temp_limit_c,
            load_limit,
            volt_min,
        } = self
        else {
            return None;
        };
        let cfg = FeetechConfig {
            slow_decimation: *slow_decimation,
            slow_max_skips: *slow_max_skips,
            stale_after_s: *stale_after_s,
            temp_limit_c: *temp_limit_c,
            load_limit: *load_limit,
            volt_min: *volt_min,
        };
        let gains = Gains {
            p: *p,
            i: *i,
            d: *d,
        };
        Some((arm, cfg, gains, *limp_on_exit))
    }
}
