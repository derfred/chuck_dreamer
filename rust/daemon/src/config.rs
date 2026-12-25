//! The daemon's TOML file.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use chuck_rt_core::control::{LoopConfig, MotionLimits};
use chuck_rt_core::fk::ArmFk;
use chuck_rt_core::safety::SafetyLimiter;
use chuck_rt_core::trajectory::TrajectoryConfig;
use chuck_rt_core::workspace::{ConvexPiece, LimiterConfig, WorkspaceLimiter};
use serde::Deserialize;

use crate::protocol::{BoxInfo, ProfileInfo};

/// Joints in the order the arm reports them.
pub const JOINTS: [&str; 6] = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
];

pub type Joints = [f64; JOINTS.len()];

pub type Error = Box<dyn std::error::Error + Send + Sync>;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub server: Server,
    pub arm: Arm,
    #[serde(default)]
    pub control: Control,
    pub safety: Safety,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Server {
    pub socket: PathBuf,
    /// A session whose client sends nothing for this long is ended.
    #[serde(default = "idle_timeout_s")]
    pub idle_timeout_s: f64,
}

fn idle_timeout_s() -> f64 {
    30.0
}

/// Angles in radians.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Arm {
    pub driver: Driver,
    /// The rest pose.
    pub home: Joints,
    pub lower: Joints,
    pub upper: Joints,
    pub urdf: PathBuf,
    /// Encoder-zero corrections of this arm's positioning joints.
    #[serde(default)]
    pub fk_dq: [f64; 5],
    /// Where the fake arm is when the daemon starts; home if not given.
    pub fake_start: Option<Joints>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Driver {
    /// Lands on every command.
    Fake,
}

impl Driver {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fake => "fake",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Control {
    pub rate_hz: f64,
    pub coast_to_stop_s: f64,
    /// Longest measurement age the arm may keep moving on.
    pub stale_hold_s: f64,
}

impl Default for Control {
    fn default() -> Self {
        Self {
            rate_hz: 50.0,
            coast_to_stop_s: 0.1,
            stale_hold_s: 0.1,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Safety {
    /// The profile in force until a session names another.
    pub default: String,
    pub profiles: BTreeMap<String, Profile>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    /// rad/s
    pub max_velocity: PerJoint,
    /// rad/s^2
    pub max_acceleration: PerJoint,
    /// The arm stops when no action comes for this long.
    pub policy_timeout_s: f64,
    /// Actions computed from an older observation are refused.
    pub max_observation_age_s: f64,
    /// Not optional, so that leaving it out cannot remove the box.
    pub workspace: Workspace,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged, expecting = "a number, or one per joint")]
pub enum PerJoint {
    All(f64),
    Each(Joints),
}

impl PerJoint {
    fn values(&self) -> Vec<f64> {
        match self {
            Self::All(v) => vec![*v; JOINTS.len()],
            Self::Each(v) => v.to_vec(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(
    untagged,
    expecting = "workspace is \"none\", or a table with lower and upper corners"
)]
pub enum Workspace {
    Unbounded(Unbounded),
    Box(WorkspaceBox),
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Unbounded {
    None,
}

/// What the tip may not leave. Arm frame, metres.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceBox {
    pub lower: [f64; 3],
    pub upper: [f64; 3],
    /// The tip slows down within this distance of a wall.
    #[serde(default = "margin_m")]
    pub margin_m: f64,
    /// It comes to rest this far inside.
    #[serde(default = "inset_m")]
    pub inset_m: f64,
    /// It may be measured this far outside before the arm e-stops.
    #[serde(default = "breach_tolerance_m")]
    pub breach_tolerance_m: f64,
}

fn margin_m() -> f64 {
    0.05
}

fn inset_m() -> f64 {
    0.002
}

fn breach_tolerance_m() -> f64 {
    0.003
}

/// Halvings the workspace limiter tries before it holds instead.
const VERIFY_ITERS: usize = 8;

fn positive(name: &str, v: f64) -> Result<(), Error> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(format!("{name} must be positive, not {v}").into())
    }
}

impl Config {
    /// Relative paths in the file are relative to the file.
    pub fn load(path: &Path) -> Result<Self, Error> {
        let within = |e: Error| format!("{}: {e}", path.display());
        let text = std::fs::read_to_string(path).map_err(|e| within(e.into()))?;
        let dir = path.parent().unwrap_or(Path::new(""));
        Self::parse(&text, dir).map_err(|e| within(e).into())
    }

    pub fn parse(text: &str, dir: &Path) -> Result<Self, Error> {
        let mut cfg: Self = toml::from_str(text)?;
        cfg.server.socket = dir.join(&cfg.server.socket);
        cfg.arm.urdf = dir.join(&cfg.arm.urdf);
        cfg.check()?;
        Ok(cfg)
    }

    fn check(&self) -> Result<(), Error> {
        positive("server.idle_timeout_s", self.server.idle_timeout_s)?;
        positive("control.rate_hz", self.control.rate_hz)?;
        let arm = &self.arm;
        let poses = [
            ("home", Some(&arm.home)),
            ("fake_start", arm.fake_start.as_ref()),
        ];
        for (name, pose) in poses {
            let Some(pose) = pose else { continue };
            for (i, q) in pose.iter().enumerate() {
                // Written so that NaN fails it.
                if !(arm.lower[i] <= *q && *q <= arm.upper[i]) {
                    let joint = JOINTS[i];
                    return Err(format!("arm.{name}: {joint} at {q} is out of bounds").into());
                }
            }
        }
        if !self.safety.profiles.contains_key(&self.safety.default) {
            let default = &self.safety.default;
            return Err(format!("safety.default names no profile: {default:?}").into());
        }
        let fk = self.fk()?;
        for (name, p) in &self.safety.profiles {
            let within = |e: Error| format!("safety.profiles.{name}: {e}");
            positive("max_observation_age_s", p.max_observation_age_s).map_err(within)?;
            self.limits(name, 1.0 / self.control.rate_hz, &fk)
                .map_err(within)?;
        }
        Ok(())
    }

    pub fn fk(&self) -> Result<ArmFk, Error> {
        Ok(ArmFk::from_urdf_file(&self.arm.urdf, self.arm.fk_dq)?)
    }

    pub fn control_loop(&self, fk: &ArmFk) -> LoopConfig {
        LoopConfig {
            period: Duration::from_secs_f64(1.0 / self.control.rate_hz),
            budget_s: f64::INFINITY,
            fk: Some(fk.clone()),
        }
    }

    /// The limits of a profile, for a policy with the given period.
    pub fn limits(
        &self,
        profile: &str,
        policy_period_s: f64,
        fk: &ArmFk,
    ) -> Result<MotionLimits, Error> {
        let p = (self.safety.profiles.get(profile)).ok_or("no such profile")?;
        let v_max = p.max_velocity.values();
        let mut trajectory =
            TrajectoryConfig::new(v_max.clone(), p.max_acceleration.values(), policy_period_s);
        trajectory.t_brake = self.control.coast_to_stop_s;
        let workspace = match &p.workspace {
            Workspace::Unbounded(Unbounded::None) => None,
            Workspace::Box(b) => Some(WorkspaceLimiter::new(
                fk.clone(),
                vec![ConvexPiece::from_box(b.lower, b.upper)?],
                LimiterConfig {
                    margin_m: b.margin_m,
                    inset_m: b.inset_m,
                    breach_tol_m: b.breach_tolerance_m,
                    verify_iters: VERIFY_ITERS,
                },
            )?),
        };
        let safety = SafetyLimiter::new(
            self.arm.lower.to_vec(),
            self.arm.upper.to_vec(),
            v_max,
            self.control.stale_hold_s,
            workspace,
        )?;
        Ok(MotionLimits::new(trajectory, safety, p.policy_timeout_s)?)
    }
}

impl Profile {
    pub fn info(&self) -> ProfileInfo {
        ProfileInfo {
            max_velocity: self.max_velocity.values(),
            max_acceleration: self.max_acceleration.values(),
            policy_timeout_s: self.policy_timeout_s,
            max_observation_age_s: self.max_observation_age_s,
            workspace: match &self.workspace {
                Workspace::Unbounded(_) => None,
                Workspace::Box(b) => Some(BoxInfo {
                    lower: b.lower,
                    upper: b.upper,
                }),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXAMPLE: &str = include_str!("../../../configs/daemon/fake.toml");

    fn parse(text: &str) -> Result<Config, Error> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/daemon");
        Config::parse(text, &dir)
    }

    fn error(from: &str, to: &str) -> String {
        assert!(EXAMPLE.contains(from), "{from}");
        parse(&EXAMPLE.replace(from, to)).unwrap_err().to_string()
    }

    #[test]
    fn the_example_is_valid() {
        let cfg = parse(EXAMPLE).unwrap();
        assert!(cfg.safety.profiles["careful"].info().workspace.is_some());
        assert!(cfg.safety.profiles["unboxed"].info().workspace.is_none());
    }

    #[test]
    fn a_profile_has_to_say_that_it_has_no_box() {
        let e = error("workspace = \"none\"\n", "");
        assert!(e.contains("workspace"), "{e}");
        let e = error("workspace = \"none\"", "workspace = \"nome\"");
        assert!(e.contains("\"none\""), "{e}");
    }

    #[test]
    fn mistakes_are_refused() {
        assert!(error("default = \"careful\"", "default = \"x\"").contains("no profile"));
        assert!(error("driver =", "divers = 1\ndriver =").contains("divers"));
        assert!(error("rate_hz = 50.0", "rate_hz = 0.0").contains("rate_hz"));
        assert!(error("policy_timeout_s = 0.5", "policy_timeout_s = 0").contains("careful"));
        assert!(error("policy_timeout_s = 0.5", "policy_timeout_s = nan").contains("careful"));
        assert!(error("home  = [0.0", "home  = [9.0").contains("shoulder_pan"));
    }
}
