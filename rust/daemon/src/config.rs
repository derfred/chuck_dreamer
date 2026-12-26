//! The daemon's TOML file.

use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use chuck_rt_core::control::{LoopConfig, MotionLimits};
use chuck_rt_core::feetech::{FeetechConfig, N_SERVOS};
use chuck_rt_core::fk::{ArmFk, TipModel, positioning};
use chuck_rt_core::safety::SafetyLimiter;
use chuck_rt_core::serial::{Calibration, Gains, ServoCalibration};
use chuck_rt_core::trajectory::TrajectoryConfig;
use chuck_rt_core::workspace::{ConvexPiece, Face, LimiterConfig, WorkspaceLimiter};
use nalgebra::{Isometry3, Matrix3, UnitQuaternion, Vector3};
use serde::Deserialize;

use crate::camera::DECODABLE;
use crate::protocol::{BoxInfo, ProfileInfo};
use crate::simulator;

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

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub server: Server,
    pub arm: Arm,
    #[serde(default)]
    pub control: Control,
    pub safety: Safety,
    #[serde(default)]
    pub recording: Recording,
    /// The camera `x` is offered as the modality `camera/x`.
    #[serde(default)]
    pub cameras: BTreeMap<String, Camera>,
    /// Offered as the modality `leader`.
    pub leader: Option<Leader>,
    pub http: Option<Http>,
    /// The file this is from.
    #[serde(skip)]
    pub file: PathBuf,
    #[serde(skip)]
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Server {
    pub socket: PathBuf,
    /// A session whose client sends nothing for this long is ended.
    #[serde(default = "idle_timeout_s")]
    pub idle_timeout_s: f64,
    /// Also over the network, for those who have the token.
    pub listen: Option<SocketAddr>,
    pub token_file: Option<PathBuf>,
}

impl Server {
    /// The address to listen on, and who may connect.
    pub fn network(&self) -> Result<Option<(SocketAddr, Token)>, Error> {
        match (self.listen, &self.token_file) {
            (Some(listen), Some(file)) => Ok(Some((listen, Token::read(file)?))),
            (Some(_), None) => Err("server.listen needs server.token_file".into()),
            (None, Some(_)) => Err("server.token_file does nothing without server.listen".into()),
            (None, None) => Ok(None),
        }
    }
}

fn idle_timeout_s() -> f64 {
    30.0
}

/// Angles in radians.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Arm {
    pub driver: Driver,
    /// The rest pose; `ready` if not given.
    #[serde(default = "not_given")]
    pub home: Joints,
    /// Where work starts from; `home` if not given.
    #[serde(default = "not_given")]
    pub ready: Joints,
    pub lower: Joints,
    pub upper: Joints,
    pub urdf: PathBuf,
    /// Encoder-zero corrections of this arm's positioning joints.
    #[serde(default)]
    pub fk_dq: [f64; 5],
    /// Where the table is: the file that `extract-table-to-arm` keeps, or one
    /// like it. Without it there are no table coordinates.
    pub table: Option<PathBuf>,
    /// Where the fake arm is when the daemon starts; home if not given.
    pub fake_start: Option<Joints>,
    /// For the driver `feetech`, and only for that.
    pub feetech: Option<Servos>,
    /// For the driver `mujoco`, and only for that.
    pub mujoco: Option<Mujoco>,
}

/// A robot that the daemon simulates, in one of the training scenes.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mujoco {
    /// The interpreter that has `chuck_dreamer` installed.
    pub python: PathBuf,
    /// Of the scene; a different one every time if not given.
    pub seed: Option<u64>,
    /// Show the scene in a window.
    #[serde(default)]
    pub viewer: bool,
    /// More about the scene: `key=value` of the project's own config, like `-o`.
    #[serde(default)]
    pub options: Vec<String>,
}

/// Not a pose. Replaced when the config is read.
fn not_given() -> Joints {
    [f64::NAN; JOINTS.len()]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Driver {
    /// Lands on every command.
    Fake,
    /// The SO-101's six STS3215 servos on a serial port, real or simulated.
    Feetech,
    /// Those, simulated in MuJoCo by a process that the daemon starts.
    Mujoco,
}

impl Driver {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fake => "fake",
            Self::Feetech => "feetech",
            Self::Mujoco => "mujoco",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Servos {
    pub port: String,
    /// lerobot's calibration file of this arm.
    pub calibration: PathBuf,
    #[serde(default = "baudrate")]
    pub baudrate: u32,
    /// How long to wait for an answer.
    #[serde(default = "timeout_s")]
    pub timeout_s: f64,
    /// Gains of the servos' own position loop; the defaults are lerobot's. A
    /// low `p` makes the arm sag.
    #[serde(default = "p_gain")]
    pub p_gain: u8,
    #[serde(default)]
    pub i_gain: u8,
    #[serde(default = "d_gain")]
    pub d_gain: u8,
    /// Let the arm go limp when the daemon is asked to end. It keeps holding
    /// when the daemon fails or is killed.
    #[serde(default = "limp_on_exit")]
    pub limp_on_exit: bool,
    /// Age at which the last position is reported as stale.
    #[serde(default = "stale_after_s")]
    pub stale_after_s: f64,
    /// Without an answer for this long the daemon gives up on the arm.
    #[serde(default = "lost_after_s")]
    pub lost_after_s: f64,
    #[serde(default = "temp_limit_c")]
    pub temp_limit_c: f64,
    /// Fraction of the full torque.
    #[serde(default = "load_limit")]
    pub load_limit: f64,
    #[serde(default = "volt_min")]
    pub volt_min: f64,
}

fn baudrate() -> u32 {
    1_000_000
}

fn timeout_s() -> f64 {
    0.010
}

fn p_gain() -> u8 {
    16
}

fn d_gain() -> u8 {
    32
}

fn limp_on_exit() -> bool {
    true
}

fn stale_after_s() -> f64 {
    0.1
}

fn lost_after_s() -> f64 {
    1.0
}

fn temp_limit_c() -> f64 {
    65.0
}

fn load_limit() -> f64 {
    0.9
}

fn volt_min() -> f64 {
    9.0
}

/// Ticks between reads of the motor currents, which take a transaction of
/// their own, and how many may be skipped for lack of time.
const SLOW_DECIMATION: u32 = 25;
const SLOW_MAX_SKIPS: u32 = 200;

/// A servo's entry in lerobot's calibration file.
#[derive(Debug, Deserialize)]
struct CalibratedServo {
    id: u8,
    drive_mode: i32,
    homing_offset: i32,
    range_min: i32,
    range_max: i32,
}

impl Servos {
    /// With the defaults.
    fn on(port: String, calibration: PathBuf) -> Self {
        Self {
            port,
            calibration,
            baudrate: baudrate(),
            timeout_s: timeout_s(),
            p_gain: p_gain(),
            i_gain: 0,
            d_gain: d_gain(),
            limp_on_exit: limp_on_exit(),
            stale_after_s: stale_after_s(),
            lost_after_s: lost_after_s(),
            temp_limit_c: temp_limit_c(),
            load_limit: load_limit(),
            volt_min: volt_min(),
        }
    }

    fn check(&self) -> Result<(), Error> {
        for (name, v) in [
            ("timeout_s", self.timeout_s),
            ("stale_after_s", self.stale_after_s),
            ("lost_after_s", self.lost_after_s),
            ("temp_limit_c", self.temp_limit_c),
            ("load_limit", self.load_limit),
            ("volt_min", self.volt_min),
        ] {
            positive(&format!("arm.feetech.{name}"), v)?;
        }
        Ok(())
    }

    pub fn timeout(&self) -> Result<Duration, Error> {
        Ok(Duration::try_from_secs_f64(self.timeout_s)?)
    }

    pub fn gains(&self) -> Gains {
        Gains {
            p: self.p_gain,
            i: self.i_gain,
            d: self.d_gain,
        }
    }

    pub fn schedule(&self) -> FeetechConfig {
        FeetechConfig {
            slow_decimation: SLOW_DECIMATION,
            slow_max_skips: SLOW_MAX_SKIPS,
            stale_after_s: self.stale_after_s,
            lost_after_s: self.lost_after_s,
            temp_limit_c: self.temp_limit_c,
            load_limit: self.load_limit,
            volt_min: self.volt_min,
            limp_on_exit: self.limp_on_exit,
        }
    }

    /// The arm's calibration, and the homing offsets its servos should have.
    pub fn calibration(&self, arm: &Arm) -> Result<(Calibration, [i32; N_SERVOS]), Error> {
        calibration(&self.calibration, arm)
    }
}

/// A second SO-101 that a person moves, for the first to follow.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Leader {
    pub port: String,
    /// lerobot's calibration file of the leader. The range of its gripper is
    /// mapped onto that of the arm's.
    pub calibration: PathBuf,
    #[serde(default = "baudrate")]
    pub baudrate: u32,
    #[serde(default = "timeout_s")]
    pub timeout_s: f64,
    #[serde(default = "leader_rate_hz")]
    pub rate_hz: f64,
    /// An older pose does not count as where it is.
    #[serde(default = "leader_stale_after_s")]
    pub stale_after_s: f64,
}

fn leader_rate_hz() -> f64 {
    50.0
}

fn leader_stale_after_s() -> f64 {
    0.2
}

impl Leader {
    fn check(&self, arm: Option<&Servos>) -> Result<(), Error> {
        positive("leader.timeout_s", self.timeout_s)?;
        positive("leader.rate_hz", self.rate_hz)?;
        positive("leader.stale_after_s", self.stale_after_s)?;
        if self.stale_after_s <= 1.0 / self.rate_hz {
            return Err("leader.stale_after_s is shorter than the time between two reads".into());
        }
        if arm.is_some_and(|a| a.port == self.port) {
            return Err(format!("the leader and the arm are both on {}", self.port).into());
        }
        Ok(())
    }
}

/// The status for others to read, and buttons for those with the token.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Http {
    pub listen: SocketAddr,
    /// Not the token itself, since the config goes into every recording.
    pub token_file: Option<PathBuf>,
}

impl Http {
    pub fn token(&self) -> Result<Option<Token>, Error> {
        self.token_file.as_deref().map(Token::read).transpose()
    }
}

/// A secret shared with those who may use something.
pub struct Token(String);

const MIN_TOKEN: usize = 16;

impl Token {
    /// The content of a file, but for space around it.
    pub fn read(file: &Path) -> Result<Self, Error> {
        let within = |e: Error| format!("{}: {e}", file.display());
        let text = std::fs::read_to_string(file).map_err(|e| within(e.into()))?;
        Ok(Self::new(text.trim()).map_err(within)?)
    }

    fn new(token: &str) -> Result<Self, Error> {
        let printable = token.bytes().all(|b| b.is_ascii_graphic());
        if token.len() < MIN_TOKEN || !printable {
            return Err(format!("a token has at least {MIN_TOKEN} letters and digits").into());
        }
        Ok(Self(token.into()))
    }

    /// Takes as long whether the first letter is wrong or the last.
    pub fn is(&self, given: &str) -> bool {
        let differ = |(a, b): (u8, u8)| a ^ b;
        let pairs = self.0.bytes().zip(given.bytes());
        self.0.len() == given.len() && pairs.map(differ).fold(0, |all, d| all | d) == 0
    }
}

/// From lerobot's file, with the homing offsets the servos should have. The jaw
/// has the range it has in `arm`.
pub fn calibration(file: &Path, arm: &Arm) -> Result<(Calibration, [i32; N_SERVOS]), Error> {
    let within = |e: Error| format!("{}: {e}", file.display());
    let text = std::fs::read_to_string(file).map_err(|e| within(e.into()))?;
    parse_calibration(&text, arm).map_err(|e| within(e).into())
}

fn parse_calibration(text: &str, arm: &Arm) -> Result<(Calibration, [i32; N_SERVOS]), Error> {
    let file: BTreeMap<String, CalibratedServo> = serde_json::from_str(text)?;
    let servos = JOINTS
        .iter()
        .map(|&joint| file.get(joint).ok_or(format!("no entry for {joint}")))
        .collect::<Result<Vec<_>, _>>()?;
    let jaw = N_SERVOS - 1;
    let calibration = Calibration::new(
        std::array::from_fn(|i| ServoCalibration {
            id: servos[i].id,
            range_min: servos[i].range_min,
            range_max: servos[i].range_max,
            inverted: servos[i].drive_mode != 0,
        }),
        (arm.lower[jaw], arm.upper[jaw]),
    )?;
    Ok((
        calibration,
        std::array::from_fn(|i| servos[i].homing_offset),
    ))
}

/// In spite of its name in Python, `table_to_arm`, this goes from the arm to
/// the table: `p_table = R p_arm + t`, metres.
#[derive(Debug, Deserialize)]
struct TableFile {
    #[serde(rename = "R")]
    r: [[f64; 3]; 3],
    t: [f64; 3],
}

fn parse_table(text: &str) -> Result<Isometry3<f64>, Error> {
    let TableFile { r, t } = serde_json::from_str(text)?;
    let r = Matrix3::from_fn(|row, column| r[row][column]);
    // Written so that NaN fails it.
    let turns = (r * r.transpose() - Matrix3::identity()).amax() < 1e-6 && r.determinant() > 0.0;
    if !turns {
        return Err("R is not a rotation".into());
    }
    let turn = UnitQuaternion::from_matrix(&r);
    Ok(Isometry3::from_parts(t.into(), turn))
}

impl Arm {
    /// From arm to table coordinates, if the daemon knows them.
    pub fn table(&self) -> Result<Option<Isometry3<f64>>, Error> {
        let Some(path) = &self.table else {
            return Ok(None);
        };
        let within = |e: Error| format!("{}: {e}", path.display());
        let text = std::fs::read_to_string(path).map_err(|e| within(e.into()))?;
        Ok(Some(parse_table(&text).map_err(within)?))
    }

    /// The servos to drive, if it has any. Those of the driver `mujoco` are only
    /// known once the simulator runs.
    pub fn servos(&self) -> Result<Option<&Servos>, Error> {
        match (self.driver, &self.mujoco) {
            (Driver::Mujoco, None) => return Err("the driver mujoco needs arm.mujoco".into()),
            (Driver::Fake | Driver::Feetech, Some(_)) => {
                return Err("arm.mujoco is for the driver mujoco".into());
            }
            (Driver::Mujoco, Some(_)) if self.table.is_some() => {
                return Err("with the driver mujoco the scene says where the table is".into());
            }
            _ => {}
        }
        match (self.driver, &self.feetech, self.fake_start) {
            (Driver::Fake, None, _) | (Driver::Mujoco, None, None) => Ok(None),
            (Driver::Feetech, Some(servos), None) => Ok(Some(servos)),
            (Driver::Fake | Driver::Mujoco, Some(_), _) => {
                let driver = self.driver.as_str();
                Err(format!("arm.feetech is not for the driver {driver}").into())
            }
            (Driver::Feetech, None, _) => Err("the driver feetech needs arm.feetech".into()),
            (Driver::Feetech | Driver::Mujoco, _, Some(_)) => {
                Err("arm.fake_start is for the driver fake".into())
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Control {
    pub rate_hz: f64,
    pub coast_to_stop_s: f64,
    /// Longest measurement age the arm may keep moving on.
    pub stale_hold_s: f64,
    /// What reading the arm may take per tick; no limit if not given.
    pub read_budget_s: Option<f64>,
}

impl Default for Control {
    fn default() -> Self {
        Self {
            rate_hz: 50.0,
            coast_to_stop_s: 0.1,
            stale_hold_s: 0.1,
            read_budget_s: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Safety {
    /// The profile in force until a session names another.
    pub default: String,
    /// How fast the arm goes home or to its ready pose by itself, rad/s.
    #[serde(default = "return_velocity")]
    pub return_velocity: PerJoint,
    pub profiles: BTreeMap<String, Profile>,
}

fn return_velocity() -> PerJoint {
    PerJoint::All(0.2)
}

/// rad/s^2
const RETURN_ACCELERATION: f64 = 0.5;

#[derive(Debug, Clone, PartialEq, Deserialize)]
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

#[derive(Debug, Clone, PartialEq, Deserialize)]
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

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(
    untagged,
    expecting = "workspace is \"none\", or a table with lower and upper corners"
)]
pub enum Workspace {
    Unbounded(Unbounded),
    Box(WorkspaceBox),
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Unbounded {
    None,
}

/// What the tip may not leave. Arm frame, metres.
#[derive(Debug, Clone, PartialEq, Deserialize)]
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
    /// For a rest pose outside the box: a corridor from the box to a cube of
    /// this half-width around the tip there. The tip may be in it as well.
    pub funnel_m: Option<f64>,
    /// The face it starts from; by default the one the rest pose is furthest
    /// beyond, but not the floor if there is a choice.
    pub funnel_face: Option<String>,
}

impl WorkspaceBox {
    /// Where the corridor leaves the box, if there is one.
    fn face(&self, home: &Vector3<f64>) -> Result<Option<Face>, Error> {
        let Some(named) = &self.funnel_face else {
            return Ok(Face::towards(self.lower, self.upper, home));
        };
        if self.funnel_m.is_none() {
            return Err("funnel_face does nothing without funnel_m".into());
        }
        let face = Face::named(named).ok_or(format!(
            "no face {named:?}; there are x-, x+, y-, y+, z-, z+"
        ))?;
        // A rest pose inside needs no corridor, whatever its face would be.
        Ok(Face::towards(self.lower, self.upper, home).map(|_| face))
    }

    /// `home`: the tip at the rest pose, which has to be inside.
    fn pieces(&self, home: &Vector3<f64>) -> Result<Vec<ConvexPiece>, Error> {
        let only_box = ConvexPiece::from_box(self.lower, self.upper)?;
        if let Some(radius) = self.funnel_m {
            positive("funnel_m", radius)?;
        }
        let Some(face) = self.face(home)? else {
            return Ok(vec![only_box]);
        };
        let Some(radius) = self.funnel_m else {
            return Err(format!(
                "at arm.home the tip is at [{:.3}, {:.3}, {:.3}], beyond the face {} of the box. \
                 Make the box larger, or set funnel_m for a corridor to it",
                home.x,
                home.y,
                home.z,
                face.name()
            )
            .into());
        };
        Ok(ConvexPiece::box_with_corridor(
            self.lower, self.upper, face, home, radius,
        )?)
    }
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

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recording {
    /// Where the sessions that ask for it are recorded; without it, none are.
    pub dir: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Camera {
    pub driver: CameraDriver,
    /// The device node, or the socket of the program that has the frames. With
    /// `avfoundation`, the camera's ID or name. Not for the driver `mujoco`.
    pub device: Option<PathBuf>,
    /// Of its images. It has to have a mode with just this size.
    pub width: usize,
    pub height: usize,
    #[serde(default = "fps")]
    pub fps: f64,
    /// For the driver `v4l2`: the format to ask for, instead of the best one.
    pub fourcc: Option<String>,
    /// An older frame does not count as what the camera sees.
    #[serde(default = "camera_stale_after_s")]
    pub stale_after_s: f64,
    /// What it looks at, for those who choose a modality.
    pub description: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraDriver {
    /// A USB camera, on Linux.
    V4l2,
    /// A webcam, on macOS.
    Avfoundation,
    /// Another program, such as a simulation.
    Socket,
    /// The scene's camera, with the arm's driver `mujoco`.
    Mujoco,
}

fn fps() -> f64 {
    30.0
}

fn camera_stale_after_s() -> f64 {
    0.5
}

/// Larger than any camera's, and small enough to multiply.
const MAX_IMAGE_SIDE: usize = 10_000;

impl Camera {
    /// Checked to be there, unless it is a simulated one.
    pub fn device(&self) -> &Path {
        self.device.as_deref().unwrap_or(Path::new(""))
    }

    pub fn fourcc(&self) -> Option<[u8; 4]> {
        self.fourcc.as_ref()?.as_bytes().try_into().ok()
    }

    fn check(&self) -> Result<(), Error> {
        let sides = 1..=MAX_IMAGE_SIDE;
        if !sides.contains(&self.width) || !sides.contains(&self.height) {
            return Err(format!("cannot be {}x{}", self.width, self.height).into());
        }
        positive("fps", self.fps)?;
        positive("stale_after_s", self.stale_after_s)?;
        if self.stale_after_s <= 1.0 / self.fps {
            return Err("stale_after_s is shorter than the time between two frames".into());
        }
        match (self.driver, &self.device) {
            (CameraDriver::Mujoco, Some(_)) => {
                return Err("the driver mujoco takes no device".into());
            }
            (CameraDriver::V4l2 | CameraDriver::Avfoundation | CameraDriver::Socket, None) => {
                return Err("device is missing".into());
            }
            _ => {}
        }
        let Some(fourcc) = &self.fourcc else {
            return Ok(());
        };
        if self.driver != CameraDriver::V4l2 {
            return Err("fourcc is for the driver v4l2".into());
        }
        if !self.fourcc().is_some_and(|f| DECODABLE.contains(&f)) {
            let known = DECODABLE.map(|f| f.escape_ascii().to_string()).join(", ");
            return Err(format!("cannot decode {fourcc:?}, only {known}").into());
        }
        Ok(())
    }
}

impl Config {
    /// Relative paths in the file are relative to the file.
    pub fn load(path: &Path) -> Result<Self, Error> {
        let within = |e: Error| format!("{}: {e}", path.display());
        let text = std::fs::read_to_string(path).map_err(|e| within(e.into()))?;
        let dir = path.parent().unwrap_or(Path::new(""));
        let mut cfg = Self::parse(&text, dir).map_err(within)?;
        cfg.file = path.into();
        cfg.text = text;
        Ok(cfg)
    }

    pub fn parse(text: &str, dir: &Path) -> Result<Self, Error> {
        let mut cfg: Self = toml::from_str(text)?;
        let given = |pose: &Joints| !pose[0].is_nan();
        match (given(&cfg.arm.home), given(&cfg.arm.ready)) {
            (true, false) => cfg.arm.ready = cfg.arm.home,
            (false, true) => cfg.arm.home = cfg.arm.ready,
            (false, false) => return Err("arm.ready is missing".into()),
            (true, true) => {}
        }
        cfg.server.socket = dir.join(&cfg.server.socket);
        cfg.arm.urdf = dir.join(&cfg.arm.urdf);
        if let Some(servos) = &mut cfg.arm.feetech {
            servos.calibration = dir.join(&servos.calibration);
        }
        if let Some(leader) = &mut cfg.leader {
            leader.calibration = dir.join(&leader.calibration);
        }
        cfg.server.token_file = cfg.server.token_file.map(|f| dir.join(f));
        if let Some(http) = &mut cfg.http {
            http.token_file = http.token_file.as_ref().map(|f| dir.join(f));
        }
        if let Some(mujoco) = &mut cfg.arm.mujoco {
            mujoco.python = dir.join(&mujoco.python);
        }
        cfg.arm.table = cfg.arm.table.map(|t| dir.join(t));
        cfg.recording.dir = cfg.recording.dir.map(|d| dir.join(d));
        for camera in cfg.cameras.values_mut() {
            if camera.driver == CameraDriver::Avfoundation {
                continue; // Its device is no path.
            }
            camera.device = camera.device.as_ref().map(|d| dir.join(d));
        }
        cfg.check()?;
        Ok(cfg)
    }

    fn check(&self) -> Result<(), Error> {
        positive("server.idle_timeout_s", self.server.idle_timeout_s)?;
        positive("control.rate_hz", self.control.rate_hz)?;
        if let Some(budget) = self.control.read_budget_s {
            positive("control.read_budget_s", budget)?;
        }
        let arm = &self.arm;
        let servos = arm.servos()?;
        if let Some(servos) = servos {
            servos.check()?;
        }
        if let Some(leader) = &self.leader {
            leader.check(servos)?;
        }
        let poses = [
            ("home", Some(&arm.home)),
            ("ready", Some(&arm.ready)),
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
        for (name, camera) in &self.cameras {
            let plain = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
            if name.is_empty() || !name.chars().all(plain) {
                return Err(format!("a camera cannot be called {name:?}").into());
            }
            let within = |e: Error| format!("cameras.{name}: {e}");
            camera.check().map_err(within)?;
        }
        let filmed = |c: &&Camera| c.driver == CameraDriver::Mujoco;
        match self.cameras.values().filter(filmed).count() {
            0 => {}
            1 if arm.driver == Driver::Mujoco => {}
            1 => return Err("a camera has the driver mujoco, but the arm has not".into()),
            _ => return Err("the MuJoCo scene has only one camera".into()),
        }
        let fk = self.fk()?;
        for (name, p) in &self.safety.profiles {
            let within = |e: Error| format!("safety.profiles.{name}: {e}");
            positive("max_observation_age_s", p.max_observation_age_s).map_err(within)?;
            let limits = self
                .limits(name, 1.0 / self.control.rate_hz, &fk)
                .map_err(within)?;
            let by = limits.safety().outside_by(&arm.ready);
            if by > 0.0 {
                let message = format!("at arm.ready the tip is {by:.3} m outside the box");
                return Err(within(message.into()).into());
            }
        }
        self.return_limits()
            .map_err(|e| format!("safety.return_velocity: {e}"))?;
        Ok(())
    }

    /// With the serial port, the camera and the table that a simulator has put
    /// into `directory`, in place of the drivers `mujoco`.
    pub fn simulated_in(&self, directory: &Path) -> Self {
        let mut cfg = self.clone();
        let port = simulator::port(directory);
        cfg.arm.driver = Driver::Feetech;
        cfg.arm.mujoco = None;
        cfg.arm.feetech = Some(Servos::on(
            port.to_string_lossy().into_owned(),
            simulator::calibration(directory),
        ));
        cfg.arm.table = Some(simulator::table(directory));
        for camera in cfg.cameras.values_mut() {
            if camera.driver == CameraDriver::Mujoco {
                camera.driver = CameraDriver::Socket;
                camera.device = Some(simulator::camera(directory));
            }
        }
        cfg
    }

    /// What is different in `new`, by the names in the file: what a running
    /// daemon can take over, and what it cannot.
    pub fn changes(&self, new: &Self) -> (Vec<String>, Vec<String>) {
        let (old, fixed) = (&self.control, |same: bool, name| {
            (!same).then(|| String::from(name))
        });
        let needs_restart = [
            fixed(self.server.socket == new.server.socket, "server.socket"),
            fixed(self.server.listen == new.server.listen, "server.listen"),
            fixed(
                self.server.token_file == new.server.token_file,
                "server.token_file",
            ),
            fixed(self.arm == new.arm, "arm"),
            fixed(self.cameras == new.cameras, "cameras"),
            fixed(self.leader == new.leader, "leader"),
            fixed(self.http == new.http, "http"),
            fixed(old.rate_hz == new.control.rate_hz, "control.rate_hz"),
            fixed(
                old.read_budget_s == new.control.read_budget_s,
                "control.read_budget_s",
            ),
        ];
        let mut changed = Vec::new();
        let mut live = |same: bool, name: &str| {
            if !same {
                changed.push(name.to_owned());
            }
        };
        live(
            self.server.idle_timeout_s == new.server.idle_timeout_s,
            "server.idle_timeout_s",
        );
        live(
            old.coast_to_stop_s == new.control.coast_to_stop_s,
            "control.coast_to_stop_s",
        );
        live(
            old.stale_hold_s == new.control.stale_hold_s,
            "control.stale_hold_s",
        );
        live(self.recording == new.recording, "recording");
        live(self.safety.default == new.safety.default, "safety.default");
        live(
            self.safety.return_velocity == new.safety.return_velocity,
            "safety.return_velocity",
        );
        let (was, is) = (&self.safety.profiles, &new.safety.profiles);
        let names: BTreeSet<_> = was.keys().chain(is.keys()).collect();
        for name in names {
            live(
                was.get(name) == is.get(name),
                &format!("safety.profiles.{name}"),
            );
        }
        (changed, needs_restart.into_iter().flatten().collect())
    }

    pub fn fk(&self) -> Result<ArmFk, Error> {
        Ok(ArmFk::from_urdf_file(&self.arm.urdf, self.arm.fk_dq)?)
    }

    pub fn control_loop(&self, fk: &ArmFk) -> LoopConfig {
        LoopConfig {
            period: Duration::from_secs_f64(1.0 / self.control.rate_hz),
            budget_s: self.control.read_budget_s.unwrap_or(f64::INFINITY),
            fk: Some(fk.clone()),
        }
    }

    /// Those for the arm's own way home. They have no box.
    pub fn return_limits(&self) -> Result<MotionLimits, Error> {
        let v_max = self.safety.return_velocity.values();
        let a_max = vec![RETURN_ACCELERATION; v_max.len()];
        let mut trajectory = TrajectoryConfig::new(v_max.clone(), a_max, 0.1);
        trajectory.t_brake = self.control.coast_to_stop_s;
        let (lower, upper) = (self.arm.lower.to_vec(), self.arm.upper.to_vec());
        let safety = SafetyLimiter::new(lower, upper, v_max, self.control.stale_hold_s, None)?;
        // No policy has a part in it.
        Ok(MotionLimits::new(trajectory, safety, 1.0)?)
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
                b.pieces(&fk.tip(&positioning(&self.arm.home)))?,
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
                    funnel_m: b.funnel_m,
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
    fn home_and_ready_stand_in_for_each_other() {
        let cfg = parse(EXAMPLE).unwrap();
        assert_eq!(cfg.arm.ready, cfg.arm.home);
        let ready = parse(&EXAMPLE.replace("home  =", "ready =")).unwrap();
        assert_eq!(
            (ready.arm.home, ready.arm.ready),
            (cfg.arm.home, cfg.arm.home)
        );
        let line = "home  = [0.0, -0.5, 0.8, 0.8, 0.0, 0.3]\n";
        assert!(error(line, "").contains("arm.ready"));
        let e = error(line, "ready = [0.0]\n");
        assert!(e.contains("ready"), "{e}");
        let e = error("[safety]\n", "[safety]\nreturn_velocity = 0.0\n");
        assert!(e.contains("return_velocity"), "{e}");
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
        assert!(error("\"fake\"", "\"feetech\"").contains("arm.feetech"));
    }

    #[test]
    fn a_rest_pose_outside_the_box_needs_a_funnel() {
        let folded = EXAMPLE.replace(
            "home  = [0.0, -0.5, 0.8, 0.8, 0.0, 0.3]",
            "home  = [0.0, -1.57, 1.57, 1.2, 0.0, 0.0]",
        );
        let with = |more: &str| {
            let upper = "upper = [0.45, 0.20, 0.30]";
            parse(&folded.replace(upper, &format!("{upper}\n{more}")))
        };
        let e = with("").unwrap_err().to_string();
        assert!(e.contains("careful") && e.contains("face x-"), "{e}");
        assert!(with("funnel_m = 0.03").is_ok());
        for (more, about) in [
            ("funnel_m = 0.0", "positive"),
            ("funnel_face = \"x-\"", "without funnel_m"),
            ("funnel_m = 0.03\nfunnel_face = \"up\"", "\"up\""),
            ("funnel_m = 0.03\nfunnel_face = \"y+\"", "not beyond"),
        ] {
            let e = with(more).unwrap_err().to_string();
            assert!(e.contains(about), "{e}");
        }
        // Where it is not needed it does nothing.
        let upper = "upper = [0.45, 0.20, 0.30]";
        assert!(parse(&EXAMPLE.replace(upper, &format!("{upper}\nfunnel_m = 0.03"))).is_ok());
    }

    #[test]
    fn mistakes_about_cameras_are_refused() {
        let camera = "[cameras.front]\ndriver = \"v4l2\"\ndevice = \"/dev/video0\"\nwidth = 640\nheight = 480\n";
        let with = |more: &str| parse(&format!("{EXAMPLE}\n{camera}{more}"));
        assert_eq!(with("").unwrap().cameras["front"].fps, 30.0);
        assert!(with("fourcc = \"YUYV\"").is_ok());
        for (more, about) in [
            ("fourcc = \"H264\"", "MJPG"),
            ("fps = 0", "fps"),
            ("fps = 1.5", "stale_after_s"),
            ("size = 3", "size"),
        ] {
            let e = with(more).unwrap_err().to_string();
            assert!(e.contains(about), "{e}");
        }
        let nameless = format!("{EXAMPLE}\n{}", camera.replace("front", "\"a/b\""));
        assert!(parse(&nameless).unwrap_err().to_string().contains("a/b"));
    }

    #[test]
    fn only_a_device_that_is_a_path_is_relative_to_the_file() {
        for (driver, device) in [("v4l2", "/etc/cam"), ("avfoundation", "cam")] {
            let camera = format!(
                "[cameras.x]\ndriver = {driver:?}\ndevice = \"cam\"\nwidth = 64\nheight = 48\n"
            );
            let text = format!("{EXAMPLE}\n{camera}");
            let text = text.replace(
                "../../assets",
                concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets"),
            );
            let cfg = Config::parse(&text, Path::new("/etc")).unwrap();
            assert_eq!(cfg.cameras["x"].device(), Path::new(device));
            let without = text.replace("device = \"cam\"\n", "");
            let e = parse(&without).unwrap_err().to_string();
            assert!(e.contains("device is missing"), "{e}");
        }
    }

    #[test]
    fn a_table_is_a_rotation_and_a_translation() {
        let table = |r: &str| parse_table(&format!(r#"{{"R": {r}, "t": [0.1, 0, 0], "n": 5}}"#));
        let turned = table("[[0, -1, 0], [1, 0, 0], [0, 0, 1]]").unwrap();
        let p = turned.transform_point(&[0.2, 0.0, 0.3].into());
        assert!((p - nalgebra::Point3::new(0.1, 0.2, 0.3)).norm() < 1e-12);
        for bad in [
            "[[1, 0, 0], [0, 1, 0], [0, 0, -1]]",
            "[[1, 0, 0], [0, 2, 0], [0, 0, 1]]",
        ] {
            assert!(table(bad).unwrap_err().to_string().contains("rotation"));
        }
        let missing = EXAMPLE.replace("[recording]", "table = \"nowhere.json\"\n[recording]");
        assert!(parse(&missing).unwrap().arm.table().is_err());
    }

    const SO101: &str = include_str!("../../../configs/daemon/so101.toml");

    #[test]
    fn the_real_arm_is_not_the_fake_one() {
        let cfg = parse(SO101).unwrap();
        assert!(cfg.arm.servos().unwrap().is_some());
        let bad = SO101.replace("\"feetech\"", "\"fake\"");
        assert!(parse(&bad).unwrap_err().to_string().contains("fake"));
    }

    #[test]
    fn mistakes_about_the_simulation_are_refused() {
        const MUJOCO: &str = include_str!("../../../configs/daemon/mujoco.toml");
        assert!(parse(MUJOCO).unwrap().arm.servos().unwrap().is_none());
        let arm = "driver = \"mujoco\"\nhome";
        let camera = "[cameras.front]\ndriver = \"mujoco\"\n";
        let second = "[cameras.side]\ndriver = \"mujoco\"\nwidth = 64\nheight = 48\n";
        for (from, to, about) in [
            (arm, "driver = \"feetech\"\nhome", "arm.mujoco"),
            (
                arm,
                "table = \"t.json\"\ndriver = \"mujoco\"\nhome",
                "table",
            ),
            (
                arm,
                "fake_start = [0, 0, 0, 0, 0, 0]\ndriver = \"mujoco\"\nhome",
                "fake_start",
            ),
            ("[arm.mujoco]\n", "[arm.mujoco]\nport = 1\n", "port"),
            (
                camera,
                &format!("{camera}device = \"/dev/video0\"\n"),
                "no device",
            ),
            (
                camera,
                "[cameras.front]\ndriver = \"socket\"\n",
                "device is missing",
            ),
            (camera, &format!("{second}{camera}"), "one camera"),
        ] {
            assert!(MUJOCO.contains(from), "{from}");
            let e = parse(&MUJOCO.replace(from, to)).unwrap_err().to_string();
            assert!(e.contains(about), "{e}");
        }
        let e = parse(&format!("{EXAMPLE}\n{second}"))
            .unwrap_err()
            .to_string();
        assert!(e.contains("the arm has not"), "{e}");
    }

    #[test]
    fn mistakes_about_the_leader_are_refused() {
        let with = |more: &str| {
            let leader = "[leader]\ncalibration = \"leader.json\"\n";
            parse(&format!("{SO101}\n{leader}{more}"))
        };
        assert!(with("port = \"/dev/ttyACM1\"").is_ok());
        for (more, about) in [
            ("port = \"/dev/ttyACM0\"", "both on"),
            ("port = \"/dev/x\"\nrate_hz = 2", "stale_after_s"),
            ("port = \"/dev/x\"\nrate_hz = nan", "rate_hz"),
            ("port = \"/dev/x\"\nhome = 1", "home"),
        ] {
            let e = with(more).unwrap_err().to_string();
            assert!(e.contains(about), "{e}");
        }
    }

    #[test]
    fn a_token_is_long_and_compared_whole() {
        let token = Token::new("0123456789abcdef").unwrap();
        assert!(token.is("0123456789abcdef"));
        for wrong in [
            "",
            "0123456789abcdeF",
            "0123456789abcde",
            "0123456789abcdef0",
        ] {
            assert!(!token.is(wrong), "{wrong}");
        }
        assert!(Token::new("short").is_err());
        assert!(Token::new("0123456789 abcdef").is_err());
    }

    #[test]
    fn changes_are_told_by_name() {
        let old = parse(SO101).unwrap();
        let new = |from: &str, to: &str| {
            assert!(SO101.contains(from), "{from}");
            old.changes(&parse(&SO101.replacen(from, to, 1)).unwrap())
        };
        let none = Vec::<String>::new;
        assert_eq!(old.changes(&old.clone()), (none(), none()));
        for (from, to, name) in [
            (
                "max_velocity = 0.8",
                "max_velocity = 0.7",
                "safety.profiles.careful",
            ),
            (
                "profiles.unboxed]",
                "profiles.other]",
                "safety.profiles.other",
            ),
            (
                "idle_timeout_s = 30.0",
                "idle_timeout_s = 3.0",
                "server.idle_timeout_s",
            ),
            (
                "stale_hold_s = 0.1",
                "stale_hold_s = 0.2",
                "control.stale_hold_s",
            ),
        ] {
            let (changed, restart) = new(from, to);
            assert!(
                changed.contains(&name.into()) && restart.is_empty(),
                "{name}"
            );
        }
        for (from, to, name) in [
            ("p_gain = 16", "p_gain = 17", "arm"),
            ("fps    = 30.0", "fps    = 15.0", "cameras"),
            ("rate_hz = 50.0", "rate_hz = 40.0", "control.rate_hz"),
        ] {
            assert_eq!(new(from, to), (none(), vec![name.into()]));
        }
    }

    #[test]
    fn lerobots_calibration_file_is_read_by_joint() {
        let arm = parse(SO101).unwrap().arm;
        let servo = |i: usize| {
            format!(
                r#""{}": {{"id": {}, "drive_mode": 0, "homing_offset": {},
                    "range_min": 1000, "range_max": 3000}}"#,
                JOINTS[i],
                i + 1,
                i * 10
            )
        };
        // In any order.
        let servos: Vec<_> = (0..N_SERVOS).rev().map(servo).collect();
        let text = format!("{{{}}}", servos.join(", "));
        let (calibration, homing) = parse_calibration(&text, &arm).unwrap();
        assert_eq!(homing, [0, 10, 20, 30, 40, 50]);
        let q = calibration.to_radians(&[2000, 2000, 2000, 2000, 2000, 3000]);
        assert_eq!((q[0], q[5]), (0.0, arm.upper[5]));

        let missing = text.replace("elbow_flex", "elbow");
        let e = parse_calibration(&missing, &arm).unwrap_err().to_string();
        assert!(e.contains("elbow_flex"), "{e}");
    }
}
