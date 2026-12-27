//! What crosses the socket.
//!
//! A frame is a little-endian `u32` length and that many bytes of MessagePack,
//! which are one map. A request has an `id` and an `op`; its reply has the same
//! `id` and either the fields of the result or an `error`. Replies come in the
//! order of the requests, and a client need not wait for one before it sends
//! the next.
//!
//! Requests are read strictly: a field the daemon does not know is an error
//! rather than ignored, since it may be a misspelt limit. Clients must ignore
//! reply fields they do not know.

use std::collections::BTreeMap;
use std::io::{ErrorKind, Read, Write};
use std::sync::Arc;

use rmpv::Value;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const VERSION: u32 = 1;

/// Longest request the daemon reads.
pub const MAX_REQUEST: u32 = 16 << 20;

#[derive(Debug, Clone, PartialEq)]
pub enum Request {
    Hello(Hello),
    SessionStart(SessionStart),
    Observe(Observe),
    Act(Act),
    Log(Log),
    SessionEnd(SessionEnd),
    Pause,
    Resume,
    Estop(Estop),
    Release(Release),
    Limp(Limp),
    Return(Return),
    Hold,
    /// Read the config file again.
    Reload,
    Status,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hello {
    pub protocol: u32,
    /// Needed over the network.
    #[serde(default)]
    pub token: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionStart {
    /// Who this is, for operators.
    pub client: String,
    /// `None`: the daemon's default.
    #[serde(default)]
    pub profile: Option<String>,
    pub action_space: ActionSpace,
    pub policy_rate_hz: f64,
    /// What `observe` returns.
    pub modalities: Vec<String>,
    #[serde(default)]
    pub recording: Recording,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActionSpace {
    #[serde(rename = "joints")]
    Joints,
    #[serde(rename = "cartesian/arm")]
    CartesianArm,
    #[serde(rename = "cartesian/table")]
    CartesianTable,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recording {
    pub enabled: bool,
    #[serde(default)]
    pub prefix: Option<String>,
    /// Kept with the recording, not interpreted.
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observe {
    /// `None`: those of the session, or all of them for an onlooker.
    #[serde(default)]
    pub modalities: Option<Vec<String>>,
    /// How to send images.
    #[serde(default)]
    pub images: Images,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Images {
    #[default]
    Raw,
    /// Smaller by a factor of ten or more, and not quite the same. What the
    /// camera has compressed already is passed on as it is.
    Jpeg,
}

/// A target: `q`, or `pos` with `jaw` and maybe `quat`, by action space.
/// Metres and radians.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Act {
    /// The observation it was computed from.
    pub obs: u64,
    #[serde(default)]
    pub q: Option<Vec<f64>>,
    #[serde(default)]
    pub pos: Option<[f64; 3]>,
    /// `[w, x, y, z]`
    #[serde(default)]
    pub quat: Option<[f64; 4]>,
    #[serde(default)]
    pub jaw: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Log {
    pub obs: u64,
    #[serde(default)]
    pub scalars: BTreeMap<String, f64>,
    #[serde(default)]
    pub arrays: BTreeMap<String, Array>,
    #[serde(default)]
    pub text: BTreeMap<String, String>,
    /// What the policy said, not only about this observation.
    #[serde(default)]
    pub lines: Vec<Line>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Line {
    pub level: Level,
    pub text: String,
    /// How long ago, since the clocks may be those of two computers.
    #[serde(default)]
    pub age_s: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    Info,
    Warn,
    Error,
}

impl Level {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Info => "INFO",
            Self::Warn => "WARN",
            Self::Error => "ERROR",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionEnd {
    /// End it even if another connection holds it.
    #[serde(default)]
    pub force: bool,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Estop {
    #[serde(default)]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Release {
    /// The e-stop this clears, from `status`.
    pub estop: u64,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Limp {
    /// The e-stop this clears, from `status`, if the arm is stopped.
    #[serde(default)]
    pub estop: Option<u64>,
}

/// Have the arm go to one of its own poses: slowly, from whatever it is doing,
/// and whether or not its tip is inside the box. Ends the session.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Return {
    pub to: Pose,
    /// The e-stop this clears, from `status`, if the arm is stopped.
    #[serde(default)]
    pub estop: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pose {
    Home,
    Rest,
}

impl Pose {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Home => "home",
            Self::Rest => "rest",
        }
    }
}

/// Elements in C order, little-endian.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Array {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    #[serde(with = "serde_bytes")]
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dtype {
    Bool,
    U8,
    I64,
    F32,
    F64,
}

impl Dtype {
    pub fn size(self) -> usize {
        match self {
            Self::Bool | Self::U8 => 1,
            Self::F32 => 4,
            Self::I64 | Self::F64 => 8,
        }
    }
}

impl Array {
    pub fn vector(v: &[f64]) -> Self {
        Self {
            dtype: Dtype::F64,
            shape: vec![v.len()],
            data: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }

    /// The elements, in order.
    pub fn to_f64(&self) -> Vec<f64> {
        let d = &self.data;
        match self.dtype {
            Dtype::Bool | Dtype::U8 => d.iter().map(|&x| x.into()).collect(),
            Dtype::F32 => (d
                .as_chunks()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b).into()))
            .collect(),
            Dtype::I64 => (d.as_chunks().0.iter())
                .map(|&b| i64::from_le_bytes(b) as f64)
                .collect(),
            Dtype::F64 => (d.as_chunks().0.iter().map(|&b| f64::from_le_bytes(b))).collect(),
        }
    }

    /// Whether `data` is as long as `shape` says.
    pub fn is_consistent(&self) -> bool {
        self.shape
            .iter()
            .try_fold(self.dtype.size(), |n, &d| n.checked_mul(d))
            == Some(self.data.len())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Reply {
    Hello(Box<Discovery>),
    SessionStart(SessionStarted),
    Observe(Observation),
    Act(ActResult),
    Status(Box<Status>),
    Reloaded { changed: Vec<String> },
    Done {},
}

/// What this daemon offers.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Discovery {
    pub protocol: u32,
    pub version: &'static str,
    pub arm: ArmInfo,
    pub action_spaces: Vec<ActionSpace>,
    pub default_profile: String,
    pub safety_profiles: BTreeMap<String, ProfileInfo>,
    pub modalities: BTreeMap<String, Modality>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ArmInfo {
    pub driver: &'static str,
    pub joints: Vec<&'static str>,
    /// Joint bounds, the pose experiments start from and the rest pose, rad.
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub home: Vec<f64>,
    pub rest: Vec<f64>,
    pub control_rate_hz: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ProfileInfo {
    /// What it is for.
    pub description: Option<String>,
    pub max_velocity: Vec<f64>,
    pub max_acceleration: Vec<f64>,
    pub policy_timeout_s: f64,
    pub max_observation_age_s: f64,
    /// `None`: the tip may go anywhere.
    pub workspace: Option<BoxInfo>,
}

/// Arm frame, metres.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BoxInfo {
    pub lower: [f64; 3],
    pub upper: [f64; 3],
    /// Half-width at its far end of the corridor to the rest pose, if that lies
    /// outside the box.
    pub funnel_m: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Modality {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub unit: &'static str,
    /// `None` for what is not a place.
    pub frame: Option<&'static str>,
    pub rate_hz: f64,
    pub description: String,
    /// Why there is none at the moment.
    pub trouble: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SessionStarted {
    pub session: u64,
    pub profile: String,
    /// Where the arm is, and where experiments start, rad.
    pub q: Vec<f64>,
    pub home: Vec<f64>,
    /// Its name; `None` when nothing is recorded.
    pub recording: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Observation {
    /// To name in `act` and `log`. Only for the session's holder.
    pub obs: Option<u64>,
    /// Session time, which stands still while paused.
    pub t: Option<f64>,
    /// The running session, whoever asks.
    pub session: Option<u64>,
    pub paused: bool,
    pub mode: &'static str,
    pub faults: Vec<&'static str>,
    pub data: BTreeMap<String, Sample>,
    /// Modalities asked for that have no sample at present, such as those of a
    /// camera that has been lost.
    pub missing: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Sample {
    pub age_s: f64,
    pub value: Sent,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Sent {
    Array(Arc<Array>),
    Jpeg(Arc<Jpeg>),
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Jpeg {
    #[serde(with = "serde_bytes")]
    pub jpeg: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ActResult {
    pub accepted: bool,
    /// Why not. The policy may go on with a new observation.
    pub reason: Option<Refusal>,
    /// How far the nearest reachable point is from a Cartesian target, and how
    /// far the tip is turned from the orientation asked for.
    pub ik_error_m: Option<f64>,
    pub ik_error_rad: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Refusal {
    Paused,
    /// Too old, from before a pause, or not newer than the last one acted on.
    StaleObservation,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Status {
    pub mode: &'static str,
    pub paused: bool,
    pub faults: Vec<&'static str>,
    /// Where the arm is going by itself.
    pub returning: Option<Pose>,
    pub ticks: i64,
    /// The one in force, which outlasts its session.
    pub profile: String,
    pub session: Option<SessionInfo>,
    pub last_session: Option<EndedSession>,
    pub estop: Option<EstopInfo>,
    /// By modality.
    pub cameras: BTreeMap<String, SourceStatus>,
    pub leader: Option<SourceStatus>,
    /// Why the control loop has ended. Only a restart helps.
    pub failure: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SourceStatus {
    /// Of the last frame or pose, however old.
    pub age_s: Option<f64>,
    /// What has gone wrong since.
    pub trouble: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SessionInfo {
    pub id: u64,
    pub client: String,
    /// Since it started, pauses included.
    pub held_s: f64,
    /// The name of its recording, if it has one.
    pub recording: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EndedSession {
    pub id: u64,
    pub client: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EstopInfo {
    pub id: u64,
    pub reason: String,
    pub breach: Option<BreachInfo>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BreachInfo {
    /// Latest measured tip, arm frame, metres.
    pub ee_pos: [f64; 3],
    pub outside_by_m: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Code {
    BadRequest,
    UnknownOp,
    ProtocolMismatch,
    /// Over the network the first request is a `hello` with the token.
    Unauthorized,
    /// Another connection holds the session.
    Busy,
    Estopped,
    OutsideWorkspace,
    UnknownProfile,
    ModalityUnavailable,
    ActionSpaceUnavailable,
    RecordingUnavailable,
    NoSession,
    /// This connection's session is over; the message says why.
    SessionEnded,
    NotHolder,
    InvalidAction,
    NotPaused,
    /// The arm has no torque; `hold` it first.
    Limp,
    /// Letting go of the arm, or holding it again, did not work.
    TorqueFailed,
    NotEstopped,
    WrongEstop,
    ControlFailed,
    InvalidConfig,
    /// The new config has changes that a running daemon cannot take over.
    RestartNeeded,
    ShuttingDown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Error)]
#[error("{message}")]
pub struct Fault {
    pub code: Code,
    pub message: String,
}

impl Fault {
    pub fn new(code: Code, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

/// One request as it came, understood or not.
#[derive(Debug, PartialEq)]
pub struct Incoming {
    /// `None` if there was none to read.
    pub id: Option<u64>,
    pub request: Result<Request, Fault>,
}

impl Incoming {
    pub fn decode(frame: &[u8]) -> Self {
        let bad = |message: String| Fault::new(Code::BadRequest, message);
        let mut rest = frame;
        let fields = match rmpv::decode::read_value(&mut rest) {
            Ok(Value::Map(fields)) if rest.is_empty() => fields,
            Ok(_) => return Self::unreadable(bad("a request is one map".into())),
            Err(e) => return Self::unreadable(bad(format!("not MessagePack: {e}"))),
        };
        let (mut id, mut op, mut args) = (None, None, Vec::new());
        for (key, value) in fields {
            match key.as_str() {
                Some("id") => id = value.as_u64(),
                Some("op") => op = value.as_str().map(str::to_owned),
                _ => args.push((key, value)),
            }
        }
        let request = match (id, op) {
            (None, _) => Err(bad("a request needs an integer id".into())),
            (_, None) => Err(bad("a request needs an op".into())),
            (_, Some(op)) => parse(&op, &Value::Map(args)),
        };
        Self { id, request }
    }

    fn unreadable(fault: Fault) -> Self {
        Self {
            id: None,
            request: Err(fault),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoArgs {}

fn parse(op: &str, args: &Value) -> Result<Request, Fault> {
    fn read<T: DeserializeOwned>(op: &str, args: &[u8]) -> Result<T, Fault> {
        rmp_serde::from_slice(args).map_err(|e| Fault::new(Code::BadRequest, format!("{op}: {e}")))
    }
    // By way of bytes: rmpv's own deserializer does not know enums as strings.
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, args)
        .map_err(|e| Fault::new(Code::BadRequest, e.to_string()))?;
    let args = &bytes[..];
    Ok(match op {
        "hello" => Request::Hello(read(op, args)?),
        "session.start" => Request::SessionStart(read(op, args)?),
        "observe" => Request::Observe(read(op, args)?),
        "act" => Request::Act(read(op, args)?),
        "log" => Request::Log(read(op, args)?),
        "session.end" => Request::SessionEnd(read(op, args)?),
        "pause" => read::<NoArgs>(op, args).map(|_| Request::Pause)?,
        "resume" => read::<NoArgs>(op, args).map(|_| Request::Resume)?,
        "estop" => Request::Estop(read(op, args)?),
        "release" => Request::Release(read(op, args)?),
        "limp" => Request::Limp(read(op, args)?),
        "return" => Request::Return(read(op, args)?),
        "hold" => read::<NoArgs>(op, args).map(|_| Request::Hold)?,
        "reload" => read::<NoArgs>(op, args).map(|_| Request::Reload)?,
        "status" => read::<NoArgs>(op, args).map(|_| Request::Status)?,
        _ => return Err(Fault::new(Code::UnknownOp, format!("unknown op {op:?}"))),
    })
}

#[derive(Serialize)]
struct Outgoing<'a> {
    id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<&'a Fault>,
    #[serde(flatten)]
    reply: Option<&'a Reply>,
}

pub fn encode_reply(
    id: Option<u64>,
    result: &Result<Reply, Fault>,
) -> Result<Vec<u8>, rmp_serde::encode::Error> {
    rmp_serde::to_vec_named(&Outgoing {
        id,
        error: result.as_ref().err(),
        reply: result.as_ref().ok(),
    })
}

/// The next frame; `None` if the peer closed the connection between frames.
pub fn read_frame(input: &mut impl Read, max: u32) -> std::io::Result<Option<Vec<u8>>> {
    let mut len = [0; 4];
    loop {
        match input.read(&mut len[..1]) {
            Ok(0) => return Ok(None),
            Ok(_) => break,
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    input.read_exact(&mut len[1..])?;
    let len = u32::from_le_bytes(len);
    if len > max {
        let message = format!("a frame of {len} bytes; the limit is {max}");
        return Err(std::io::Error::new(ErrorKind::InvalidData, message));
    }
    // Grows with what arrives, not with what the peer claims.
    let mut frame = Vec::new();
    input.take(len.into()).read_to_end(&mut frame)?;
    if frame.len() < len as usize {
        return Err(ErrorKind::UnexpectedEof.into());
    }
    Ok(Some(frame))
}

pub fn write_frame(output: &mut impl Write, frame: &[u8]) -> std::io::Result<()> {
    let len = u32::try_from(frame.len()).map_err(|_| ErrorKind::InvalidData)?;
    let mut whole = Vec::with_capacity(4 + frame.len());
    whole.extend(len.to_le_bytes());
    whole.extend(frame);
    output.write_all(&whole)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(fields: &[(&str, Value)]) -> Vec<u8> {
        let fields = fields.iter().map(|(k, v)| ((*k).into(), v.clone()));
        let mut out = Vec::new();
        rmpv::encode::write_value(&mut out, &Value::Map(fields.collect())).unwrap();
        out
    }

    fn fault(frame: &[u8]) -> (Option<u64>, Fault) {
        let i = Incoming::decode(frame);
        (i.id, i.request.unwrap_err())
    }

    #[test]
    fn an_action_may_use_integers_and_nil() {
        let q = Value::Array(vec![0.into(), 1.5.into()]);
        let frame = map(&[
            ("id", 4.into()),
            ("op", "act".into()),
            ("obs", 841.into()),
            ("q", q),
            ("pos", Value::Nil),
        ]);
        let Incoming {
            id: Some(4),
            request: Ok(Request::Act(act)),
        } = Incoming::decode(&frame)
        else {
            panic!("not an act")
        };
        assert_eq!((act.obs, act.q, act.pos), (841, Some(vec![0.0, 1.5]), None));
    }

    #[test]
    fn a_misspelt_field_is_an_error_with_the_requests_id() {
        let start = |key| {
            map(&[
                ("id", 7.into()),
                ("op", "session.start".into()),
                ("client", "t".into()),
                ("action_space", "joints".into()),
                ("policy_rate_hz", 10.into()),
                ("modalities", Value::Array(vec![])),
                (key, "careful".into()),
            ])
        };
        assert_eq!(Incoming::decode(&start("profile")).request.err(), None);
        let (id, f) = fault(&start("profle"));
        assert_eq!((id, f.code), (Some(7), Code::BadRequest));
        assert!(f.message.contains("profle"), "{f}");
        let (_, f) = fault(&map(&[
            ("id", 1.into()),
            ("op", "pause".into()),
            ("x", 1.into()),
        ]));
        assert_eq!(f.code, Code::BadRequest);
    }

    #[test]
    fn nonsense_is_answered_too() {
        assert_eq!(fault(b"\xc1").0, None);
        assert_eq!(fault(b"\x01").1.code, Code::BadRequest);
        assert_eq!(fault(&map(&[("op", "status".into())])).0, None);
        let (id, f) = fault(&map(&[("id", 2.into()), ("op", "dance".into())]));
        assert_eq!((id, f.code), (Some(2), Code::UnknownOp));
    }

    #[test]
    fn a_reply_is_one_flat_map() {
        let reply = Reply::Observe(Observation {
            obs: Some(1),
            t: Some(0.5),
            session: Some(2),
            paused: false,
            mode: "normal",
            faults: vec![],
            data: BTreeMap::from([(
                "joints".into(),
                Sample {
                    age_s: 0.0,
                    value: Sent::Array(Array::vector(&[1.0]).into()),
                },
            )]),
            missing: vec![],
        });
        let bytes = encode_reply(Some(9), &Ok(reply)).unwrap();
        let v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
        assert_eq!((v["id"].as_u64(), v["obs"].as_u64()), (Some(9), Some(1)));
        let value = &v["data"]["joints"]["value"];
        assert_eq!(value["dtype"].as_str(), Some("f64"));
        assert_eq!(value["data"], Value::Binary(1f64.to_le_bytes().into()));
        assert!(
            !v.as_map()
                .unwrap()
                .iter()
                .any(|(k, _)| *k == "error".into())
        );

        let failed = Err(Fault::new(Code::NoSession, "none"));
        let bytes = encode_reply(None, &failed).unwrap();
        let v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
        assert_eq!(v["error"]["code"].as_str(), Some("no_session"));
        assert!(v["id"].is_nil());
    }

    #[test]
    fn frames_survive_the_trip_and_bad_ones_are_refused() {
        let mut wire = Vec::new();
        write_frame(&mut wire, b"abc").unwrap();
        write_frame(&mut wire, b"").unwrap();
        let mut input = &wire[..];
        assert_eq!(read_frame(&mut input, 3).unwrap().unwrap(), b"abc");
        assert_eq!(read_frame(&mut input, 3).unwrap().unwrap(), b"");
        assert_eq!(read_frame(&mut input, 3).unwrap(), None);
        assert!(read_frame(&mut &wire[..], 2).is_err(), "too long");
        for cut in [2, 5] {
            assert!(read_frame(&mut &wire[..cut], 3).is_err(), "cut at {cut}");
        }
    }

    #[test]
    fn an_arrays_elements_are_little_endian() {
        let array = |dtype, data: &[u8]| Array {
            dtype,
            shape: vec![data.len() / Dtype::size(dtype)],
            data: data.to_vec(),
        };
        assert_eq!(array(Dtype::Bool, &[1, 0]).to_f64(), [1.0, 0.0]);
        assert_eq!(array(Dtype::F32, &1.5f32.to_le_bytes()).to_f64(), [1.5]);
        assert_eq!(array(Dtype::I64, &(-2i64).to_le_bytes()).to_f64(), [-2.0]);
        assert_eq!(Array::vector(&[0.1, 7.0]).to_f64(), [0.1, 7.0]);
    }

    #[test]
    fn an_array_must_fill_its_shape() {
        let mut a = Array::vector(&[1.0, 2.0]);
        assert!(a.is_consistent());
        a.shape = vec![2, 2];
        assert!(!a.is_consistent());
        a.shape = vec![usize::MAX, 8];
        assert!(!a.is_consistent());
    }
}
