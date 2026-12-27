//! Who may move the arm, and what every request does.
//!
//! At most one client holds a session, and only a session has the arm in
//! `normal` mode: between sessions it is braked, and holds, unless somebody sends
//! it home or to its ready pose, which it goes to by itself. Every look at the
//! state goes through [`Daemon::state`], which first ends a session that an
//! e-stop, from wherever, or a silent client has made void. So nobody acts on
//! one that should be over.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, Weak};
use std::thread;
use std::time::{Duration, Instant};

use chuck_rt_core::channel::{Channel, Setpoint};
use chuck_rt_core::clock;
use chuck_rt_core::control::{Backend, ControlLoop, MotionLimits, Return};
use chuck_rt_core::fk::{ArmFk, TipModel as _, positioning};
use chuck_rt_core::ik::{Ik, Solution, TipTarget};
use chuck_rt_core::mode::{ClearError, ControlMode, LimpError, ReturnError};
use chuck_rt_core::state::{ControlState, faults};
use chuck_rt_core::telemetry::{Event, Sink as _};

use nalgebra::{Isometry3, Quaternion, UnitQuaternion};
use serde::Serialize;

use crate::camera::Cameras;
use crate::config::{Config, Error, JOINTS, Joints, Profile};
use crate::leader::{self, Leader};
use crate::protocol::{
    self, Act, ActResult, ActionSpace, ArmInfo, Array, BoxInfo, BreachInfo, Code, Discovery, Dtype,
    EndedSession, Estop, EstopInfo, Fault, Jpeg, Limp, Log, Modality, Observation, Observe, Pose,
    Refusal, Reply, Request, Sample, Sent, SessionInfo, SessionStart, SessionStarted, Status,
    VERSION,
};
use crate::recording::{Acted, Observed as Seen, Recorder};

/// Longest wait for the control loop to follow a request.
const SETTLE: Duration = Duration::from_secs(2);
const POLL: Duration = Duration::from_millis(2);
/// How often to look for a session that is void.
const WATCH: Duration = Duration::from_millis(50);
/// Observations an action may still name: over a second at any policy rate.
const OBSERVATIONS: usize = 256;

/// Where the tip is, and how it is turned, by frame.
const TIP_ARM: [&str; 2] = ["tip/arm", "tip_quat/arm"];
const TIP_TABLE: [&str; 2] = ["tip/table", "tip_quat/table"];
const JOINT_POSITIONS: &str = "joints";

/// What the operator's page shows. Radians, metres.
#[derive(Serialize)]
pub struct View {
    t: f64,
    rate_hz: f64,
    joints: [&'static str; JOINTS.len()],
    lower: Joints,
    upper: Joints,
    home: Joints,
    ready: Joints,
    q: Vec<f64>,
    load: Option<Vec<f64>>,
    temp: Option<Vec<f64>>,
    volt: Option<Vec<f64>>,
    tip: [f64; 3],
    r#box: Option<BoxInfo>,
    outside_m: f64,
    /// Whether that is enough for an e-stop.
    breached: bool,
    status: Status,
    events: Vec<Happened>,
}

#[derive(Serialize)]
struct Happened {
    /// Seconds since 1970.
    t: f64,
    name: &'static str,
    detail: String,
}

pub struct Daemon {
    /// Replaced as a whole by `reload`, while `state` is locked.
    cfg: RwLock<Arc<Config>>,
    fk: ArmFk,
    ik: Ik,
    /// From arm to table coordinates.
    table: Option<Isometry3<f64>>,
    control: ControlLoop,
    channel: Arc<Channel>,
    cameras: Cameras,
    leader: Option<Arc<Leader>>,
    recorder: Arc<Recorder>,
    state: Mutex<State>,
}

struct State {
    session: Option<Session>,
    last: Option<EndedSession>,
    /// Ids and counts never repeat over the daemon's life.
    sessions: u64,
    observations: u64,
    setpoints: i64,
    /// The one in force.
    profile: String,
    /// Where the arm last went by itself.
    returned_to: Pose,
    closing: bool,
}

struct Session {
    id: u64,
    client: String,
    rate_hz: f64,
    since: f64,
    /// When its client last sent anything.
    heard: f64,
    recording: Option<String>,
    modalities: Vec<String>,
    max_observation_age_s: f64,
    action_space: ActionSpace,
    /// The joints the last Cartesian action came to, where the next search
    /// starts; `None` to start from where the arm is.
    solved: Option<Vec<f64>>,
    paused_at: Option<f64>,
    /// Length of the pauses that are over.
    paused_s: f64,
    /// Those an action may answer, oldest first.
    observed: VecDeque<Observed>,
    /// The last observation acted on.
    acted_on: u64,
}

struct Observed {
    id: u64,
    at: f64,
    /// Session time.
    t: f64,
}

impl Session {
    fn time(&self, now: f64) -> f64 {
        self.paused_at.unwrap_or(now) - self.since - self.paused_s
    }
}

impl Daemon {
    /// Take over the arm and hold it. `table`: from arm to table coordinates.
    pub fn start(
        cfg: Config,
        backend: Box<dyn Backend>,
        table: Option<Isometry3<f64>>,
        cameras: Cameras,
        leader: Option<Arc<Leader>>,
        recorder: Recorder,
    ) -> Result<Arc<Self>, Error> {
        let recorder = Arc::new(recorder);
        let fk = cfg.fk()?;
        let [lower, upper, home] =
            [&cfg.arm.lower, &cfg.arm.upper, &cfg.arm.home].map(|q| positioning(q));
        let ik = Ik::new(fk.clone(), lower, upper, home);
        let profile = cfg.safety.default.clone();
        let limits = cfg.limits(&profile, 1.0 / cfg.control.rate_hz, &fk)?;
        let channel = Arc::new(Channel::default());
        let control = ControlLoop::new(
            cfg.control_loop(&fk),
            limits,
            Arc::clone(&channel),
            recorder.clone(),
        );
        control.modes().request_brake();
        control.start(backend)?;
        let daemon = Arc::new(Self {
            cfg: RwLock::new(Arc::new(cfg)),
            fk,
            ik,
            table,
            control,
            channel,
            cameras,
            leader,
            recorder,
            state: Mutex::new(State {
                session: None,
                last: None,
                sessions: 0,
                observations: 0,
                setpoints: 0,
                profile,
                returned_to: Pose::Home,
                closing: false,
            }),
        });
        // Braked only after the first measurement, so there is one by then.
        if !daemon.wait(|| daemon.control.modes().mode() != ControlMode::Braking) {
            let why = daemon.control.failure();
            return Err(why.unwrap_or("the arm does not answer".into()).into());
        }
        let watched = Arc::downgrade(&daemon);
        thread::Builder::new()
            .name("watch".into())
            .spawn(move || watch(&watched))?;
        Ok(daemon)
    }

    fn cfg(&self) -> Arc<Config> {
        Arc::clone(&self.cfg.read().unwrap_or_else(PoisonError::into_inner))
    }

    /// Bring the arm to rest and end the control loop; `false` if it is stuck.
    pub fn shutdown(&self) -> bool {
        {
            let mut st = self.state();
            st.closing = true;
            self.end(&mut st, "the daemon is shutting down");
        }
        self.settle();
        let stopped = self.control.stop(Duration::from_secs(5));
        self.recorder.close();
        stopped
    }

    /// The state, with a session that has become void already ended.
    fn state(&self) -> MutexGuard<'_, State> {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(session) = &st.session {
            let silent = clock::monotonic() - session.heard;
            if let (ControlMode::Estop, Some(latch)) = self.control.modes().snapshot() {
                self.end(&mut st, &format!("e-stop: {}", latch.reason));
            } else if silent > self.cfg().server.idle_timeout_s {
                self.end(&mut st, &format!("the client was silent for {silent:.1}s"));
            }
        }
        st
    }

    /// Brake, and end the session if there is one. An e-stop stays one.
    fn end(&self, st: &mut State, reason: &str) {
        self.channel.clear_setpoint();
        self.control.modes().request_brake();
        if let Some(s) = st.session.take() {
            self.event("session_end", format!("{} ({}): {reason}", s.id, s.client));
            self.recorder.end();
            st.last = Some(EndedSession {
                id: s.id,
                client: s.client,
                reason: reason.into(),
            });
        }
    }

    fn event(&self, name: &'static str, detail: String) {
        self.recorder
            .event(Event::now(name, self.control.ticks(), detail));
    }

    /// Wait until `done`, but not on a loop that has ended, nor for ever.
    fn wait(&self, done: impl Fn() -> bool) -> bool {
        let deadline = Instant::now() + SETTLE;
        while !done() {
            if !self.control.running() || Instant::now() > deadline {
                return false;
            }
            thread::sleep(POLL);
        }
        true
    }

    /// Wait for a coast-down to end and for the loop to have seen the mode.
    fn settle(&self) {
        self.wait(|| self.control.modes().mode() != ControlMode::Braking);
        let ticks = self.control.ticks();
        self.wait(|| self.control.ticks() >= ticks + 2);
    }

    fn discovery(&self) -> Discovery {
        let cfg = self.cfg();
        let (arm, safety) = (&cfg.arm, &cfg.safety);
        let rate_hz = cfg.control.rate_hz;
        let modality = |n, unit, frame, description: &str| Modality {
            dtype: Dtype::F64,
            shape: vec![n],
            unit,
            frame,
            rate_hz,
            description: description.into(),
            trouble: None,
        };
        let joints = modality(
            JOINTS.len(),
            "rad",
            None,
            "measured joint positions, in the order of arm.joints",
        );
        let mut modalities = BTreeMap::from([(JOINT_POSITIONS.into(), joints)]);
        let mut frames = vec![(TIP_ARM, "arm")];
        frames.extend(self.table.map(|_| (TIP_TABLE, "table")));
        for ([position, orientation], frame) in frames {
            let tip = modality(3, "m", Some(frame), "gripper tip, from the joints");
            let turn = "how the gripper is turned, a unit quaternion [w, x, y, z]";
            modalities.insert(position.into(), tip);
            modalities.insert(orientation.into(), modality(4, "1", Some(frame), turn));
        }
        modalities.extend((self.cameras.iter()).map(|(name, c)| (name.clone(), c.modality())));
        modalities.extend((self.leader.iter()).map(|l| (leader::MODALITY.into(), l.modality())));
        Discovery {
            protocol: VERSION,
            version: crate::VERSION,
            arm: ArmInfo {
                driver: arm.driver.as_str(),
                joints: JOINTS.to_vec(),
                lower: arm.lower.to_vec(),
                upper: arm.upper.to_vec(),
                home: arm.home.to_vec(),
                ready: arm.ready.to_vec(),
                control_rate_hz: rate_hz,
            },
            action_spaces: self.action_spaces(),
            default_profile: safety.default.clone(),
            safety_profiles: (safety.profiles.iter())
                .map(|(name, p)| (name.clone(), p.info()))
                .collect(),
            modalities,
        }
    }

    fn action_spaces(&self) -> Vec<ActionSpace> {
        let mut spaces = vec![ActionSpace::Joints, ActionSpace::CartesianArm];
        spaces.extend(self.table.map(|_| ActionSpace::CartesianTable));
        spaces
    }

    fn check_modalities(&self, wanted: &[String]) -> Result<(), Fault> {
        let known = self.discovery().modalities;
        match wanted.iter().find(|m| !known.contains_key(*m)) {
            None => Ok(()),
            Some(m) => {
                let known: Vec<_> = known.into_keys().collect();
                let message = format!("no modality {m:?}; there are {}", known.join(", "));
                Err(Fault::new(Code::ModalityUnavailable, message))
            }
        }
    }

    /// Refuse a session that could not see what it needs from the start.
    fn check_sources(&self, wanted: &[String]) -> Result<(), Fault> {
        let now = clock::monotonic();
        for (name, camera) in &self.cameras {
            if wanted.contains(name)
                && let Some(why) = camera.trouble(now)
            {
                let message = format!("{name} has no image: {why}");
                return Err(Fault::new(Code::ModalityUnavailable, message));
            }
        }
        if let Some(leader) = &self.leader
            && wanted.iter().any(|m| m == leader::MODALITY)
            && let Some(why) = leader.trouble(now)
        {
            let message = format!("the leader does not answer: {why}");
            return Err(Fault::new(Code::ModalityUnavailable, message));
        }
        Ok(())
    }

    /// A profile and its limits, for a policy with the given rate.
    fn limits<'a>(
        &self,
        cfg: &'a Config,
        name: &str,
        rate: f64,
    ) -> Result<(&'a Profile, MotionLimits), Fault> {
        let profiles = &cfg.safety.profiles;
        let profile = profiles.get(name).ok_or_else(|| {
            let known: Vec<_> = profiles.keys().cloned().collect();
            let message = format!("no safety profile {name:?}; there are {}", known.join(", "));
            Fault::new(Code::UnknownProfile, message)
        })?;
        if 1.0 / rate >= profile.policy_timeout_s {
            let timeout = profile.policy_timeout_s;
            let message = format!("at {rate} Hz every action would miss the {timeout}s timeout");
            return Err(Fault::new(Code::BadRequest, message));
        }
        let limits = (cfg.limits(name, 1.0 / rate, &self.fk))
            .map_err(|e| Fault::new(Code::BadRequest, e.to_string()))?;
        Ok((profile, limits))
    }

    fn check_inside(&self, name: &str, limits: &MotionLimits) -> Result<Vec<f64>, Fault> {
        let q = self.measured()?.q.clone();
        if limits.safety().breached_at(&q) {
            let by = limits.safety().outside_by(&q);
            let message = format!("the tip is {by:.3} m outside the box of profile {name:?}");
            return Err(Fault::new(Code::OutsideWorkspace, message));
        }
        Ok(q)
    }

    fn start_session(&self, r: SessionStart) -> Result<SessionStarted, Fault> {
        let cfg = self.cfg();
        let name = r.profile.as_ref().unwrap_or(&cfg.safety.default);
        self.check_modalities(&r.modalities)?;
        self.check_sources(&r.modalities)?;
        if !self.action_spaces().contains(&r.action_space) {
            let message = "the daemon does not know where the table is: arm.table is not set";
            return Err(Fault::new(Code::ActionSpaceUnavailable, message));
        }
        let (rate, fastest) = (r.policy_rate_hz, cfg.control.rate_hz);
        // Written so that NaN fails it.
        if !(rate > 0.0 && rate <= fastest) {
            let message = format!("policy_rate_hz must be in (0, {fastest}], not {rate}");
            return Err(Fault::new(Code::BadRequest, message));
        }
        let (profile, limits) = self.limits(&cfg, name, rate)?;

        let mut st = self.state_at_rest()?;
        if !Arc::ptr_eq(&cfg, &self.cfg()) {
            // Reloaded in the meantime.
            drop(st);
            return self.start_session(r);
        }
        if st.closing {
            let message = "the daemon is shutting down";
            return Err(Fault::new(Code::ShuttingDown, message));
        }
        if let Some(s) = &st.session {
            let message = format!("{} holds session {}", s.client, s.id);
            return Err(Fault::new(Code::Busy, message));
        }
        if let (ControlMode::Estop, Some(latch)) = self.control.modes().snapshot() {
            let message = format!("e-stop {} is not released: {}", latch.id, latch.reason);
            return Err(Fault::new(Code::Estopped, message));
        }
        match self.control.modes().mode() {
            ControlMode::Limp => {
                let message = "the arm is limp; hold it first";
                return Err(Fault::new(Code::Limp, message));
            }
            ControlMode::Returning => return Err(returning(&st)),
            _ => {}
        }
        let q = self.check_inside(name, &limits)?;

        let recording = if r.recording.enabled {
            let about = [
                ("client", r.client.clone()),
                ("profile", name.clone()),
                ("policy_rate_hz", rate.to_string()),
                ("modalities", r.modalities.join(", ")),
            ];
            let about = about.map(|(k, v)| (format!("session_{k}"), v)).into();
            let started = self.recorder.start(&r.recording, about);
            Some(started.map_err(|e| Fault::new(Code::RecordingUnavailable, e.to_string()))?)
        } else {
            None
        };
        self.channel.clear_setpoint();
        (self.control.resume_with(limits))
            .inspect_err(|_| self.recorder.end())
            .map_err(|e| Fault::new(Code::Estopped, e.to_string()))?;
        let now = clock::monotonic();
        st.profile.clone_from(name);
        st.sessions += 1;
        let id = st.sessions;
        self.event("session_start", format!("{id} ({}): {name}", r.client));
        st.session = Some(Session {
            id,
            client: r.client,
            rate_hz: rate,
            since: now,
            heard: now,
            recording: recording.clone(),
            modalities: r.modalities,
            max_observation_age_s: profile.max_observation_age_s,
            action_space: r.action_space,
            solved: None,
            paused_at: None,
            paused_s: 0.0,
            observed: VecDeque::new(),
            acted_on: 0,
        });
        Ok(SessionStarted {
            session: id,
            profile: name.clone(),
            q,
            home: cfg.arm.home.to_vec(),
            recording,
        })
    }

    /// The state, once no coast-down is running.
    fn state_at_rest(&self) -> Result<MutexGuard<'_, State>, Fault> {
        let deadline = Instant::now() + SETTLE;
        loop {
            let st = self.state();
            if let Some(e) = self.control.failure() {
                return Err(control_failed(&e));
            }
            if self.control.modes().mode() != ControlMode::Braking {
                return Ok(st);
            }
            drop(st);
            if Instant::now() > deadline {
                return Err(control_failed("it does not finish braking"));
            }
            thread::sleep(POLL);
        }
    }

    fn measured(&self) -> Result<Arc<ControlState>, Fault> {
        (self.channel.state()).ok_or_else(|| control_failed("it has measured nothing"))
    }

    fn sample(&self, modality: &str, state: &ControlState, now: f64) -> Option<Sample> {
        let value = match modality {
            JOINT_POSITIONS => Array::vector(&state.q),
            leader::MODALITY => return self.leader.as_ref()?.sample(now),
            _ => {
                let of = |names: [&str; 2]| names.iter().position(|n| *n == modality);
                let tip = self.fk.pose(&positioning(&state.q));
                let (what, tip) = match (of(TIP_ARM), of(TIP_TABLE), &self.table) {
                    (Some(what), ..) => (what, tip),
                    (_, Some(what), Some(table)) => (what, table * tip),
                    _ => return None,
                };
                if what == 0 {
                    Array::vector(tip.translation.vector.as_slice())
                } else {
                    let q = tip.rotation;
                    Array::vector(&[q.w, q.i, q.j, q.k])
                }
            }
        };
        let value = Sent::Array(Arc::new(value));
        let age_s = (now - state.now).max(0.0) + state.q_age;
        Some(Sample { age_s, value })
    }

    fn fault_names(&self) -> Vec<&'static str> {
        let mut names = faults::names(self.channel.state().map_or(0, |s| s.faults));
        if self.control.timed_out() {
            names.push("POLICY_TIMEOUT");
        }
        names
    }

    pub fn status(&self) -> Status {
        let st = self.state();
        let (mode, latch) = self.control.modes().snapshot();
        let now = clock::monotonic();
        Status {
            mode: mode.as_str(),
            paused: st.session.as_ref().is_some_and(|s| s.paused_at.is_some()),
            faults: self.fault_names(),
            returning: (mode == ControlMode::Returning).then_some(st.returned_to),
            ticks: self.control.ticks(),
            profile: st.profile.clone(),
            session: st.session.as_ref().map(|s| SessionInfo {
                id: s.id,
                client: s.client.clone(),
                held_s: now - s.since,
                recording: s.recording.clone(),
            }),
            last_session: st.last.clone(),
            estop: latch.map(|l| EstopInfo {
                id: l.id,
                reason: l.reason,
                breach: l.payload.map(|b| BreachInfo {
                    ee_pos: b.ee_pos,
                    outside_by_m: b.outside_by_m,
                }),
            }),
            cameras: (self.cameras.iter())
                .map(|(name, c)| (name.clone(), c.status()))
                .collect(),
            leader: self.leader.as_ref().map(|l| l.status()),
            failure: self.control.failure(),
        }
    }

    /// All that the operator's page shows.
    pub fn view(&self) -> Result<View, Fault> {
        let status = self.status();
        let state = self.measured()?;
        let cfg = self.cfg();
        let limits = self.control.limits();
        let profile = cfg.safety.profiles.get(&status.profile);
        Ok(View {
            t: clock::monotonic(),
            rate_hz: cfg.control.rate_hz,
            joints: JOINTS,
            lower: cfg.arm.lower,
            upper: cfg.arm.upper,
            home: cfg.arm.home,
            ready: cfg.arm.ready,
            q: state.q.clone(),
            load: state.load.clone(),
            temp: state.temp.clone(),
            volt: state.volt.clone(),
            tip: self.fk.tip(&positioning(&state.q)).into(),
            r#box: profile.and_then(|p| p.info().workspace),
            outside_m: limits.safety().outside_by(&state.q),
            breached: limits.safety().breached_at(&state.q),
            events: (self.recorder.recent().into_iter())
                .map(|e| Happened {
                    t: e.t_wall,
                    name: e.name,
                    detail: e.detail,
                })
                .collect(),
            status,
        })
    }

    /// The modalities of the cameras.
    pub fn cameras(&self) -> impl Iterator<Item = &str> {
        self.cameras.keys().map(String::as_str)
    }

    /// The latest image of a camera, by its modality, and its age in seconds.
    pub fn picture(&self, camera: &str) -> Result<(Arc<Jpeg>, f64), String> {
        let camera = self.cameras.get(camera).ok_or("no such camera")?;
        let now = clock::monotonic();
        let frame = camera.frame(now).ok_or("no recent image")?;
        let jpeg = frame.compressed().ok_or("too large for a JPEG")?;
        Ok((jpeg, frame.age(now)))
    }

    pub fn pause(&self) -> Result<Status, Fault> {
        {
            let mut st = self.state();
            let Some(session) = &mut st.session else {
                if self.control.modes().mode() == ControlMode::Returning {
                    self.control.modes().request_brake();
                    drop(st);
                    return Ok(self.status());
                }
                return Err(no_session());
            };
            if session.paused_at.is_none() {
                session.paused_at = Some(clock::monotonic());
                self.channel.clear_setpoint();
                self.control.modes().request_brake();
            }
        }
        Ok(self.status())
    }

    pub fn resume(&self) -> Result<Status, Fault> {
        {
            let mut st = self.state_at_rest()?;
            let Some(session) = &mut st.session else {
                return Err(no_session());
            };
            let Some(at) = session.paused_at else {
                return Err(Fault::new(Code::NotPaused, "the session is not paused"));
            };
            (self.control.modes().release())
                .map_err(|e| Fault::new(Code::Estopped, e.to_string()))?;
            session.paused_s += clock::monotonic() - at;
            session.paused_at = None;
            // The scene may have changed: nothing seen before counts.
            session.observed.clear();
            session.solved = None;
        }
        Ok(self.status())
    }

    /// Take over what has changed in the config file, all of it or nothing.
    /// Returns the names of what has.
    ///
    /// The arm must not be moving. A paused session goes on with the new limits;
    /// an e-stopped arm has them too, so that a box it was wrongly found outside
    /// of can be put right.
    fn reload(&self) -> Result<Vec<String>, Fault> {
        let mut st = self.state_at_rest()?;
        let old = self.cfg();
        let invalid = |e: Error| Fault::new(Code::InvalidConfig, e.to_string());
        let new = Config::load(&old.file).map_err(invalid)?;
        let (changed, restart) = old.changes(&new);
        if !restart.is_empty() {
            let message = format!("nothing taken over: restart for {}", restart.join(", "));
            return Err(Fault::new(Code::RestartNeeded, message));
        }
        let (name, rate) = match &st.session {
            Some(s) if s.paused_at.is_none() => {
                let message = format!("{} holds session {}: pause it first", s.client, s.id);
                return Err(Fault::new(Code::Busy, message));
            }
            Some(s) => (st.profile.clone(), s.rate_hz),
            // The one that was in force may be gone.
            None => {
                let kept = new.safety.profiles.contains_key(&st.profile);
                let name = if kept {
                    &st.profile
                } else {
                    &new.safety.default
                };
                (name.clone(), new.control.rate_hz)
            }
        };
        let (profile, limits) = self.limits(&new, &name, rate)?;
        if self.control.modes().mode() == ControlMode::Braked {
            self.check_inside(&name, &limits)?;
        }
        (self.control.change_limits(limits)).map_err(|e| Fault::new(Code::Busy, e.to_string()))?;
        if let Some(session) = &mut st.session {
            session.max_observation_age_s = profile.max_observation_age_s;
        }
        st.profile = name;
        (self.recorder).reconfigure(new.recording.dir.clone(), &new.text);
        self.event("config_reloaded", changed.join(", "));
        *self.cfg.write().unwrap_or_else(PoisonError::into_inner) = Arc::new(new);
        Ok(changed)
    }

    pub fn estop(&self, r: Estop) -> Status {
        let reason = r.reason.unwrap_or_else(|| "requested".into());
        if self.control.modes().latch_estop(&reason, None) {
            self.event("estop", reason);
        }
        self.status()
    }

    pub fn release(&self, id: u64) -> Result<Status, Fault> {
        let deadline = Instant::now() + SETTLE;
        loop {
            // Ends the session first, which the e-stop has made void.
            let st = self.state();
            if let Some(e) = self.control.failure() {
                return Err(control_failed(&e));
            }
            let cleared = self.control.modes().clear_estop(id);
            drop(st);
            match cleared {
                Ok(()) => break,
                Err(ClearError::Pending) if Instant::now() < deadline => thread::sleep(POLL),
                Err(ClearError::Pending) => return Err(control_failed("it does not respond")),
                Err(e @ ClearError::NotLatched) => {
                    return Err(Fault::new(Code::NotEstopped, e.to_string()));
                }
                Err(e @ ClearError::WrongId(_)) => {
                    return Err(Fault::new(Code::WrongEstop, e.to_string()));
                }
            }
        }
        self.event("released", format!("e-stop {id}"));
        // An arm that is still outside its box stops again at once.
        self.settle();
        Ok(self.status())
    }
}

fn returning(st: &State) -> Fault {
    let to = st.returned_to.as_str();
    let message = format!("the arm is going to its {to} pose; hold it first");
    Fault::new(Code::Busy, message)
}

impl Daemon {
    /// Have the arm go to one of its own poses, whatever it is doing.
    pub fn return_to(&self, r: &protocol::Return) -> Result<Status, Fault> {
        let deadline = Instant::now() + SETTLE;
        loop {
            let mut st = self.state();
            if let Some(e) = self.control.failure() {
                return Err(control_failed(&e));
            }
            if st.closing {
                let message = "the daemon is shutting down";
                return Err(Fault::new(Code::ShuttingDown, message));
            }
            let cfg = self.cfg();
            let q = match r.to {
                Pose::Home => &cfg.arm.home,
                Pose::Ready => &cfg.arm.ready,
            };
            let invalid = |e: Error| Fault::new(Code::InvalidConfig, e.to_string());
            let limits = cfg.return_limits().map_err(invalid)?;
            let name = r.to.as_str();
            if st.session.is_some() {
                let reason = format!("somebody sent the arm to its {name} pose");
                self.end(&mut st, &reason);
            }
            let q = q.to_vec();
            match self.control.request_return(Return { q, limits }, r.estop) {
                Ok(()) => {
                    st.returned_to = r.to;
                    self.event("return", format!("to the {name} pose"));
                    break;
                }
                Err(ReturnError::Pending) if Instant::now() < deadline => {}
                Err(ReturnError::Pending) => return Err(control_failed("it does not respond")),
                Err(e @ ReturnError::Unnamed(_)) => {
                    let code = match r.estop {
                        None => Code::Estopped,
                        Some(_) => Code::WrongEstop,
                    };
                    return Err(Fault::new(code, e.to_string()));
                }
            }
            drop(st);
            thread::sleep(POLL);
        }
        Ok(self.status())
    }

    /// Take the torque off the arm, for somebody to move it.
    pub fn limp(&self, r: Limp) -> Result<Status, Fault> {
        {
            let st = self.state_at_rest()?;
            if let Some(s) = &st.session {
                let message = format!("{} holds session {}", s.client, s.id);
                return Err(Fault::new(Code::Busy, message));
            }
            match self.control.modes().mode() {
                ControlMode::Limp => {
                    drop(st);
                    return Ok(self.status());
                }
                ControlMode::Returning => return Err(returning(&st)),
                _ => {}
            }
            self.control.request_limp(r.estop).map_err(|e| {
                let code = match (e, r.estop) {
                    (LimpError::Unnamed(_), None) => Code::Estopped,
                    (LimpError::Unnamed(_), Some(_)) => Code::WrongEstop,
                    (LimpError::Mode(_), _) => Code::ControlFailed,
                };
                Fault::new(code, e.to_string())
            })?;
        }
        self.torque_settled()?;
        Ok(self.status())
    }

    /// Have an arm that is limp, or going somewhere by itself, hold where it is.
    /// One that holds already goes on.
    pub fn hold(&self) -> Result<Status, Fault> {
        {
            let _st = self.state();
            if self.control.modes().mode() == ControlMode::Returning {
                self.control.modes().request_brake();
            }
        }
        drop(self.state_at_rest()?);
        self.control.request_hold();
        self.torque_settled()?;
        // Outside its box it is stopped at once.
        self.settle();
        Ok(self.status())
    }

    fn torque_settled(&self) -> Result<(), Fault> {
        self.wait(|| self.control.torque_result().is_some());
        match self.control.torque_result() {
            Some(Ok(())) => Ok(()),
            Some(Err(e)) => Err(Fault::new(Code::TorqueFailed, e)),
            None => Err(control_failed("it does not respond")),
        }
    }
}

/// What became of an action.
struct Answer {
    result: ActResult,
    /// When the observation was made that it answers, if that is known.
    at: Option<f64>,
    /// The joints it comes to, if it was accepted.
    q: Option<Vec<f64>>,
}

/// What an action asks for, in the coordinates of its action space.
enum Target {
    Joints(Vec<f64>),
    /// The tip, and the jaw.
    Tip(TipTarget, f64),
}

impl Target {
    fn read(space: ActionSpace, r: &Act) -> Result<Self, Fault> {
        let numbers = [r.q.as_deref(), r.pos.as_ref().map(|p| &p[..])];
        let numbers = numbers.into_iter().chain([r.quat.as_ref().map(|q| &q[..])]);
        let mut numbers = numbers.flatten().flatten().chain(r.jaw.as_ref());
        if !numbers.all(|x| x.is_finite()) {
            return Err(invalid("the target contains a non-finite value"));
        }
        if space == ActionSpace::Joints {
            if r.pos.is_some() || r.quat.is_some() || r.jaw.is_some() {
                return Err(invalid("in the action space joints an action has only q"));
            }
            let q = r.q.clone().ok_or_else(|| invalid("an action needs q"))?;
            if q.len() != JOINTS.len() {
                let message = format!("q has {} joints, the arm {}", q.len(), JOINTS.len());
                return Err(invalid(message));
            }
            return Ok(Self::Joints(q));
        }
        let (Some(pos), Some(jaw), None) = (r.pos, r.jaw, &r.q) else {
            let message =
                "in a Cartesian action space an action has pos and jaw, maybe quat, but no q";
            return Err(invalid(message));
        };
        let orientation = match r.quat {
            None => None,
            Some([w, x, y, z]) => {
                let q = Quaternion::new(w, x, y, z);
                if (q.norm() - 1.0).abs() > 0.01 {
                    return Err(invalid("quat is not a unit quaternion"));
                }
                Some(UnitQuaternion::from_quaternion(q))
            }
        };
        let tip = TipTarget {
            position: pos.into(),
            orientation,
        };
        Ok(Self::Tip(tip, jaw))
    }
}

impl Daemon {
    /// The joints for a tip in the coordinates of `space`.
    fn joints_for(
        &self,
        space: ActionSpace,
        mut tip: TipTarget,
        jaw: f64,
        seed: &[f64],
    ) -> (Vec<f64>, Solution) {
        if let (ActionSpace::CartesianTable, Some(table)) = (space, &self.table) {
            tip.position = table.inverse_transform_point(&tip.position.into()).coords;
            tip.orientation = (tip.orientation).map(|o| table.rotation.inverse() * o);
        }
        let solution = self.ik.solve(&tip, &positioning(seed));
        let mut q = solution.q.to_vec();
        q.push(jaw);
        (q, solution)
    }
}

/// End void sessions even when nobody asks. Also ends with the daemon.
fn watch(daemon: &Weak<Daemon>) {
    while let Some(d) = daemon.upgrade() {
        drop(d.state());
        drop(d);
        thread::sleep(WATCH);
    }
}

fn no_session() -> Fault {
    Fault::new(Code::NoSession, "there is no session")
}

fn control_failed(why: &str) -> Fault {
    let message = format!("the control loop has failed: {why}; restart the daemon");
    Fault::new(Code::ControlFailed, message)
}

fn invalid(message: impl Into<String>) -> Fault {
    Fault::new(Code::InvalidAction, message)
}

/// One connection. Dropping it ends the session it holds.
pub struct Client {
    daemon: Arc<Daemon>,
    /// The last session it started, running or not.
    session: Option<u64>,
}

impl Client {
    pub fn new(daemon: Arc<Daemon>) -> Self {
        Self {
            daemon,
            session: None,
        }
    }

    pub fn handle(&mut self, request: Request) -> Result<Reply, Fault> {
        // Nothing comes before a stop, which ends the session anyway.
        if !matches!(request, Request::Estop(_)) {
            self.heard();
        }
        let d = &self.daemon;
        let status = |s| Reply::Status(Box::new(s));
        match request {
            Request::Hello(h) if h.protocol != VERSION => {
                let message = format!("this daemon speaks protocol {VERSION}, not {}", h.protocol);
                Err(Fault::new(Code::ProtocolMismatch, message))
            }
            Request::Hello(_) => Ok(Reply::Hello(Box::new(d.discovery()))),
            Request::SessionStart(r) => {
                let started = d.start_session(r)?;
                self.session = Some(started.session);
                Ok(Reply::SessionStart(started))
            }
            Request::Observe(r) => self.observe(r).map(Reply::Observe),
            Request::Act(r) => self.act(r).map(Reply::Act),
            Request::Log(r) => self.log(r).map(|()| Reply::Done {}),
            Request::SessionEnd(r) => self.end_session(r.force).map(|()| Reply::Done {}),
            Request::Pause => d.pause().map(status),
            Request::Resume => d.resume().map(status),
            Request::Estop(r) => Ok(status(d.estop(r))),
            Request::Release(r) => d.release(r.estop).map(status),
            Request::Limp(r) => d.limp(r).map(status),
            Request::Return(r) => d.return_to(&r).map(status),
            Request::Hold => d.hold().map(status),
            Request::Reload => d.reload().map(|changed| Reply::Reloaded { changed }),
            Request::Status => Ok(status(d.status())),
        }
    }

    fn heard(&self) {
        let mut st = self.daemon.state();
        if let Some(s) = self.holds(&mut st) {
            s.heard = clock::monotonic();
        }
    }

    /// The running session, if it is this client's.
    fn holds<'a>(&self, st: &'a mut State) -> Option<&'a mut Session> {
        (st.session.as_mut()).filter(|s| Some(s.id) == self.session)
    }

    /// Why `holds` is `None`.
    fn holds_nothing(&self, st: &State) -> Fault {
        match (self.session, &st.last, &st.session) {
            (Some(mine), Some(last), _) if last.id == mine => {
                Fault::new(Code::SessionEnded, last.reason.clone())
            }
            (Some(_), ..) => Fault::new(Code::SessionEnded, "it ended some time ago"),
            (None, _, Some(s)) => {
                Fault::new(Code::NotHolder, format!("{} holds the session", s.client))
            }
            (None, _, None) => no_session(),
        }
    }

    fn observe(&self, r: Observe) -> Result<Observation, Fault> {
        let d = &self.daemon;
        if let Some(wanted) = &r.modalities {
            d.check_modalities(wanted)?;
        }
        let mut st = d.state();
        let state = d.measured()?;
        let now = clock::monotonic();
        let next = st.observations + 1;
        let session = st.session.as_ref().map(|s| s.id);
        let paused = st.session.as_ref().is_some_and(|s| s.paused_at.is_some());

        let mut mine = None;
        let mut wanted = r.modalities;
        if let Some(s) = self.holds(&mut st) {
            let t = s.time(now);
            if s.observed.len() == OBSERVATIONS {
                s.observed.pop_front();
            }
            s.observed.push_back(Observed {
                id: next,
                at: now,
                t,
            });
            mine = Some(t);
            wanted.get_or_insert_with(|| s.modalities.clone());
        }
        if mine.is_some() {
            st.observations = next;
        }
        let mode = d.control.modes().mode();
        drop(st);

        let wanted = wanted.unwrap_or_else(|| d.discovery().modalities.into_keys().collect());
        let (mut data, mut missing) = (BTreeMap::new(), Vec::new());
        let mut seen = Seen {
            id: next,
            t_mono: now,
            vectors: Vec::new(),
            images: Vec::new(),
        };
        for m in wanted {
            if let Some(frame) = d.cameras.get(&m).and_then(|c| c.frame(now)) {
                data.insert(m.clone(), frame.sample(now, r.images));
                seen.images.push((m, frame));
            } else if let Some(sample) = d.sample(&m, &state, now) {
                if let Sent::Array(value) = &sample.value {
                    seen.vectors.push((m.clone(), Arc::clone(value)));
                }
                data.insert(m, sample);
            } else {
                missing.push(m);
            }
        }
        if mine.is_some() && !paused {
            d.recorder.observed(seen);
        }
        Ok(Observation {
            obs: mine.map(|_| next),
            t: mine,
            session,
            paused,
            mode: mode.as_str(),
            faults: d.fault_names(),
            data,
            missing,
        })
    }

    fn act(&self, r: Act) -> Result<ActResult, Fault> {
        let obs = r.obs;
        let target = [
            ("q", r.q.clone()),
            ("pos", r.pos.map(Vec::from)),
            ("quat", r.quat.map(Vec::from)),
            ("jaw", r.jaw.map(|j| vec![j])),
        ];
        let Answer { result, at, q } = self.act_on(r)?;
        let now = clock::monotonic();
        let refused = result.reason.map(|r| format!("{r:?}"));
        self.daemon.recorder.acted(Acted {
            obs,
            t_mono: now,
            latency_s: at.map_or(f64::NAN, |at| now - at),
            target: (target.into_iter())
                .filter_map(|(name, v)| Some((name, v?)))
                .collect(),
            solved: q.zip(result.ik_error_m),
            refused,
        });
        Ok(result)
    }

    fn act_on(&self, r: Act) -> Result<Answer, Fault> {
        let mut st = self.daemon.state();
        let (issued, seq) = (st.observations, st.setpoints + 1);
        let Some(session) = self.holds(&mut st) else {
            return Err(self.holds_nothing(&st));
        };
        let target = Target::read(session.action_space, &r)?;
        if r.obs > issued {
            return Err(invalid(format!("there is no observation {}", r.obs)));
        }

        let refused = |reason, at| Answer {
            result: ActResult {
                accepted: false,
                reason: Some(reason),
                ik_error_m: None,
                ik_error_rad: None,
            },
            at,
            q: None,
        };
        if session.paused_at.is_some() {
            return Ok(refused(Refusal::Paused, None));
        }
        let now = clock::monotonic();
        let named = session.observed.iter().find(|o| o.id == r.obs);
        let named_at = named.map(|o| o.at);
        let answers = named
            .filter(|o| o.id > session.acted_on && now - o.at <= session.max_observation_age_s);
        let Some(&Observed { id, at, t }) = answers else {
            return Ok(refused(Refusal::StaleObservation, named_at));
        };
        session.acted_on = id;
        let (q, solution) = match target {
            Target::Joints(q) => (q, None),
            Target::Tip(tip, jaw) => {
                let seed = match &session.solved {
                    Some(q) => q.clone(),
                    None => self.daemon.measured()?.q.clone(),
                };
                let (q, solution) = self
                    .daemon
                    .joints_for(session.action_space, tip, jaw, &seed);
                session.solved = Some(q.clone());
                (q, Some(solution))
            }
        };
        st.setpoints = seq;
        self.daemon.channel.publish(Setpoint {
            q: q.clone(),
            seq,
            t_obs: t,
            t_created: at,
        });
        let done = ActResult {
            accepted: true,
            reason: None,
            ik_error_m: solution.map(|s| s.error_m),
            ik_error_rad: solution.and_then(|s| s.error_rad),
        };
        Ok(Answer {
            result: done,
            at: Some(at),
            q: Some(q),
        })
    }

    /// Into the recording, if there is one.
    fn log(&self, r: Log) -> Result<(), Fault> {
        let mut st = self.daemon.state();
        let issued = st.observations;
        let Some(session) = self.holds(&mut st) else {
            return Err(self.holds_nothing(&st));
        };
        // Of one that is forgotten by now it is not known.
        let about = (session.observed.iter().find(|o| o.id == r.obs))
            .map_or_else(clock::monotonic, |o| o.at);
        if r.obs > issued {
            let message = format!("there is no observation {}", r.obs);
            return Err(Fault::new(Code::BadRequest, message));
        }
        if !r
            .lines
            .iter()
            .all(|l| l.age_s >= 0.0 && l.age_s.is_finite())
        {
            let message = "a line's age_s is a time in seconds, not negative";
            return Err(Fault::new(Code::BadRequest, message));
        }
        match r.arrays.iter().find(|(_, a)| !a.is_consistent()) {
            None => {
                drop(st);
                self.daemon.recorder.logged(about, r);
                Ok(())
            }
            Some((name, _)) => {
                let message = format!("the data of array {name:?} does not fill its shape");
                Err(Fault::new(Code::BadRequest, message))
            }
        }
    }

    fn end_session(&self, force: bool) -> Result<(), Fault> {
        {
            let mut st = self.daemon.state();
            let mine = self.holds(&mut st).is_some();
            if !mine && !(force && st.session.is_some()) {
                return Err(self.holds_nothing(&st));
            }
            let reason = if mine {
                "ended by its client"
            } else {
                "ended by an operator"
            };
            self.daemon.end(&mut st, reason);
        }
        self.daemon.settle();
        Ok(())
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let mut st = self.daemon.state();
        if self.holds(&mut st).is_some() {
            self.daemon.end(&mut st, "the connection was lost");
        }
    }
}
