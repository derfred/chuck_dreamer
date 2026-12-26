//! The fixed-rate control thread: setpoint -> trajectory -> limits -> backend.

use std::any::Any;
use std::error::Error;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use thiserror::Error;

use crate::all_finite;
use crate::channel::{Channel, lock};
use crate::clock;
use crate::fk::{ArmFk, TipModel, positioning};
use crate::mode::{ControlMode, LimpError, ModeMachine, NotBraked, ReturnError};
use crate::safety::SafetyLimiter;
use crate::state::{ControlState, faults};
use crate::telemetry::{ControlRow, Event, Sink};
use crate::trajectory::{Trajectory, TrajectoryConfig, TrajectoryError};
use crate::workspace::WorkspaceLimit;

pub type BackendError = Box<dyn Error + Send + Sync>;

/// The arm, as the control thread uses it.
///
/// `read_state` reports a transient bus problem in the state's faults. An
/// error from either call is final: it ends the loop with an e-stop.
pub trait Backend: Send {
    /// Measure the arm, starting no work not expected to fit in `budget_s`.
    fn read_state(&mut self, budget_s: f64) -> Result<ControlState, BackendError>;
    fn write_positions(&mut self, q: &[f64]) -> Result<(), BackendError>;
    /// Take the torque off the arm, or hold it where it is then. After an error
    /// it may be limp in part.
    fn set_limp(&mut self, limp: bool) -> Result<(), BackendError>;
    /// The loop was asked to end, and does not touch the arm after this. Not
    /// called when it has failed: the arm then stays as it is.
    fn finish(&mut self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// The workspace breach that latched the current e-stop.
#[derive(Debug, Clone, PartialEq)]
pub struct Breach {
    /// Latest measured tip and its distance outside the envelope.
    pub ee_pos: [f64; 3],
    pub outside_by_m: f64,
    /// When the breach was first detected.
    pub tick: i64,
    pub t_wall: f64,
}

pub struct LoopConfig {
    pub period: Duration,
    /// What the backend may spend per tick; infinite for no limit.
    pub budget_s: f64,
    /// For the tip in the telemetry; it is logged with or without an envelope.
    pub fk: Option<ArmFk>,
}

/// What bounds the motion. Fixed for as long as one producer drives the arm.
#[derive(Debug, Clone)]
pub struct MotionLimits {
    trajectory: TrajectoryConfig,
    safety: SafetyLimiter<ArmFk>,
    policy_timeout_s: f64,
}

impl MotionLimits {
    /// `policy_timeout_s`: how long the arm goes on moving without a new
    /// setpoint. Counts from the first one.
    pub fn new(
        trajectory: TrajectoryConfig,
        safety: SafetyLimiter<ArmFk>,
        policy_timeout_s: f64,
    ) -> Result<Self, TrajectoryError> {
        trajectory.validate()?;
        if trajectory.n_joints() != safety.n_joints() {
            return Err(TrajectoryError::JointCount {
                name: "the trajectory config",
                got: trajectory.n_joints(),
                want: safety.n_joints(),
            });
        }
        if !(policy_timeout_s.is_finite() && policy_timeout_s > 0.0) {
            return Err(TrajectoryError::Config("policy_timeout_s must be positive"));
        }
        Ok(Self {
            trajectory,
            safety,
            policy_timeout_s,
        })
    }

    pub fn safety(&self) -> &SafetyLimiter<ArmFk> {
        &self.safety
    }

    /// The same without the workspace envelope.
    fn unbounded(&self) -> Self {
        let mut limits = self.clone();
        limits.safety = limits.safety.unbounded();
        limits
    }
}

/// A pose for the arm to go to by itself.
#[derive(Debug, Clone)]
pub struct Return {
    pub q: Vec<f64>,
    /// How fast. Their envelope, if there is one, does not count.
    pub limits: MotionLimits,
}

#[derive(Debug, Error)]
pub enum StartError {
    #[error("the control loop is already running")]
    Running,
    #[error("cannot spawn the control thread: {0}")]
    Spawn(#[from] std::io::Error),
}

/// Lifecycle flags of one run of the thread.
#[derive(Default)]
struct Signal {
    /// (stop requested, thread finished)
    flags: Mutex<(bool, bool)>,
    changed: Condvar,
}

impl Signal {
    fn set(&self, f: impl FnOnce(&mut (bool, bool))) {
        f(&mut lock(&self.flags));
        self.changed.notify_all();
    }

    fn stop_requested(&self) -> bool {
        lock(&self.flags).0
    }

    fn finished(&self) -> bool {
        lock(&self.flags).1
    }

    /// Wait up to `timeout` for `until`; whether it came.
    fn wait(&self, timeout: Duration, until: impl Fn(&(bool, bool)) -> bool) -> bool {
        let (flags, _) = self
            .changed
            .wait_timeout_while(lock(&self.flags), timeout, |f| !until(f))
            .unwrap_or_else(PoisonError::into_inner);
        until(&flags)
    }
}

/// What somebody wants done about the torque, and what became of it.
#[derive(Debug, Clone, PartialEq)]
enum Torque {
    Settled,
    /// Off, clearing the e-stop of this number if there is one.
    LimpWanted(Option<u64>),
    HoldWanted,
    Failed(String),
}

/// What the control thread shares with everyone else.
struct Shared {
    cfg: LoopConfig,
    limits: Mutex<Arc<MotionLimits>>,
    timed_out: AtomicBool,
    modes: ModeMachine<Option<Breach>>,
    ticks: AtomicI64,
    channel: Arc<Channel>,
    sink: Arc<dyn Sink>,
    failure: Mutex<Option<String>>,
    torque: Mutex<Torque>,
    /// Where to return to.
    going_to: Mutex<Option<Arc<Return>>>,
}

impl Shared {
    fn event(&self, name: &'static str, detail: String) {
        let tick = self.ticks.load(Ordering::Relaxed);
        self.sink.event(Event::now(name, tick, detail));
    }

    fn estop_event(&self, reason: &str) {
        self.event("estop", format!("{reason}; holding, release() required"));
    }

    /// The thread is about to end on its own: leave the arm latched, so that
    /// nothing mistakes a dead loop for a working one.
    fn fail(&self, error: String) {
        self.event("control_failed", error.clone());
        let reason = format!("control loop failed: {error}");
        *lock(&self.failure) = Some(error);
        if self.modes.latch_estop(&reason, None) {
            self.estop_event(&reason);
        }
    }
}

/// Owns the control thread. All methods may be called from any thread.
pub struct ControlLoop {
    shared: Arc<Shared>,
    run: Mutex<Option<(JoinHandle<()>, Arc<Signal>)>>,
}

impl ControlLoop {
    pub fn new(
        cfg: LoopConfig,
        limits: MotionLimits,
        channel: Arc<Channel>,
        sink: Arc<dyn Sink>,
    ) -> Self {
        Self {
            shared: Arc::new(Shared {
                cfg,
                limits: Mutex::new(Arc::new(limits)),
                timed_out: AtomicBool::new(false),
                modes: ModeMachine::default(),
                ticks: AtomicI64::new(0),
                channel,
                sink,
                failure: Mutex::new(None),
                torque: Mutex::new(Torque::Settled),
                going_to: Mutex::new(None),
            }),
            run: Mutex::new(None),
        }
    }

    pub fn start(&self, backend: Box<dyn Backend>) -> Result<(), StartError> {
        let mut run = lock(&self.run);
        if run.as_ref().is_some_and(|(_, s)| !s.finished()) {
            return Err(StartError::Running);
        }
        *lock(&self.shared.failure) = None;
        let signal = Arc::new(Signal::default());
        let (shared, sig) = (Arc::clone(&self.shared), Arc::clone(&signal));
        let handle = std::thread::Builder::new()
            .name("runtime-control".into())
            .spawn(move || {
                // Consumes the backend, so it is released before `finished`.
                let result = catch_unwind(AssertUnwindSafe(|| run_loop(&shared, backend, &sig)));
                match result {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => shared.fail(e.to_string()),
                    Err(panic) => shared.fail(format!("panic: {}", panic_message(&*panic))),
                }
                sig.set(|f| f.1 = true);
            })?;
        *run = Some((handle, signal));
        Ok(())
    }

    /// Ask the thread to end and wait for it. `false` if it is still stuck in
    /// the backend after `timeout`; it ends as soon as that call returns.
    pub fn stop(&self, timeout: Duration) -> bool {
        let Some(signal) = lock(&self.run).as_ref().map(|(_, s)| Arc::clone(s)) else {
            return true;
        };
        signal.set(|f| f.0 = true);
        if !signal.wait(timeout, |f| f.1) {
            return false;
        }
        let ended = lock(&self.run).take();
        if let Some((handle, _)) = ended {
            let _ = handle.join();
        }
        true
    }

    pub fn running(&self) -> bool {
        lock(&self.run).as_ref().is_some_and(|(_, s)| !s.finished())
    }

    /// Why the thread ended on its own, until the next `start`.
    pub fn failure(&self) -> Option<String> {
        lock(&self.shared.failure).clone()
    }

    pub fn ticks(&self) -> i64 {
        self.shared.ticks.load(Ordering::Relaxed)
    }

    /// Whether the arm is holding because setpoints stopped coming.
    pub fn timed_out(&self) -> bool {
        self.shared.timed_out.load(Ordering::Relaxed)
    }

    /// Let a braked arm move, within `limits`. They stay in force after it
    /// has stopped again.
    pub fn resume_with(&self, limits: MotionLimits) -> Result<(), NotBraked> {
        match self.shared.modes.mode() {
            ControlMode::Braked => {}
            mode => return Err(NotBraked(mode)),
        }
        self.change_limits(limits)?;
        self.shared.modes.release()
    }

    /// Put other limits in force for an arm that does not move: a planned
    /// motion belongs to the limits it was planned with.
    pub fn change_limits(&self, limits: MotionLimits) -> Result<(), NotBraked> {
        match self.shared.modes.mode() {
            ControlMode::Braked | ControlMode::Estop | ControlMode::Limp => {
                *lock(&self.shared.limits) = Arc::new(limits);
                Ok(())
            }
            mode => Err(NotBraked(mode)),
        }
    }

    /// Those in force for policies.
    pub fn limits(&self) -> Arc<MotionLimits> {
        Arc::clone(&lock(&self.shared.limits))
    }

    /// Have the arm go limp. `estop` is the e-stop this clears, if there is one.
    pub fn request_limp(&self, estop: Option<u64>) -> Result<(), LimpError> {
        self.shared.modes.may_limp(estop)?;
        *lock(&self.shared.torque) = Torque::LimpWanted(estop);
        Ok(())
    }

    /// Have the arm go to a pose, whatever it is doing and wherever its tip is.
    /// What moves comes to rest first, and an arm that is limp holds. `estop`
    /// is the e-stop this clears, if there is one.
    pub fn request_return(&self, to: Return, estop: Option<u64>) -> Result<(), ReturnError> {
        let mut going_to = lock(&self.shared.going_to);
        self.shared.modes.request_return(estop)?;
        let limits = to.limits.unbounded();
        *going_to = Some(Arc::new(Return { limits, ..to }));
        Ok(())
    }

    /// Have a limp arm hold the pose it is in.
    pub fn request_hold(&self) {
        *lock(&self.shared.torque) = Torque::HoldWanted;
    }

    /// What became of the last such request; `None` before it is done.
    pub fn torque_result(&self) -> Option<Result<(), String>> {
        match &*lock(&self.shared.torque) {
            Torque::Settled => Some(Ok(())),
            Torque::Failed(e) => Some(Err(e.clone())),
            Torque::LimpWanted(_) | Torque::HoldWanted => None,
        }
    }

    pub fn modes(&self) -> &ModeMachine<Option<Breach>> {
        &self.shared.modes
    }
}

impl Drop for ControlLoop {
    fn drop(&mut self) {
        // Not joined: the thread may be waiting for a lock our caller holds.
        if let Some((_, signal)) = lock(&self.run).as_ref() {
            signal.set(|f| f.0 = true);
        }
    }
}

fn panic_message(panic: &(dyn Any + Send)) -> &str {
    panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("unknown")
}

fn run_loop(
    shared: &Shared,
    backend: Box<dyn Backend>,
    signal: &Signal,
) -> Result<(), BackendError> {
    if let Err(e) = chuck_realtime::wake_in_time(shared.cfg.period) {
        shared.event("not_realtime", e.to_string());
    }
    let mut controller = Controller::prime(shared, backend)?;
    let mut deadline = Instant::now();
    while !signal.stop_requested() {
        controller.tick()?;

        deadline += shared.cfg.period;
        let now = Instant::now();
        if deadline > now {
            // Returns early on a stop request.
            signal.wait(deadline - now, |f| f.0);
        } else {
            let late = (now - deadline).as_secs_f64();
            shared.event("control_overrun", format!("late_by={late:.4}s"));
            // Catching up would run a burst of back-to-back ticks at a robot.
            deadline = now;
        }
    }
    if let Err(e) = controller.backend.finish() {
        shared.event("finish_failed", e.to_string());
    }
    Ok(())
}

/// The control thread's own state.
struct Controller<'a> {
    shared: &'a Shared,
    /// Those of the current tick.
    limits: Arc<MotionLimits>,
    backend: Box<dyn Backend>,
    trajectory: Trajectory,
    /// `now` of the previous measurement.
    last_now: f64,
    /// The last command written, which the next plan and step start from.
    /// `None` when nothing holds the arm there.
    q_cmd_last: Option<Vec<f64>>,
    /// Whether the arm has no torque. It then gets no commands.
    limp: bool,
    /// The mode in which holding a limp arm has failed, not to be tried again
    /// before the next one.
    unheld: Option<ControlMode>,
    /// Whether the last command was slowed down.
    slowed: bool,
    /// Those of the last measurement.
    faults: u32,
    seq_last: Option<i64>,
    /// When the last setpoint was picked up; `None` until the first one after
    /// any change of mode.
    setpoint_at: Option<f64>,
    /// What the planned return leads to; `None` before it is planned.
    going_to: Option<Arc<Return>>,
}

impl<'a> Controller<'a> {
    fn prime(shared: &'a Shared, mut backend: Box<dyn Backend>) -> Result<Self, BackendError> {
        let limits = Arc::clone(&lock(&shared.limits));
        let state = backend.read_state(f64::INFINITY)?;
        check_state(&state, limits.safety.n_joints())?;
        Ok(Self {
            trajectory: Trajectory::hold(&state.q, &limits.trajectory)?,
            limits,
            last_now: state.now,
            shared,
            backend,
            q_cmd_last: None,
            limp: false,
            unheld: None,
            slowed: false,
            faults: 0,
            seq_last: None,
            setpoint_at: None,
            going_to: None,
        })
    }

    fn tick(&mut self) -> Result<(), BackendError> {
        let shared = self.shared;
        let cfg = &shared.cfg;
        self.limits = Arc::clone(&lock(&shared.limits));
        let limits = Arc::clone(&self.limits);
        let tick = shared.ticks.load(Ordering::Relaxed);
        // Before the measurement, so that an arm holds where it is by then.
        let regained = self.follow_torque();
        let mut row = ControlRow {
            t_wall: clock::wall(),
            t_mono: clock::monotonic(),
            tick,
            action_age_s: -1.0,
            ws_scale: 1.0,
            volt_min: f64::NAN,
            ..ControlRow::default()
        };

        let t0 = Instant::now();
        let mut state = self.backend.read_state(cfg.budget_s)?;
        row.read_state_s = t0.elapsed().as_secs_f64();
        check_state(&state, limits.safety.n_joints())?;
        state.tick = tick;
        let state = Arc::new(state);
        shared.channel.publish_state(Arc::clone(&state));

        let dt = state.now - self.last_now;
        self.last_now = state.now;

        // Once per change: a hot servo stays hot for many ticks.
        if state.faults != self.faults {
            self.faults = state.faults;
            let mut detail = match state.faults {
                0 => "recovered".to_owned(),
                bits => format!("{} q_age={:.4}", faults::names(bits).join("|"), state.q_age),
            };
            if !state.note.is_empty() {
                detail = format!("{detail} ({})", state.note);
            }
            shared.event("read_degraded", detail);
        }

        if regained {
            self.trajectory = Trajectory::hold(&state.q, &limits.trajectory)?;
        }
        let mode = self.follow_mode(&state, &mut row)?;
        // Those of a return are its own.
        let limits = Arc::clone(&self.limits);

        row.dt = dt;
        row.mode = mode.as_str();
        row.q_age = state.q_age;
        row.read_s = state.read_s;
        row.faults = state.faults;
        row.load.clone_from(&state.load);
        if let Some(volt) = &state.volt {
            row.volt_min = volt.iter().copied().fold(f64::INFINITY, f64::min);
        }
        row.ee_pos = cfg.fk.as_ref().map(|fk| tip(fk, &state.q));

        let mut reference = self.trajectory.tick(dt, &limits.trajectory);
        if reference.is_none() {
            // The segment ran out: coast to a stop and hold there.
            self.trajectory = self.trajectory.brake(&limits.trajectory);
            reference = self.trajectory.tick(dt, &limits.trajectory);
        }
        if let Some(reference) = reference
            && !self.limp
        {
            self.command(&state, reference.q, mode, &mut row)?;
        }

        row.q_meas.clone_from(&state.q);
        shared.sink.row(row);
        shared.ticks.store(tick + 1, Ordering::Relaxed);
        Ok(())
    }

    /// Let go of the arm, or hold it again, as requested or as the mode asks
    /// for. Returns whether it has just begun to hold.
    fn follow_torque(&mut self) -> bool {
        let shared = self.shared;
        let wanted = lock(&shared.torque).clone();
        let result = match wanted {
            Torque::LimpWanted(estop) => Some(self.let_go(estop)),
            Torque::HoldWanted if self.limp => Some(self.backend.set_limp(false)),
            Torque::HoldWanted => Some(Ok(())),
            Torque::Settled | Torque::Failed(_) => None,
        };
        let mut regained = false;
        if let Some(result) = result {
            if wanted == Torque::HoldWanted && result.is_ok() {
                regained = std::mem::take(&mut self.limp);
                shared.modes.held();
            }
            *lock(&shared.torque) = match result {
                Ok(()) => Torque::Settled,
                Err(e) => {
                    shared.event("torque_failed", e.to_string());
                    Torque::Failed(e.to_string())
                }
            };
        }
        // An e-stop freezes an arm that was limp, too.
        let mode = shared.modes.mode();
        if self.limp && mode != ControlMode::Limp && self.unheld != Some(mode) {
            match self.backend.set_limp(false) {
                Ok(()) => {
                    self.limp = false;
                    regained = true;
                }
                Err(e) => {
                    shared.event("torque_failed", e.to_string());
                    self.unheld = Some(mode);
                    // So that nobody takes it for an arm that can be driven.
                    let _ = shared.modes.limp(None);
                    shared.modes.stayed_limp();
                }
            }
        }
        if !self.limp || mode == ControlMode::Limp {
            self.unheld = None;
        }
        regained
    }

    fn let_go(&mut self, estop: Option<u64>) -> Result<(), BackendError> {
        self.shared.modes.may_limp(estop)?;
        let gone = self.backend.set_limp(true);
        // Somebody else may have been faster.
        let agreed = gone.and_then(|()| Ok(self.shared.modes.limp(estop)?));
        if let Err(e) = agreed {
            self.backend.set_limp(false)?;
            return Err(e);
        }
        self.limp = true;
        // It is moved by hand before the next command.
        self.q_cmd_last = None;
        Ok(())
    }

    /// Replace the trajectory if the mode or a new setpoint asks for it.
    fn follow_mode(
        &mut self,
        state: &ControlState,
        row: &mut ControlRow,
    ) -> Result<ControlMode, BackendError> {
        let limits = Arc::clone(&self.limits);
        let cfg = &limits.trajectory;
        let (mode, entered) = self.shared.modes.take();
        if entered {
            self.setpoint_at = None;
            self.shared.timed_out.store(false, Ordering::Relaxed);
            let name = mode.as_str().to_uppercase();
            self.shared
                .event("mode_change", format!("{name} q_age={:.4}", state.q_age));
        }
        // Stops are planned once, on entry: a hold planned again from every
        // measurement would follow a coasting arm instead of stopping it.
        match mode {
            ControlMode::Estop if entered => self.trajectory = Trajectory::hold(&state.q, cfg)?,
            ControlMode::Braking if entered => self.trajectory = self.trajectory.brake(cfg),
            ControlMode::Braking if self.trajectory.stationary(cfg) => {
                self.shared.modes.braked();
            }
            ControlMode::Returning => self.go_back(state, entered)?,
            ControlMode::Normal => {
                self.watch_policy(state);
                self.follow_setpoint(state, row);
            }
            _ => {}
        }
        Ok(mode)
    }

    /// Come to rest, then go to where the arm is to return to.
    fn go_back(&mut self, state: &ControlState, entered: bool) -> Result<(), BackendError> {
        if entered {
            self.going_to = None;
            self.trajectory = self.trajectory.brake(&self.limits.trajectory);
        }
        let Some(to) = self.going_to.clone() else {
            // No faster than whatever moved it was allowed to be.
            let at_rest = !entered && self.trajectory.stationary(&self.limits.trajectory);
            self.limits = Arc::new(self.limits.unbounded());
            let to = lock(&self.shared.going_to).clone();
            if let Some(to) = to
                && at_rest
                && !self.limp
            {
                let from = self.q_cmd_last.as_ref().unwrap_or(&state.q);
                self.trajectory = Trajectory::between(from, &to.q, &to.limits.trajectory)?;
                self.limits = Arc::new(to.limits.clone());
                self.going_to = Some(to);
            }
            return Ok(());
        };
        self.limits = Arc::new(to.limits.clone());
        let q = self.trajectory.eval().q;
        let there = q.iter().zip(&to.q).all(|(a, b)| (a - b).abs() < 1e-6);
        if there && self.trajectory.stationary(&to.limits.trajectory) {
            self.shared.modes.arrived();
        }
        Ok(())
    }

    /// Brake, once, when setpoints have stopped coming.
    fn watch_policy(&mut self, state: &ControlState) {
        let timeout = self.limits.policy_timeout_s;
        let silent = self.setpoint_at.map_or(0.0, |at| state.now - at);
        if silent > timeout && !self.shared.timed_out.swap(true, Ordering::Relaxed) {
            self.trajectory = self.trajectory.brake(&self.limits.trajectory);
            let detail = format!("no setpoint for {silent:.3}s; holding until the next one");
            self.shared.event("policy_timeout", detail);
        }
    }

    fn follow_setpoint(&mut self, state: &ControlState, row: &mut ControlRow) {
        let Some(setpoint) = self.shared.channel.setpoint() else {
            return;
        };
        if self.seq_last == Some(setpoint.seq) {
            return;
        }
        let cfg = &self.limits.trajectory;
        // A plan made after a brake starts at rest, so the arm has to be.
        if self.shared.timed_out.load(Ordering::Relaxed) && !self.trajectory.stationary(cfg) {
            return;
        }
        self.seq_last = Some(setpoint.seq);
        row.action_age_s = state.now - setpoint.t_created;
        let planned = self.trajectory.update(
            &setpoint.q,
            setpoint.t_obs,
            &state.q,
            self.q_cmd_last.as_deref(),
            cfg,
        );
        match planned {
            Ok(t) => {
                self.trajectory = t;
                self.setpoint_at = Some(state.now);
                self.shared.timed_out.store(false, Ordering::Relaxed);
            }
            // The running segment ends in a hold, so ignoring it is safe.
            Err(e) => self
                .shared
                .event("bad_setpoint", format!("seq={} ignored: {e}", setpoint.seq)),
        }
    }

    fn command(
        &mut self,
        state: &ControlState,
        q_ref: Vec<f64>,
        mode: ControlMode,
        row: &mut ControlRow,
    ) -> Result<(), BackendError> {
        let (mut q_cmd, limits) = self.limits.safety.limit(state, &q_ref)?;
        row.target = Some(q_ref);
        row.clamped = limits.clamped;
        row.stale = state.stale();
        if let Some(ws) = &limits.workspace {
            row.ws_scale = ws.scale;
            row.ws_breach_m = ws.breach_m;
            if ws.breached {
                self.breach(ws, row);
                // The arm may be moved by hand before the next command.
                self.q_cmd_last = None;
                return Ok(());
            }
        }
        // An e-stop freezes the arm where it is measured, however far a command
        // that it has not caught up with is from there.
        if mode != ControlMode::Estop {
            let last = self.q_cmd_last.as_ref().unwrap_or(&state.q);
            let dt = row.dt.min(self.limits.trajectory.dt_max);
            let slowed = self.limits.safety.slowed(last, &q_cmd, dt);
            row.slowed = slowed.is_some();
            if row.slowed && !self.slowed {
                let detail = "a command was too far from the last one".into();
                self.shared.event("speed_limited", detail);
            }
            self.slowed = row.slowed;
            q_cmd = slowed.unwrap_or(q_cmd);
        }
        let t0 = Instant::now();
        self.backend.write_positions(&q_cmd)?;
        row.write_positions_s = t0.elapsed().as_secs_f64();
        self.q_cmd_last = Some(q_cmd.clone());
        row.q_cmd = Some(q_cmd);
        Ok(())
    }

    /// Latch an e-stop for a tip measured outside the envelope, announcing it
    /// once. While the stop holds, only the tip's latest position is updated.
    fn breach(&self, ws: &WorkspaceLimit, row: &ControlRow) {
        let modes = &self.shared.modes;
        let latest = Breach {
            ee_pos: ws.ee_pos.into(),
            outside_by_m: ws.breach_m,
            tick: row.tick,
            t_wall: clock::wall(),
        };
        if modes.latch_breach("workspace breach", Some(latest.clone())) {
            let ee = latest.ee_pos.map(|v| (v * 1e4).round_ties_even() / 1e4);
            let detail = format!("ee={ee:?} outside_by={:.4}m", ws.breach_m);
            self.shared.event("workspace_breach", detail);
            self.shared.estop_event("workspace breach");
        } else {
            modes.update_latch(|payload| {
                *payload = Some(match payload.take() {
                    Some(first) => Breach {
                        tick: first.tick,
                        t_wall: first.t_wall,
                        ..latest
                    },
                    None => latest,
                });
            });
        }
    }
}

fn check_state(state: &ControlState, n_joints: usize) -> Result<(), BackendError> {
    if state.q.len() != n_joints {
        let got = state.q.len();
        return Err(format!("the backend measured {got} joints, expected {n_joints}").into());
    }
    if !all_finite(&state.q) || !state.now.is_finite() {
        return Err("the backend returned a non-finite measurement".into());
    }
    Ok(())
}

fn tip(fk: &ArmFk, q: &[f64]) -> [f64; 3] {
    fk.tip(&positioning(q)).into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::channel::Setpoint;

    const SEC: Duration = Duration::from_secs(5);

    /// An arm that lands on every command. `fail_at` makes that read go wrong.
    struct Echo {
        q: Vec<f64>,
        reads: usize,
        limp: bool,
        fail_at: Option<(usize, Failure)>,
    }

    #[derive(Clone, Copy)]
    enum Failure {
        Error,
        Panic,
        Nan,
    }

    impl Backend for Echo {
        fn read_state(&mut self, _: f64) -> Result<ControlState, BackendError> {
            self.reads += 1;
            let mut state = ControlState::at(clock::monotonic(), self.q.clone());
            match self.fail_at {
                Some((at, failure)) if at == self.reads => match failure {
                    Failure::Error => return Err("cable unplugged".into()),
                    Failure::Panic => panic!("boom"),
                    Failure::Nan => state.q[0] = f64::NAN,
                },
                _ => {}
            }
            Ok(state)
        }
        fn write_positions(&mut self, q: &[f64]) -> Result<(), BackendError> {
            assert!(!self.limp, "a command for a limp arm");
            self.q = q.to_vec();
            Ok(())
        }
        /// While limp it is moved; past 1 rad it cannot hold.
        fn set_limp(&mut self, limp: bool) -> Result<(), BackendError> {
            if limp {
                self.q[0] += 0.4;
            } else if self.q[0] > 1.0 {
                return Err("out of range".into());
            }
            self.limp = limp;
            Ok(())
        }
    }

    #[derive(Default)]
    struct Log(Mutex<(Vec<ControlRow>, Vec<Event>)>);

    impl Sink for Log {
        fn row(&self, row: ControlRow) {
            lock(&self.0).0.push(row);
        }
        fn event(&self, event: Event) {
            lock(&self.0).1.push(event);
        }
    }

    impl Log {
        fn events(&self, name: &str) -> Vec<String> {
            let log = lock(&self.0);
            let named = log.1.iter().filter(|e| e.name == name);
            named.map(|e| e.detail.clone()).collect()
        }
    }

    fn limits(v_max: f64, timeout: f64) -> MotionLimits {
        let v = vec![v_max; 6];
        let trajectory = TrajectoryConfig::new(v.clone(), vec![6.0; 6], 0.1);
        let safety = SafetyLimiter::new(vec![-2.0; 6], vec![2.0; 6], v, 0.1, None).unwrap();
        MotionLimits::new(trajectory, safety, timeout).unwrap()
    }

    fn start(fail_at: Option<(usize, Failure)>) -> (ControlLoop, Arc<Channel>, Arc<Log>) {
        let (channel, log) = (Arc::new(Channel::default()), Arc::new(Log::default()));
        let cfg = LoopConfig {
            period: Duration::from_millis(2),
            budget_s: f64::INFINITY,
            fk: None,
        };
        let control = ControlLoop::new(cfg, limits(1.5, 60.0), Arc::clone(&channel), log.clone());
        let q = vec![0.0; 6];
        let backend = Echo {
            q,
            reads: 0,
            limp: false,
            fail_at,
        };
        control.start(Box::new(backend)).unwrap();
        (control, channel, log)
    }

    fn setpoint(seq: i64, q: Vec<f64>) -> Setpoint {
        Setpoint {
            q,
            seq,
            t_obs: seq as f64 * 0.1,
            t_created: clock::monotonic(),
        }
    }

    fn wait_until(what: impl Fn() -> bool) {
        let deadline = Instant::now() + SEC;
        while !what() {
            assert!(Instant::now() < deadline, "timed out");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn it_follows_a_setpoint_brakes_and_stops() {
        let (control, channel, log) = start(None);
        assert!(control.start(Box::new(NoArm)).is_err(), "already running");
        channel.publish(setpoint(1, vec![0.2; 6]));
        wait_until(|| channel.state().is_some_and(|s| s.q[0] > 0.1));
        control.modes().request_brake();
        assert!(control.modes().wait_for(ControlMode::Braked, Some(SEC)));
        assert!(control.stop(SEC) && !control.running());
        assert_eq!(control.failure(), None);
        let rows = &lock(&log.0).0;
        assert_eq!(rows.iter().filter(|r| r.action_age_s >= 0.0).count(), 1);
        assert_eq!(rows.len() as i64, control.ticks());
    }

    struct NoArm;
    impl Backend for NoArm {
        fn read_state(&mut self, _: f64) -> Result<ControlState, BackendError> {
            Err("no arm".into())
        }
        fn write_positions(&mut self, _: &[f64]) -> Result<(), BackendError> {
            Err("no arm".into())
        }
        fn set_limp(&mut self, _: bool) -> Result<(), BackendError> {
            Err("no arm".into())
        }
    }

    fn settled(control: &ControlLoop) -> Result<(), String> {
        wait_until(|| control.torque_result().is_some());
        control.torque_result().unwrap()
    }

    #[test]
    fn a_limp_arm_gets_no_commands_and_holds_where_it_was_left() {
        let (control, channel, _) = start(None);
        let at = || channel.state().unwrap().q[0];
        assert!(control.request_limp(None).is_err(), "it may be moving");
        control.modes().request_brake();
        assert!(control.modes().wait_for(ControlMode::Braked, Some(SEC)));
        control.request_limp(None).unwrap();
        settled(&control).unwrap();
        assert_eq!(control.modes().mode(), ControlMode::Limp);
        control.request_hold();
        settled(&control).unwrap();
        assert_eq!(control.modes().mode(), ControlMode::Braked);
        let ticks = control.ticks();
        wait_until(|| control.ticks() > ticks + 5);
        assert_eq!(at(), 0.4);
        // An e-stop has it hold as well.
        control.request_limp(None).unwrap();
        settled(&control).unwrap();
        control.modes().latch_estop("x", None);
        let ticks = control.ticks();
        wait_until(|| control.ticks() > ticks + 5);
        assert_eq!(at(), 0.8);
        // Out of its range it cannot, and nobody may take it for held.
        control.request_limp(Some(1)).unwrap();
        settled(&control).unwrap();
        control.request_hold();
        assert_eq!(settled(&control), Err("out of range".into()));
        assert_eq!(control.modes().mode(), ControlMode::Limp);
        let id = 2;
        control.modes().latch_estop("y", None);
        wait_until(|| control.modes().clear_estop(id).is_ok());
        assert!(control.modes().wait_for(ControlMode::Limp, Some(SEC)));
        assert!(control.running());
    }

    fn go(control: &ControlLoop, q: f64, estop: Option<u64>) -> Result<(), ReturnError> {
        let to = Return {
            q: vec![q; 6],
            limits: limits(0.5, 60.0),
        };
        control.request_return(to, estop)
    }

    #[test]
    fn the_arm_returns_slowly_from_a_motion_an_estop_and_limp() {
        let (control, channel, log) = start(None);
        wait_until(|| channel.state().is_some());
        let at = || channel.state().unwrap().q[0];
        let back = |q: f64| {
            assert!(control.modes().wait_for(ControlMode::Braked, Some(SEC)));
            wait_until(|| (at() - q).abs() < 1e-6);
        };
        channel.publish(setpoint(1, vec![1.0; 6]));
        wait_until(|| at() > 0.3);
        go(&control, 0.1, None).unwrap();
        back(0.1);

        control.modes().latch_estop("x", None);
        assert_eq!(go(&control, 0.0, None), Err(ReturnError::Unnamed(1)));
        wait_until(|| go(&control, 0.0, Some(1)).is_ok());
        back(0.0);

        control.request_limp(None).unwrap();
        settled(&control).unwrap();
        assert_eq!(at(), 0.4);
        go(&control, 0.2, None).unwrap();
        back(0.2);

        // Somewhere else on the way, then no further.
        go(&control, -1.0, None).unwrap();
        wait_until(|| at() < 0.1);
        go(&control, 1.0, None).unwrap();
        wait_until(|| at() > 0.2);
        control.modes().request_brake();
        assert!(control.modes().wait_for(ControlMode::Braked, Some(SEC)));
        assert!(at() < 0.5);
        assert!(control.stop(SEC));
        let rows = &lock(&log.0).0;
        let slow = |r: &&ControlRow| r.mode == "returning" && r.tick > 1000;
        assert!(rows.iter().filter(slow).all(|r| !r.slowed && !r.clamped));
        assert_eq!(control.failure(), None);
    }

    #[test]
    fn a_failing_backend_leaves_the_arm_estopped() {
        for (failure, says) in [
            (Failure::Error, "cable unplugged"),
            (Failure::Panic, "panic: boom"),
            (Failure::Nan, "non-finite"),
        ] {
            let (control, _, log) = start(Some((5, failure)));
            wait_until(|| !control.running());
            assert_eq!(control.modes().mode(), ControlMode::Estop);
            assert!(control.failure().unwrap().contains(says));
            assert!(log.events("estop")[0].contains(says));
            assert_eq!(log.events("control_failed").len(), 1);
            assert!(control.stop(SEC));
        }
    }

    #[test]
    fn a_bad_setpoint_is_reported_once_and_ignored() {
        let (control, channel, log) = start(None);
        channel.publish(setpoint(1, vec![f64::NAN; 6]));
        wait_until(|| !log.events("bad_setpoint").is_empty());
        let ticks = control.ticks();
        wait_until(|| control.ticks() > ticks + 5);
        assert_eq!(log.events("bad_setpoint").len(), 1);
        assert_eq!(control.modes().mode(), ControlMode::Normal);
        channel.publish(setpoint(2, vec![0.2; 6]));
        wait_until(|| channel.state().is_some_and(|s| s.q[0] > 0.1));
        assert!(control.stop(SEC));
    }

    #[test]
    fn the_arm_stops_for_a_silent_policy_and_goes_on_with_the_next_setpoint() {
        let (control, channel, log) = start(None);
        control.modes().request_brake();
        assert!(control.modes().wait_for(ControlMode::Braked, Some(SEC)));
        control.resume_with(limits(1.0, 0.1)).unwrap();
        // Waiting for the first setpoint is not a timeout.
        std::thread::sleep(Duration::from_millis(200));
        assert!(!control.timed_out());

        // Two seconds of motion at least, so it is stopped on the way.
        channel.publish(setpoint(1, vec![1.9; 6]));
        wait_until(|| control.timed_out());
        std::thread::sleep(Duration::from_millis(150));
        let held = channel.state().unwrap().q[0];
        assert!(held > 0.0 && held < 1.0, "{held}");
        std::thread::sleep(Duration::from_millis(50));
        assert!((channel.state().unwrap().q[0] - held).abs() < 1e-9);
        assert_eq!(control.modes().mode(), ControlMode::Normal);
        assert_eq!(log.events("policy_timeout").len(), 1);

        channel.publish(setpoint(2, vec![1.9; 6]));
        wait_until(|| !control.timed_out());
        wait_until(|| channel.state().unwrap().q[0] > held + 1e-5);
        assert!(control.stop(SEC));
    }

    #[test]
    fn limits_only_change_while_the_arm_is_braked() {
        let (control, channel, log) = start(None);
        let refused = control.resume_with(limits(0.2, 60.0));
        assert_eq!(refused, Err(NotBraked(ControlMode::Normal)));
        let refused = control.change_limits(limits(0.2, 60.0));
        assert_eq!(refused, Err(NotBraked(ControlMode::Normal)));
        control.modes().request_brake();
        assert!(control.modes().wait_for(ControlMode::Braked, Some(SEC)));
        control.resume_with(limits(0.2, 60.0)).unwrap();
        channel.publish(setpoint(1, vec![0.2; 6]));
        wait_until(|| channel.state().unwrap().q[0] > 0.15);
        assert!(control.stop(SEC));
        let rows = &lock(&log.0).0;
        let fastest = rows
            .windows(50)
            .map(|w| (w[49].q_meas[0] - w[0].q_meas[0]) / (w[49].t_mono - w[0].t_mono))
            .fold(0.0, f64::max);
        assert!(fastest < 0.3, "{fastest}");
    }

    #[test]
    fn a_command_keeps_to_the_speed_limit_whatever_was_planned() {
        let (control, channel, log) = start(None);
        control.modes().request_brake();
        assert!(control.modes().wait_for(ControlMode::Braked, Some(SEC)));
        // As if the planner got it wrong.
        let slow = SafetyLimiter::new(vec![-2.0; 6], vec![2.0; 6], vec![0.5; 6], 0.1, None);
        let fast = TrajectoryConfig::new(vec![3.0; 6], vec![30.0; 6], 0.1);
        let limits = MotionLimits::new(fast, slow.unwrap(), 60.0).unwrap();
        control.resume_with(limits).unwrap();
        channel.publish(setpoint(1, vec![0.3; 6]));
        wait_until(|| channel.state().unwrap().q[0] > 0.299);
        assert!(control.stop(SEC));
        assert_eq!(log.events("speed_limited").len(), 1);
        let rows = &lock(&log.0).0;
        for w in rows.windows(2) {
            if let (Some(a), Some(b)) = (&w[0].q_cmd, &w[1].q_cmd) {
                assert!((b[0] - a[0]).abs() <= 0.5 * 1.021 * w[1].dt + 1e-12);
            }
        }
        assert!(rows.iter().any(|r| r.slowed));
    }
}
