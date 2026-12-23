//! The fixed-rate control thread: setpoint -> trajectory -> limits -> backend.

use std::any::Any;
use std::error::Error;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use thiserror::Error;

use crate::all_finite;
use crate::channel::{Channel, lock};
use crate::clock;
use crate::fk::{ArmFk, N_POSITIONING, TipModel};
use crate::mode::{ControlMode, ModeMachine};
use crate::safety::SafetyLimiter;
use crate::state::ControlState;
use crate::telemetry::{ControlRow, Event, Sink};
use crate::trajectory::{Trajectory, TrajectoryConfig};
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
    pub trajectory: TrajectoryConfig,
    pub safety: SafetyLimiter<ArmFk>,
    /// For the tip in the telemetry; it is logged with or without an envelope.
    pub fk: Option<ArmFk>,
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

/// What the control thread shares with everyone else.
struct Shared {
    cfg: LoopConfig,
    modes: ModeMachine<Option<Breach>>,
    ticks: AtomicI64,
    channel: Arc<Channel>,
    sink: Arc<dyn Sink>,
    failure: Mutex<Option<String>>,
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
    pub fn new(cfg: LoopConfig, channel: Arc<Channel>, sink: Arc<dyn Sink>) -> Self {
        Self {
            shared: Arc::new(Shared {
                cfg,
                modes: ModeMachine::default(),
                ticks: AtomicI64::new(0),
                channel,
                sink,
                failure: Mutex::new(None),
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
    Ok(())
}

/// The control thread's own state.
struct Controller<'a> {
    shared: &'a Shared,
    backend: Box<dyn Backend>,
    trajectory: Trajectory,
    /// `now` of the previous measurement.
    last_now: f64,
    /// The last command written, which the next plan starts from.
    q_cmd_last: Option<Vec<f64>>,
    seq_last: Option<i64>,
}

impl<'a> Controller<'a> {
    fn prime(shared: &'a Shared, mut backend: Box<dyn Backend>) -> Result<Self, BackendError> {
        let state = backend.read_state(f64::INFINITY)?;
        check_state(&state, shared.cfg.safety.n_joints())?;
        Ok(Self {
            trajectory: Trajectory::hold(&state.q, &shared.cfg.trajectory)?,
            last_now: state.now,
            shared,
            backend,
            q_cmd_last: None,
            seq_last: None,
        })
    }

    fn tick(&mut self) -> Result<(), BackendError> {
        let shared = self.shared;
        let cfg = &shared.cfg;
        let tick = shared.ticks.load(Ordering::Relaxed);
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
        check_state(&state, cfg.safety.n_joints())?;
        state.tick = tick;
        let state = Arc::new(state);
        shared.channel.publish_state(Arc::clone(&state));

        let dt = state.now - self.last_now;
        self.last_now = state.now;

        if state.faults != 0 || !state.note.is_empty() {
            let mut detail = format!("{} q_age={:.4}", state.faults, state.q_age);
            if !state.note.is_empty() {
                detail = format!("{detail} ({})", state.note);
            }
            shared.event("read_degraded", detail);
        }

        let mode = self.follow_mode(&state, &mut row)?;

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

        let mut reference = self.trajectory.tick(dt, &cfg.trajectory);
        if reference.is_none() {
            // The segment ran out: coast to a stop and hold there.
            self.trajectory = self.trajectory.brake(&cfg.trajectory);
            reference = self.trajectory.tick(dt, &cfg.trajectory);
        }
        if let Some(reference) = reference {
            self.command(&state, reference.q, &mut row)?;
        }

        row.q_meas.clone_from(&state.q);
        shared.sink.row(row);
        shared.ticks.store(tick + 1, Ordering::Relaxed);
        Ok(())
    }

    /// Replace the trajectory if the mode or a new setpoint asks for it.
    fn follow_mode(
        &mut self,
        state: &ControlState,
        row: &mut ControlRow,
    ) -> Result<ControlMode, BackendError> {
        let cfg = &self.shared.cfg.trajectory;
        let (mode, entered) = self.shared.modes.take();
        if entered {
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
            ControlMode::Normal => self.follow_setpoint(state, row),
            _ => {}
        }
        Ok(mode)
    }

    fn follow_setpoint(&mut self, state: &ControlState, row: &mut ControlRow) {
        let Some(setpoint) = self.shared.channel.setpoint() else {
            return;
        };
        if self.seq_last == Some(setpoint.seq) {
            return;
        }
        self.seq_last = Some(setpoint.seq);
        row.action_age_s = state.now - setpoint.t_created;
        let planned = self.trajectory.update(
            &setpoint.q,
            setpoint.t_obs,
            &state.q,
            self.q_cmd_last.as_deref(),
            &self.shared.cfg.trajectory,
        );
        match planned {
            Ok(t) => self.trajectory = t,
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
        row: &mut ControlRow,
    ) -> Result<(), BackendError> {
        let (q_cmd, limits) = self.shared.cfg.safety.limit(state, &q_ref)?;
        row.target = Some(q_ref);
        row.clamped = limits.clamped;
        row.stale = state.stale();
        if let Some(ws) = &limits.workspace {
            row.ws_scale = ws.scale;
            row.ws_breach_m = ws.breach_m;
            if ws.breached {
                self.breach(ws, row);
                return Ok(());
            }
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
        if modes.latch_estop("workspace breach", Some(latest.clone())) {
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
    let q: [f64; N_POSITIONING] = std::array::from_fn(|i| q.get(i).copied().unwrap_or(0.0));
    fk.tip(&q).into()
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
            self.q = q.to_vec();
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

    fn start(fail_at: Option<(usize, Failure)>) -> (ControlLoop, Arc<Channel>, Arc<Log>) {
        let (channel, log) = (Arc::new(Channel::default()), Arc::new(Log::default()));
        let v_max = vec![1.5; 6];
        let cfg = LoopConfig {
            period: Duration::from_millis(2),
            budget_s: f64::INFINITY,
            trajectory: TrajectoryConfig::new(v_max.clone(), vec![6.0; 6], 0.1),
            safety: SafetyLimiter::new(vec![-2.0; 6], vec![2.0; 6], v_max, 0.1, None).unwrap(),
            fk: None,
        };
        let control = ControlLoop::new(cfg, Arc::clone(&channel), log.clone());
        let q = vec![0.0; 6];
        let backend = Echo {
            q,
            reads: 0,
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
}
