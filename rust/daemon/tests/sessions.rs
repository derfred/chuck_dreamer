//! Sessions and what ends them, against an arm whose failures are staged.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::sleep;
use std::time::{Duration, Instant};

use chuck_rt_core::clock;
use chuck_rt_core::control::{Backend, BackendError};
use chuck_rt_core::state::ControlState;
use chuck_rt_core::telemetry::{ControlRow, Event, Sink};
use chuckd::camera::Cameras;
use chuckd::config::Config;
use chuckd::protocol::{
    Act, ActResult, ActionSpace, Code, Estop, Fault, Hello, Images, Observation, Observe,
    Recording, Refusal, Release, Reply, Request, SessionEnd, SessionStart, SessionStarted, Status,
};
use chuckd::recording::Recorder;
use chuckd::session::{Client, Daemon};

const CONFIG: &str = include_str!("../../../configs/daemon/fake.toml");
const HOME: [f64; 6] = [0.0, -0.5, 0.8, 0.8, 0.0, 0.3];

/// Lands on every command, unless somebody moves it or pulls the plug.
#[derive(Clone)]
struct Arm {
    q: Arc<Mutex<Vec<f64>>>,
    unplugged: Arc<AtomicBool>,
    /// Ignores commands.
    jammed: Arc<AtomicBool>,
}

impl Backend for Arm {
    fn read_state(&mut self, _: f64) -> Result<ControlState, BackendError> {
        if self.unplugged.load(Ordering::Relaxed) {
            return Err("cable unplugged".into());
        }
        let q = self.q.lock().unwrap().clone();
        Ok(ControlState::at(clock::monotonic(), q))
    }
    fn write_positions(&mut self, q: &[f64]) -> Result<(), BackendError> {
        if !self.jammed.load(Ordering::Relaxed) {
            *self.q.lock().unwrap() = q.to_vec();
        }
        Ok(())
    }
    fn set_limp(&mut self, _: bool) -> Result<(), BackendError> {
        Ok(())
    }
}

struct Quiet;
impl Sink for Quiet {
    fn row(&self, r: ControlRow) {
        if r.dt > 0.03 {
            eprintln!("{:.3} tick {} dt {:.4}", clock::monotonic(), r.tick, r.dt);
        }
    }
    fn event(&self, e: Event) {
        eprintln!("{:.3} {e:?}", clock::monotonic());
    }
}

struct Rig {
    daemon: Arc<Daemon>,
    arm: Arm,
}

impl Rig {
    fn new() -> Self {
        Self::with(CONFIG)
    }

    fn with(config: &str) -> Self {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/daemon");
        let cfg = Config::parse(config, &dir).unwrap();
        let arm = Arm {
            q: Arc::new(Mutex::new(HOME.into())),
            unplugged: Arc::default(),
            jammed: Arc::default(),
        };
        let recorder = Recorder::new(Arc::new(Quiet), None, BTreeMap::new());
        let daemon = Daemon::start(
            cfg,
            Box::new(arm.clone()),
            None,
            Cameras::new(),
            None,
            recorder,
        )
        .unwrap();
        Self { daemon, arm }
    }

    fn client(&self) -> Policy {
        Policy(Client::new(Arc::clone(&self.daemon)))
    }

    fn pan(&self) -> f64 {
        self.arm.q.lock().unwrap()[0]
    }

    /// Check that the arm stands still.
    #[track_caller]
    fn assert_holds(&self) {
        let at = self.pan();
        sleep(Duration::from_millis(100));
        assert!((self.pan() - at).abs() < 1e-9);
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        assert!(self.daemon.shutdown());
    }
}

struct Policy(Client);

type Case = (fn(&mut SessionStart), Code);

fn start() -> SessionStart {
    SessionStart {
        client: "test".into(),
        profile: Some("unboxed".into()),
        action_space: ActionSpace::Joints,
        policy_rate_hz: 10.0,
        modalities: vec!["joints".into()],
        recording: Recording::default(),
    }
}

impl Policy {
    fn ask(&mut self, r: Request) -> Result<Reply, Fault> {
        self.0.handle(r)
    }

    fn refused(&mut self, r: Request) -> Code {
        self.ask(r).unwrap_err().code
    }

    fn start(&mut self, r: SessionStart) -> SessionStarted {
        match self.ask(Request::SessionStart(r)) {
            Ok(Reply::SessionStart(s)) => s,
            other => panic!("{other:?}"),
        }
    }

    fn observe(&mut self) -> Observation {
        match self.ask(Request::Observe(Observe {
            modalities: None,
            images: Images::Raw,
        })) {
            Ok(Reply::Observe(o)) => o,
            other => panic!("{other:?}"),
        }
    }

    fn try_act(&mut self, obs: u64, pan: f64) -> Result<ActResult, Fault> {
        match self.ask(act(obs, pan)) {
            Ok(Reply::Act(a)) => Ok(a),
            Ok(other) => panic!("{other:?}"),
            Err(e) => Err(e),
        }
    }

    /// Head for `pan` on a new observation.
    fn step(&mut self, pan: f64) {
        let obs = self.observe().obs.unwrap();
        assert!(self.try_act(obs, pan).unwrap().accepted);
    }

    fn status(&mut self, r: Request) -> Status {
        match self.ask(r) {
            Ok(Reply::Status(s)) => *s,
            other => panic!("{other:?}"),
        }
    }
}

fn act(obs: u64, pan: f64) -> Request {
    let mut q = HOME.to_vec();
    q[0] = pan;
    Request::Act(Act {
        obs,
        q: Some(q),
        pos: None,
        quat: None,
        jaw: None,
    })
}

fn estop() -> Request {
    Request::Estop(Estop {
        reason: Some("button".into()),
    })
}

fn release(estop: u64) -> Request {
    Request::Release(Release { estop })
}

fn end(force: bool) -> Request {
    Request::SessionEnd(SessionEnd { force })
}

#[track_caller]
fn wait_until(done: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !done() {
        assert!(Instant::now() < deadline, "timed out");
        sleep(Duration::from_millis(2));
    }
}

fn refusal(r: ActResult) -> Refusal {
    assert!(!r.accepted);
    r.reason.unwrap()
}

#[test]
fn only_a_session_moves_the_arm_and_only_one_client_has_it() {
    let rig = Rig::new();
    let (mut a, mut b) = (rig.client(), rig.client());
    assert_eq!(b.refused(act(1, 1.0)), Code::NoSession);
    assert_eq!(b.status(Request::Status).mode, "braked");

    let started = a.start(start());
    assert_eq!((started.q, started.home), (HOME.into(), HOME.into()));
    assert_eq!(b.refused(Request::SessionStart(start())), Code::Busy);
    assert_eq!(a.refused(Request::SessionStart(start())), Code::Busy);
    let seen = b.observe();
    assert_eq!((seen.obs, seen.session), (None, Some(started.session)));
    assert!(seen.data.contains_key("tip/arm"), "an onlooker sees all");
    let obs = a.observe();
    assert!(!obs.data.contains_key("tip/arm"), "not asked for");
    assert_eq!(b.refused(act(obs.obs.unwrap(), 1.0)), Code::NotHolder);
    assert_eq!(b.refused(end(false)), Code::NotHolder);

    a.step(0.5);
    wait_until(|| rig.pan() > 0.02);
    a.ask(end(false)).unwrap();
    rig.assert_holds();
    assert!(rig.pan() < 0.5);
    assert_eq!(a.refused(act(1, 1.0)), Code::SessionEnded);
    b.start(start());
}

#[test]
fn a_session_that_cannot_work_does_not_start() {
    let unboxed = CONFIG.replace("default = \"careful\"", "default = \"unboxed\"");
    let rig = Rig::with(&unboxed);
    let mut c = rig.client();
    let cases: [Case; 8] = [
        (|s| s.profile = Some("x".into()), Code::UnknownProfile),
        (
            |s| s.modalities.push("camera/front".into()),
            Code::ModalityUnavailable,
        ),
        (
            |s| s.action_space = ActionSpace::CartesianTable,
            Code::ActionSpaceUnavailable,
        ),
        (|s| s.recording.enabled = true, Code::RecordingUnavailable),
        (|s| s.policy_rate_hz = 0.0, Code::BadRequest),
        (|s| s.policy_rate_hz = f64::NAN, Code::BadRequest),
        (|s| s.policy_rate_hz = 51.0, Code::BadRequest),
        // Slower than the policy timeout.
        (|s| s.policy_rate_hz = 1.0, Code::BadRequest),
    ];
    for (i, (spoil, code)) in cases.into_iter().enumerate() {
        let mut s = start();
        spoil(&mut s);
        assert_eq!(c.refused(Request::SessionStart(s)), code, "case {i}");
    }
    let hello = Request::Hello(Hello {
        protocol: 2,
        token: None,
    });
    assert_eq!(c.refused(hello), Code::ProtocolMismatch);

    // Where the box of `careful` does not reach.
    rig.arm.jammed.store(true, Ordering::Relaxed);
    rig.arm.q.lock().unwrap()[0] = 1.5;
    sleep(Duration::from_millis(50));
    let mut boxed = start();
    boxed.profile = Some("careful".into());
    assert_eq!(
        c.refused(Request::SessionStart(boxed)),
        Code::OutsideWorkspace
    );
    assert_eq!(c.status(Request::Status).profile, "unboxed");
}

#[test]
fn invalid_actions_are_errors_and_the_session_goes_on() {
    let rig = Rig::new();
    let mut c = rig.client();
    c.start(start());
    let obs = c.observe().obs.unwrap();
    assert_eq!(c.refused(act(obs, f64::NAN)), Code::InvalidAction);
    assert_eq!(c.refused(act(obs + 1, 0.1)), Code::InvalidAction);
    let action = |q, jaw| {
        Request::Act(Act {
            obs,
            q,
            pos: None,
            quat: None,
            jaw,
        })
    };
    assert_eq!(
        c.refused(action(Some(vec![0.0; 5]), None)),
        Code::InvalidAction
    );
    assert_eq!(c.refused(action(None, None)), Code::InvalidAction);
    let both = action(Some(HOME.into()), Some(0.1));
    assert_eq!(c.refused(both), Code::InvalidAction);
    assert!(c.try_act(obs, 0.1).unwrap().accepted);
}

#[test]
fn an_action_answers_one_recent_observation() {
    let rig = Rig::new();
    let mut c = rig.client();
    c.start(start());
    let (old, new) = (c.observe().obs.unwrap(), c.observe().obs.unwrap());
    assert!(c.try_act(new, 0.1).unwrap().accepted);
    for obs in [new, old] {
        let r = c.try_act(obs, 0.1).unwrap();
        assert_eq!(refusal(r), Refusal::StaleObservation);
    }
    let slow = c.observe().obs.unwrap();
    sleep(Duration::from_millis(550));
    let r = c.try_act(slow, 0.1).unwrap();
    assert_eq!(refusal(r), Refusal::StaleObservation);
}

#[test]
fn a_silent_policy_stops_the_arm_but_keeps_its_session() {
    let rig = Rig::new();
    let mut c = rig.client();
    c.start(start());
    c.step(1.9);
    wait_until(|| rig.pan() > 0.1);
    wait_until(|| rig.daemon_faults().contains(&"POLICY_TIMEOUT"));
    sleep(Duration::from_millis(150));
    rig.assert_holds();
    let held = rig.pan();
    assert!(held < 1.5, "{held}");
    c.step(1.9);
    wait_until(|| !rig.daemon_faults().contains(&"POLICY_TIMEOUT"));
    wait_until(|| rig.pan() > held + 1e-4);
}

impl Rig {
    fn daemon_faults(&self) -> Vec<&'static str> {
        self.client().status(Request::Status).faults
    }
}

#[test]
fn a_pause_stops_the_arm_and_the_sessions_time() {
    let rig = Rig::new();
    let (mut c, mut operator) = (rig.client(), rig.client());
    assert_eq!(operator.refused(Request::Pause), Code::NoSession);
    c.start(start());
    assert_eq!(operator.refused(Request::Resume), Code::NotPaused);
    c.step(1.0);
    wait_until(|| rig.pan() > 0.02);
    let before = c.observe();
    assert!(operator.status(Request::Pause).paused);
    assert!(operator.status(Request::Pause).paused, "twice is fine");
    let r = c.try_act(before.obs.unwrap(), 1.0).unwrap();
    assert_eq!(refusal(r), Refusal::Paused);
    sleep(Duration::from_millis(200));
    rig.assert_holds();
    let during = c.observe();
    assert!(during.paused && during.mode == "braked");
    assert!(during.t.unwrap() - before.t.unwrap() < 0.1);

    assert!(!operator.status(Request::Resume).paused);
    for seen in [before, during] {
        let r = c.try_act(seen.obs.unwrap(), 1.0).unwrap();
        assert_eq!(refusal(r), Refusal::StaleObservation);
    }
    rig.assert_holds();
    let held = rig.pan();
    c.step(1.0);
    wait_until(|| rig.pan() > held + 1e-4);
}

#[test]
fn an_estop_ends_the_session_and_needs_its_own_release() {
    let rig = Rig::new();
    let (mut c, mut operator) = (rig.client(), rig.client());
    assert_eq!(operator.refused(release(1)), Code::NotEstopped);
    c.start(start());
    c.step(1.0);
    wait_until(|| rig.pan() > 0.02);
    let stopped = operator.status(estop());
    assert!(stopped.session.is_none());
    let latch = stopped.estop.unwrap();
    assert_eq!(latch.reason, "button");
    assert_eq!(operator.status(estop()).estop.unwrap().id, latch.id);
    let gone = c.try_act(1, 1.0).unwrap_err();
    assert_eq!(gone.code, Code::SessionEnded);
    assert!(gone.message.contains("button"), "{gone}");
    assert_eq!(c.refused(Request::SessionStart(start())), Code::Estopped);
    assert_eq!(operator.refused(release(latch.id + 1)), Code::WrongEstop);

    let released = operator.status(release(latch.id));
    assert_eq!((released.mode, released.estop), ("braked", None));
    rig.assert_holds();
    c.start(start());
    rig.assert_holds();
    c.step(1.0);
}

#[test]
fn releasing_at_once_does_not_revive_the_motion() {
    let rig = Rig::new();
    let mut c = rig.client();
    for _ in 0..10 {
        c.start(start());
        let from = rig.pan();
        c.step(if from > 0.0 { -1.0 } else { 1.0 });
        wait_until(|| (rig.pan() - from).abs() > 0.02);
        let id = c.status(estop()).estop.unwrap().id;
        c.status(release(id));
        rig.assert_holds();
    }
}

#[test]
fn a_breach_stops_the_arm_until_it_is_back_in_the_box() {
    let rig = Rig::new();
    let mut c = rig.client();
    let mut boxed = start();
    boxed.profile = None;
    assert_eq!(c.start(boxed.clone()).profile, "careful");
    rig.arm.q.lock().unwrap()[0] = 1.5;
    wait_until(|| rig.client().status(Request::Status).session.is_none());
    let latch = c.status(Request::Status).estop.unwrap();
    assert_eq!(latch.reason, "workspace breach");
    assert!(latch.breach.unwrap().outside_by_m > 0.0);

    // Still outside: it stops again, as a new e-stop.
    let again = c.status(release(latch.id)).estop.unwrap();
    assert_eq!(again.id, latch.id + 1);
    rig.arm.q.lock().unwrap()[0] = 0.0;
    sleep(Duration::from_millis(50));
    assert_eq!(c.status(release(again.id)).estop, None);
    c.start(boxed);
}

#[test]
fn a_dead_control_loop_cannot_be_released() {
    let rig = Rig::new();
    let mut c = rig.client();
    c.start(start());
    rig.arm.unplugged.store(true, Ordering::Relaxed);
    wait_until(|| rig.client().status(Request::Status).failure.is_some());
    let status = c.status(Request::Status);
    assert!(status.session.is_none() && status.mode == "estop");
    let id = status.estop.unwrap().id;
    assert_eq!(c.refused(release(id)), Code::ControlFailed);
    assert_eq!(
        c.refused(Request::SessionStart(start())),
        Code::ControlFailed
    );
}

#[test]
fn losing_the_client_ends_its_session() {
    let rig = Rig::new();
    let (mut c, bystander) = (rig.client(), rig.client());
    let id = c.start(start()).session;
    c.step(1.0);
    wait_until(|| rig.pan() > 0.02);
    drop(bystander);
    assert!(rig.client().status(Request::Status).session.is_some());
    drop(c);
    let last = rig.client().status(Request::Status).last_session.unwrap();
    assert_eq!(last.id, id);
    assert!(last.reason.contains("lost"));
    sleep(Duration::from_millis(150));
    rig.assert_holds();
}

#[test]
fn a_session_ends_when_its_client_falls_silent_or_an_operator_says_so() {
    let quick = CONFIG.replace("idle_timeout_s = 30.0", "idle_timeout_s = 0.3");
    let rig = Rig::with(&quick);
    let (mut c, mut operator) = (rig.client(), rig.client());
    c.start(start());
    for _ in 0..5 {
        sleep(Duration::from_millis(100));
        c.observe();
    }
    sleep(Duration::from_millis(400));
    let e = c.try_act(1, 0.1).unwrap_err();
    assert!(e.message.contains("silent"), "{e}");

    c.start(start());
    operator.ask(end(true)).unwrap();
    let e = c.try_act(1, 0.1).unwrap_err();
    assert!(e.message.contains("operator"), "{e}");
    assert_eq!(operator.refused(end(true)), Code::NoSession);
}

#[test]
fn a_shutdown_ends_the_session_and_admits_no_other() {
    let rig = Rig::new();
    let mut c = rig.client();
    c.start(start());
    assert!(rig.daemon.shutdown());
    let last = c.status(Request::Status).last_session.unwrap();
    assert!(last.reason.contains("shutting down"));
    assert_eq!(
        c.refused(Request::SessionStart(start())),
        Code::ShuttingDown
    );
}
