//! The daemon's state and the operations clients have on it.
//!
//! One request, one reply; `op` names the operation, and a reply with `error`
//! means it did not happen. One client at a time holds *control* and may send
//! setpoints. Anyone may observe or stop the arm. Losing the controlling
//! connection, for whatever reason, brakes the arm and leaves it holding.
//!
//! Times cross the socket as ages, so the two clocks need not agree.

use std::io::BufReader;
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use chuck_rt_core::channel::{Channel, Setpoint};
use chuck_rt_core::clock;
use chuck_rt_core::control::ControlLoop;
use chuck_rt_core::fk::{ArmFk, TipModel};
use chuck_rt_core::mode::ControlMode;
use chuck_rt_core::state::faults;
use chuck_rt_core::telemetry::{Event, Sink};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::config::Config;
use crate::hub::Hub;
use crate::sensors::{Sensors, spawn};
use crate::wire::{Arrays, Message};

pub const PROTOCOL: u32 = 1;
/// Longest wait for a coast-down.
const SETTLE: Duration = Duration::from_secs(2);
const RECORDS_WAIT: Duration = Duration::from_millis(500);

pub struct Daemon {
    pub cfg: Config,
    pub control: ControlLoop,
    pub channel: Arc<Channel>,
    pub hub: Arc<Hub>,
    pub sensors: Arc<Sensors>,
    pub fk: ArmFk,
    pub sessions: Mutex<Sessions>,
    pub connections: AtomicU64,
}

#[derive(Default)]
pub struct Sessions {
    holder: Option<Session>,
    last_id: u64,
    /// Never repeats over the daemon's life, unlike a policy's own count.
    seq: i64,
    closing: bool,
}

struct Session {
    id: u64,
    connection: u64,
    client: String,
    since: f64,
    recorded: bool,
}

fn text(m: &Message, key: &str) -> Option<String> {
    m.header.get(key)?.as_str().map(str::to_owned)
}

fn field<T: DeserializeOwned>(m: &Message, key: &str) -> Result<T, String> {
    let value = m.header.get(key).cloned().unwrap_or_default();
    serde_json::from_value(value).map_err(|e| format!("{key}: {e}"))
}

/// An age from a client: not negative, whatever its arithmetic did.
fn age(m: &Message) -> Result<f64, String> {
    field::<f64>(m, "age").map(|a| a.max(0.0))
}

impl Daemon {
    fn sessions(&self) -> MutexGuard<'_, Sessions> {
        self.sessions.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Accept clients until the process ends.
    pub fn listen(self: &Arc<Self>, listener: UnixListener) -> std::io::Result<()> {
        let daemon = Arc::clone(self);
        spawn("clients", move || {
            for stream in listener.incoming() {
                let served = stream.and_then(|s| {
                    let mut client = Client {
                        daemon: Arc::clone(&daemon),
                        id: daemon.connections.fetch_add(1, Ordering::Relaxed),
                        frames: Arrays::new(),
                    };
                    spawn("client", move || client.serve(&s))
                });
                if let Err(e) = served {
                    eprintln!("chuckd: cannot serve a client: {e}");
                    thread::sleep(Duration::from_millis(100));
                }
            }
        })
    }

    /// The body of `GET /state`.
    pub fn state(&self) -> Value {
        let (mode, latch) = self.control.modes().snapshot();
        let faults = self.channel.state().map_or(0, |s| s.faults);
        let breach = latch.and_then(|l| l.payload).map(|b| {
            json!({
                "ee_pos": b.ee_pos, "outside_by_m": b.outside_by_m,
                "tick": b.tick, "t_wall": b.t_wall,
            })
        });
        json!({
            "state": match mode {
                ControlMode::Normal => "active",
                ControlMode::Braking | ControlMode::Braked => "paused",
                ControlMode::Estop => "stopped",
            },
            "arm": {
                "mode": mode.as_str(), "faults": fault_names(faults),
                "breach": breach, "ticks": self.control.ticks(),
            },
        })
    }

    fn status(&self) -> Value {
        let mut status = self.state();
        let (_, latch) = self.control.modes().snapshot();
        status["reason"] = latch.map(|l| l.reason).into();
        status["failure"] = self.control.failure().into();
        status["holder"] = self.sessions().holder.as_ref().map_or(Value::Null, |s| {
            let held_s = clock::monotonic() - s.since;
            json!({"session": s.id, "client": s.client, "held_s": held_s})
        });
        status
    }

    fn acquire(&self, connection: u64, m: &Message) -> Result<Message, String> {
        let recorded = field::<Option<bool>>(m, "record")?.unwrap_or(false);
        let deadline = Instant::now() + SETTLE;
        loop {
            let mut sessions = self.sessions();
            if sessions.closing {
                return Err("the daemon is ending".into());
            }
            if let Some(s) = &sessions.holder {
                return Err(format!("{} holds control (session {})", s.client, s.id));
            }
            if let Some(e) = self.control.failure() {
                return Err(format!("the control loop has failed: {e}"));
            }
            match self.control.modes().snapshot() {
                (ControlMode::Estop, latch) => {
                    let why = latch.map_or_else(String::new, |l| l.reason);
                    return Err(format!(
                        "the arm is e-stopped ({why}); an operator has to release it"
                    ));
                }
                (ControlMode::Braking, _) if Instant::now() < deadline => {
                    drop(sessions);
                    thread::sleep(Duration::from_millis(5));
                    continue;
                }
                _ => {}
            }
            self.channel.clear_setpoint();
            self.control.modes().release().map_err(|e| e.to_string())?;
            sessions.last_id += 1;
            let id = sessions.last_id;
            if recorded {
                self.hub.begin(id);
            }
            sessions.holder = Some(Session {
                id,
                connection,
                client: text(m, "client").unwrap_or_else(|| "a client".into()),
                since: clock::monotonic(),
                recorded,
            });
            return Ok(Message::new(json!({"session": id})));
        }
    }

    /// End the session `whose` matches: brake, and keep holding. Returns
    /// whether there was one.
    fn end(&self, whose: impl FnOnce(&Session) -> bool) -> bool {
        let session = {
            let mut sessions = self.sessions();
            let Some(session) = sessions.holder.take_if(|s| whose(s)) else {
                return false;
            };
            self.channel.clear_setpoint();
            self.control.modes().request_brake();
            session
        };
        self.settle();
        if session.recorded {
            self.hub.end(session.id);
        }
        true
    }

    /// Wait for a coast-down to finish, and to be reported.
    fn settle(&self) {
        let deadline = Instant::now() + SETTLE;
        let wait_while = |pending: &dyn Fn() -> bool| {
            while pending() && self.control.running() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(2));
            }
        };
        wait_while(&|| self.control.modes().mode() == ControlMode::Braking);
        // The loop announces a new mode on the tick after it changed.
        let ticks = self.control.ticks();
        wait_while(&|| self.control.ticks() < ticks + 2);
    }

    /// Bring the arm to rest and stop the loop. No session starts after this.
    pub fn shutdown(&self, before_stop: impl FnOnce()) -> bool {
        self.sessions().closing = true;
        if !self.end(|_| true) {
            self.control.modes().request_brake();
            self.settle();
        }
        before_stop();
        self.control.stop(Duration::from_secs(5))
    }

    fn act(&self, connection: u64, m: &Message) -> Result<Message, String> {
        let q: Vec<f64> = field(m, "q")?;
        let t_obs: f64 = field(m, "t_obs")?;
        let t_created = clock::monotonic() - age(m)?;
        let n = self.cfg.home.len();
        if q.len() != n {
            return Err(format!("the action has {} joints, the arm {n}", q.len()));
        }
        let mut sessions = self.sessions();
        if sessions.holder.as_ref().map(|s| s.connection) != Some(connection) {
            return Err("this connection does not hold control".into());
        }
        sessions.seq += 1;
        let seq = sessions.seq;
        self.channel.publish(Setpoint {
            q,
            seq,
            t_obs,
            t_created,
        });
        let mode = self.control.modes().mode().as_str();
        Ok(Message::new(json!({"mode": mode, "seq": seq})))
    }

    fn estop(&self, m: &Message) -> Message {
        let reason = text(m, "reason").unwrap_or_else(|| "requested".into());
        if self.control.modes().latch_estop(&reason, None) {
            let detail = format!("{reason}; holding, release() required");
            self.hub
                .event(Event::now("estop", self.control.ticks(), detail));
        }
        Message::new(self.status())
    }

    fn release(&self, connection: u64) -> Result<Message, String> {
        {
            let sessions = self.sessions();
            if sessions.holder.as_ref().map(|s| s.connection) == Some(connection) {
                return Err("the client in control may not release an e-stop".into());
            }
            if let Some(e) = self.control.failure() {
                return Err(format!(
                    "the control loop has failed and cannot resume; restart the daemon: {e}"
                ));
            }
            if self.control.modes().mode() == ControlMode::Estop {
                self.channel.clear_setpoint();
                self.control.modes().release().map_err(|e| e.to_string())?;
            }
        }
        Ok(Message::new(self.status()))
    }

    fn hello(&self) -> Message {
        let c = &self.cfg.control;
        Message::new(json!({
            "protocol": PROTOCOL, "home": self.cfg.home, "lower": c.lower, "upper": c.upper,
            "policy_rate_hz": c.policy_rate_hz, "rate_hz": c.rate_hz,
            "boxed": c.workspace.is_some(), "modalities": self.cfg.modalities,
        }))
    }

    /// The arm and every sensor, as of now.
    fn observe(&self) -> Message {
        let now = clock::monotonic();
        let control = self.channel.state().map(|s| {
            let q = std::array::from_fn(|i| s.q.get(i).copied().unwrap_or(0.0));
            let tip: [f64; 3] = self.fk.tip(&q).into();
            json!({
                "age": now - s.now, "q": s.q, "q_age": s.q_age, "qd": s.qd, "load": s.load,
                "volt": s.volt, "temp": s.temp, "curr": s.curr, "slow_age": s.slow_age,
                "read_s": s.read_s, "faults": s.faults, "tick": s.tick, "tip": tip,
            })
        });
        let leader = self
            .sensors
            .leader()
            .map(|l| json!({"q": l.q, "age": now - l.t, "ok": l.ok}));
        let (arrays, ages) = self.sensors.frames();
        let mode = self.control.modes().mode().as_str();
        let header = json!({"mode": mode, "control": control, "leader": leader, "ages": ages});
        Message {
            arrays,
            ..Message::new(header)
        }
    }
}

fn fault_names(bits: u32) -> Vec<&'static str> {
    [
        (faults::STALE_Q, "STALE_Q"),
        (faults::READ_STARVED, "READ_STARVED"),
        (faults::BUS_ERROR, "BUS_ERROR"),
        (faults::SLOW_DEFERRED, "SLOW_DEFERRED"),
        (faults::OVER_TEMP, "OVER_TEMP"),
        (faults::OVER_LOAD, "OVER_LOAD"),
        (faults::UNDER_VOLT, "UNDER_VOLT"),
    ]
    .into_iter()
    .filter(|(bit, _)| bits & bit != 0)
    .map(|(_, name)| name)
    .collect()
}

struct Client {
    daemon: Arc<Daemon>,
    id: u64,
    /// What it last observed, which is what its next log entry is about.
    frames: Arrays,
}

impl Client {
    fn serve(&mut self, stream: &UnixStream) {
        let mut input = BufReader::new(stream);
        // An unreadable message ends the connection: the framing is lost.
        while let Ok(Some(request)) = Message::read(&mut input) {
            let reply = self
                .handle(request)
                .unwrap_or_else(|e| Message::new(json!({"error": e})));
            if reply.write(&mut &*stream).is_err() {
                return;
            }
        }
    }

    fn handle(&mut self, m: Message) -> Result<Message, String> {
        let d = &self.daemon;
        let done = || Message::new(json!({}));
        match text(&m, "op").as_deref() {
            Some("hello") => Ok(d.hello()),
            Some("observe") => {
                let observed = d.observe();
                self.frames.clone_from(&observed.arrays);
                Ok(observed)
            }
            Some("act") => d.act(self.id, &m),
            Some("log") => self.log(m).map(|()| done()),
            Some("acquire") => d.acquire(self.id, &m),
            Some("end") => {
                let force = field::<Option<bool>>(&m, "force")?.unwrap_or(false);
                let ended = d.end(|s| force || s.connection == self.id);
                Ok(Message::new(json!({"ended": ended})))
            }
            Some("estop") => Ok(d.estop(&m)),
            Some("release") => d.release(self.id),
            Some("status") => Ok(Message::new(d.status())),
            Some("records") => d.hub.fetch(field(&m, "session")?, RECORDS_WAIT),
            op => Err(format!("unknown operation {op:?}")),
        }
    }

    /// Add to the recording what the policy did with its last observation.
    fn log(&self, mut m: Message) -> Result<(), String> {
        let d = &self.daemon;
        let t = clock::monotonic() - age(&m)?;
        let sessions = d.sessions();
        let holds = |s: &&Session| s.connection == self.id;
        let Some(session) = sessions.holder.as_ref().filter(holds) else {
            return Err("this connection does not hold control".into());
        };
        if session.recorded {
            if text(&m, "kind").as_deref() == Some("obs") {
                for (name, a) in &self.frames {
                    m.arrays.entry(name.clone()).or_insert_with(|| a.clone());
                }
            }
            m.header.remove("op");
            m.header.remove("age");
            d.hub.client(m, t);
        }
        Ok(())
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        if self.daemon.end(|s| s.connection == self.id) {
            eprintln!("chuckd: the client in control has gone; the arm holds");
        }
    }
}
