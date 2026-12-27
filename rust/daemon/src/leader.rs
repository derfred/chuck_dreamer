//! The leader arm: limp, moved by a person, and offered as a modality.
//!
//! A thread of its own reads it, so that nothing it does can delay the arm that
//! follows. If it is lost, it is opened again until it is back, and in the
//! meantime its last pose soon counts for nothing: the arm must not go on after
//! a leader that nobody can see any more.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::thread;
use std::time::{Duration, Instant};

use chuck_rt_core::clock;
use chuck_rt_core::serial::SerialBus;

use crate::config::{self, Arm, Error, JOINTS};
use crate::protocol::{Array, Dtype, Modality, Sample, Sent, SourceStatus};

pub const MODALITY: &str = "leader";

/// Without an answer for this long it is opened again.
const LOST_AFTER: Duration = Duration::from_secs(1);
const REOPEN_AFTER: Duration = Duration::from_millis(500);

pub struct Leader {
    cfg: config::Leader,
    /// For its joints and the range of its jaw, onto which the leader's goes.
    follower: Arm,
    latest: Mutex<Latest>,
}

#[derive(Default)]
struct Latest {
    /// When, on `clock::monotonic`, and rad.
    pose: Option<(f64, Vec<f64>)>,
    /// What has gone wrong since.
    trouble: Option<String>,
}

/// Open the leader, if there is one, and read it from here on.
pub fn open(cfg: &config::Config) -> Result<Option<Arc<Leader>>, Error> {
    let Some(of) = &cfg.leader else {
        return Ok(None);
    };
    let leader = Arc::new(Leader {
        cfg: of.clone(),
        follower: cfg.arm.clone(),
        latest: Mutex::default(),
    });
    let mut bus = (leader.connect()).map_err(|e| format!("leader, {}: {e}", of.port))?;
    leader.put(bus.positions()?);
    let weak = Arc::downgrade(&leader);
    thread::Builder::new()
        .name("leader".into())
        .spawn(move || run(&weak, bus))?;
    Ok(Some(leader))
}

impl Leader {
    fn connect(&self) -> Result<SerialBus, Error> {
        let cfg = &self.cfg;
        let (calibration, homing) = config::calibration(&cfg.calibration, &self.follower)?;
        let timeout = Duration::try_from_secs_f64(cfg.timeout_s)?;
        let mut bus = SerialBus::open(&cfg.port, cfg.baudrate, timeout, calibration)?;
        bus.check_calibration(&homing)?;
        bus.configure_leader()?;
        Ok(bus)
    }

    fn latest(&self) -> MutexGuard<'_, Latest> {
        self.latest.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn put(&self, q: Vec<f64>) {
        let mut latest = self.latest();
        if latest.trouble.take().is_some() {
            eprintln!("chuckd: the leader answers again");
        }
        latest.pose = Some((clock::monotonic(), q));
    }

    fn failed(&self, why: String) {
        let mut latest = self.latest();
        if latest.trouble.is_none() {
            eprintln!("chuckd: leader, {}: {why}", self.cfg.port);
        }
        latest.trouble = Some(why);
    }

    pub fn modality(&self) -> Modality {
        Modality {
            dtype: Dtype::F64,
            shape: vec![JOINTS.len()],
            unit: "rad",
            frame: None,
            rate_hz: self.cfg.rate_hz,
            description: "joint positions of the leader arm, in the order of arm.joints".into(),
            trouble: self.trouble(clock::monotonic()),
        }
    }

    /// Its pose, unless that is too old to pass for the present.
    pub fn sample(&self, now: f64) -> Option<Sample> {
        let latest = self.latest();
        let (at, q) = latest.pose.as_ref()?;
        let age_s = (now - at).max(0.0);
        (age_s <= self.cfg.stale_after_s).then(|| Sample {
            age_s,
            value: Sent::Array(Arc::new(Array::vector(q))),
        })
    }

    /// Why there is no pose, if there is none.
    pub fn trouble(&self, now: f64) -> Option<String> {
        if self.sample(now).is_some() {
            return None;
        }
        let trouble = self.latest().trouble.clone();
        Some(trouble.unwrap_or_else(|| "its last pose is too old".into()))
    }

    pub fn status(&self) -> SourceStatus {
        let latest = self.latest();
        let now = clock::monotonic();
        SourceStatus {
            age_s: latest.pose.as_ref().map(|(at, _)| (now - at).max(0.0)),
            trouble: latest.trouble.clone(),
        }
    }
}

/// Read the leader for as long as somebody has it.
fn run(leader: &Weak<Leader>, bus: SerialBus) {
    if let Some(leader) = leader.upgrade() {
        let period = Duration::from_secs_f64(1.0 / leader.cfg.rate_hz);
        if let Err(e) = chuck_realtime::wake_in_time(period) {
            eprintln!("chuckd: leader: {e}");
        }
    }
    let mut bus = Some(bus);
    let mut answered = Instant::now();
    loop {
        let begun = Instant::now();
        let Some(leader) = leader.upgrade() else {
            return;
        };
        let mut pause = Duration::from_secs_f64(1.0 / leader.cfg.rate_hz);
        let read = match &mut bus {
            Some(open) => open.positions().map_err(|e| e.to_string()),
            None => (leader.connect())
                .and_then(|mut open| {
                    let q = open.positions()?;
                    bus = Some(open);
                    Ok(q)
                })
                .map_err(|e| e.to_string()),
        };
        match read {
            Ok(q) => {
                answered = Instant::now();
                leader.put(q);
            }
            Err(e) => {
                leader.failed(e);
                if answered.elapsed() > LOST_AFTER {
                    // Closed before it is opened again.
                    bus = None;
                    pause = REOPEN_AFTER;
                }
            }
        }
        drop(leader);
        thread::sleep(pause.saturating_sub(begun.elapsed()));
    }
}
