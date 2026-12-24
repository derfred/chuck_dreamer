//! The latest value of every sensor the daemon reads, and the threads that
//! read them.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use chuck_rt_core::clock;
use chuck_rt_core::feetech::{Feetech, ServoBus};
use chuck_rt_core::state::faults;
use serde_json::json;

use crate::Error;
use crate::backends::{Provider, open_leader};
use crate::camera;
use crate::config::{Backend, Config, seconds};
use crate::wire::{Array, Arrays};

const LEADER_PERIOD: Duration = Duration::from_millis(20);
/// Rendering may be slow, and nothing but the image waits for it.
const PROVIDER_SENSOR_TIMEOUT: Duration = Duration::from_secs(10);
const PROVIDER_STALE_S: f64 = 2.0;

struct Frame {
    array: Array,
    t: f64,
    stale_after_s: f64,
}

#[derive(Debug, Clone)]
pub struct Leader {
    pub q: Vec<f64>,
    /// When `q` was measured.
    pub t: f64,
    /// Whether the last read succeeded; `q` is older if not.
    pub ok: bool,
}

#[derive(Default)]
pub struct Sensors {
    frames: Mutex<BTreeMap<String, Frame>>,
    leader: Mutex<Option<Leader>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Sensors {
    pub fn put(&self, modality: &str, array: Array, stale_after_s: f64) {
        let frame = Frame {
            array,
            t: clock::monotonic(),
            stale_after_s,
        };
        lock(&self.frames).insert(modality.to_owned(), frame);
    }

    /// Every current frame with its age. A sensor that stopped delivering
    /// shows up as a gap, not as a frozen image.
    pub fn frames(&self) -> (Arrays, BTreeMap<String, f64>) {
        let now = clock::monotonic();
        lock(&self.frames)
            .iter()
            .filter(|(_, f)| now - f.t <= f.stale_after_s)
            .map(|(name, f)| ((name.clone(), f.array.clone()), (name.clone(), now - f.t)))
            .unzip()
    }

    pub fn leader(&self) -> Option<Leader> {
        lock(&self.leader).clone()
    }

    /// Open what `cfg` names and keep reading it. An absent device is an error
    /// now; one that fails later is retried.
    pub fn start(self: &Arc<Self>, cfg: &Config) -> Result<(), Error> {
        for cam in &cfg.cameras {
            camera::start(cam.clone(), Arc::clone(self))?;
        }
        if let Some(arm) = &cfg.leader {
            let mut driver = open_leader(arm).map_err(|e| format!("the leader arm: {e}"))?;
            self.read_leader(&mut driver);
            if self.leader().is_none() {
                return Err("the leader arm does not answer".into());
            }
            let this = Arc::clone(self);
            spawn("leader", move || {
                paced(LEADER_PERIOD, || this.read_leader(&mut driver))
            })?;
        }
        if let (Backend::Provider { socket }, Some(hz)) = (&cfg.backend, cfg.provider_sensor_hz) {
            let period = seconds("the provider's sensor period", 1.0 / hz)?;
            // A connection of its own: the control loop never waits for a render.
            let mut provider = Provider::connect(socket)?.patient(PROVIDER_SENSOR_TIMEOUT)?;
            let this = Arc::clone(self);
            spawn("provider-sensors", move || {
                loop {
                    let next = Instant::now() + period;
                    match provider.ask(json!({"op": "sensors"})) {
                        Ok(m) => m
                            .arrays
                            .into_iter()
                            .for_each(|(name, a)| this.put(&name, a, PROVIDER_STALE_S)),
                        Err(e) => {
                            eprintln!("chuckd: no more sensors: {e}");
                            return;
                        }
                    }
                    thread::sleep(next.saturating_duration_since(Instant::now()));
                }
            })?;
        }
        Ok(())
    }

    fn read_leader<B: ServoBus>(&self, driver: &mut Feetech<B>) {
        let state = driver.read_state(f64::INFINITY).ok();
        let mut leader = lock(&self.leader);
        match state {
            Some(s) => {
                *leader = Some(Leader {
                    t: s.now - s.q_age,
                    ok: s.faults & (faults::BUS_ERROR | faults::READ_STARVED) == 0,
                    q: s.q,
                });
            }
            None => {
                if let Some(l) = leader.as_mut() {
                    l.ok = false;
                }
            }
        }
    }
}

fn paced(period: Duration, mut body: impl FnMut()) {
    loop {
        let next = Instant::now() + period;
        body();
        thread::sleep(next.saturating_duration_since(Instant::now()));
    }
}

pub fn spawn(name: &str, body: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
    thread::Builder::new()
        .name(name.into())
        .spawn(body)
        .map(drop)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stale_frame_is_a_gap() {
        let s = Sensors::default();
        let array = Array {
            dtype: "|u1".into(),
            shape: vec![1],
            data: Arc::new(vec![1]),
        };
        s.put("image", array.clone(), 60.0);
        s.put("old", array, -1.0);
        let (frames, ages) = s.frames();
        assert_eq!(frames.keys().collect::<Vec<_>>(), ["image"]);
        assert!(ages["image"] >= 0.0 && ages.len() == 1);
    }
}
