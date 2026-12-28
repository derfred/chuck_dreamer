//! Recordings: one Rerun file per session that asks for one.
//!
//! The control loop and the clients hand over what they have and go on; a
//! thread per recording writes it. A recording lasts until the arm is at rest
//! after its session, so that it shows how the session ended whoever ended it.

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use chuck_rt_core::clock;
use chuck_rt_core::telemetry::{ControlRow, Event, Queue, Sink};
use rerun::external::re_types_core::AsComponents;
use rerun::{
    EncodedImage, Image, Points3D, RecordingStream, RecordingStreamBuilder, Scalars, Tensor,
    TensorData, TextDocument, TextLog, TimeCell,
};

use crate::camera::Frame;
use crate::config::Error;
use crate::protocol::{Array, Dtype, Log, Recording as Wanted};

const APPLICATION: &str = "chuck_dreamer";
/// Entries the writer may be behind, more than a minute's.
const MAX_ENTRIES: usize = 10_000;
/// Images it may be behind, since those take memory.
const MAX_IMAGES: usize = 64;
/// Events kept for those who look at the daemon later.
const MAX_RECENT: usize = 30;
/// How long the arm may take to come to rest after its session.
const EPILOGUE: Duration = Duration::from_secs(3);

/// What a policy was told, and when.
pub struct Observed {
    pub id: u64,
    pub t_mono: f64,
    pub vectors: Vec<(String, Arc<Array>)>,
    pub images: Vec<(String, Arc<Frame>)>,
}

pub struct Acted {
    pub obs: u64,
    pub t_mono: f64,
    /// The observation's age.
    pub latency_s: f64,
    /// What it asked for, by name.
    pub target: Vec<(&'static str, Vec<f64>)>,
    /// The joints that brings about, and by how much they miss it.
    pub solved: Option<(Vec<f64>, f64)>,
    /// Why it was refused, if it was.
    pub refused: Option<String>,
}

/// The daemon's TOML file, among the metadata, and where it changes.
pub const CONFIG: &str = "daemon_config";

enum Entry {
    Row(Box<ControlRow>),
    Event(Event),
    Observed(Observed),
    Acted(Acted),
    /// When the observation was made that it is about, and when it came.
    Log(f64, f64, Log),
    Config(f64, String),
    End,
}

/// The telemetry's way to the log and to the recording in progress.
pub struct Recorder {
    log: Arc<dyn Sink>,
    config: Mutex<RecordingConfig>,
    current: Mutex<Option<Arc<Recording>>>,
    writers: Mutex<Vec<JoinHandle<()>>>,
    recent: Mutex<VecDeque<Event>>,
}

struct RecordingConfig {
    dir: Option<PathBuf>,
    /// The daemon's own, for every recording.
    metadata: BTreeMap<String, String>,
}

struct Recording {
    queue: Queue<Entry>,
    images: AtomicUsize,
    /// The session is over.
    ending: AtomicBool,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Recorder {
    /// `dir`: where recordings go; `None` if there are to be none.
    pub fn new(
        log: Arc<dyn Sink>,
        dir: Option<PathBuf>,
        metadata: BTreeMap<String, String>,
    ) -> Self {
        Self {
            log,
            config: Mutex::new(RecordingConfig { dir, metadata }),
            current: Mutex::default(),
            writers: Mutex::default(),
            recent: Mutex::default(),
        }
    }

    /// Record from now on, and return the recording's name.
    pub fn start(&self, wanted: &Wanted, about: BTreeMap<String, String>) -> Result<String, Error> {
        let config = lock(&self.config);
        let dir = (config.dir.as_ref()).ok_or("the daemon's config has no recording.dir")?;
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let (name, path) = unused(dir, &base_name(wanted.prefix.as_deref())?);
        let stream = RecordingStreamBuilder::new(APPLICATION)
            .recording_id(name.clone())
            .default_enabled(true)
            .save(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        // First in the file, so that it is there if the rest is cut short.
        for (key, text) in (wanted.metadata.iter())
            .chain(&config.metadata)
            .chain(&about)
        {
            stream.log_static(format!("metadata/{key}"), &TextDocument::new(text.as_str()))?;
        }
        stream.flush_blocking()?;
        drop(config);

        let recording = Arc::new(Recording {
            queue: Queue::new(MAX_ENTRIES),
            images: AtomicUsize::new(0),
            ending: AtomicBool::new(false),
        });
        let mut writer = Writer {
            stream,
            t0: clock::monotonic(),
            last_images: BTreeMap::new(),
        };
        let source = Arc::clone(&recording);
        let handle = thread::Builder::new()
            .name("recording".into())
            .spawn(move || writer.run(&source, &path))?;
        let mut writers = lock(&self.writers);
        writers.retain(|w| !w.is_finished());
        writers.push(handle);
        if let Some(old) = lock(&self.current).replace(recording) {
            old.queue.push(Entry::End, true);
        }
        Ok(name)
    }

    /// The session is over; the recording goes on until the arm is at rest.
    pub fn end(&self) {
        if let Some(r) = &*lock(&self.current) {
            r.ending.store(true, Ordering::Relaxed);
        }
    }

    /// Finish what has begun. Call it when the control loop has ended.
    pub fn close(&self) {
        if let Some(r) = lock(&self.current).take() {
            r.queue.push(Entry::End, true);
        }
        for writer in lock(&self.writers).drain(..) {
            let _ = writer.join();
        }
    }

    /// The last things that happened, the latest at the end. Not what happens
    /// all the time, or shows in the status.
    pub fn recent(&self) -> Vec<Event> {
        lock(&self.recent).iter().cloned().collect()
    }

    fn push(&self, entry: impl FnOnce() -> Entry) {
        if let Some(r) = &*lock(&self.current) {
            r.queue.push(entry(), false);
        }
    }

    pub fn observed(&self, mut observed: Observed) {
        if let Some(r) = &*lock(&self.current) {
            let n = observed.images.len();
            if r.images.load(Ordering::Relaxed) + n > MAX_IMAGES {
                observed.images.clear();
            }
            (r.images).fetch_add(observed.images.len(), Ordering::Relaxed);
            r.queue.push(Entry::Observed(observed), false);
        }
    }

    pub fn acted(&self, acted: Acted) {
        self.push(|| Entry::Acted(acted));
    }

    /// The daemon has another config from now on, `text`.
    pub fn reconfigure(&self, dir: Option<PathBuf>, text: &str) {
        self.push(|| Entry::Config(clock::monotonic(), text.to_owned()));
        let mut config = lock(&self.config);
        config.dir = dir;
        config.metadata.insert(CONFIG.into(), text.to_owned());
    }

    /// `about`: when the observation was made that it is about.
    pub fn logged(&self, about: f64, log: Log) {
        self.push(|| Entry::Log(about, clock::monotonic(), log));
    }
}

impl Sink for Recorder {
    fn row(&self, row: ControlRow) {
        let mut current = lock(&self.current);
        let Some(r) = &*current else { return };
        let at_rest = matches!(row.mode, "braked" | "estop" | "limp");
        r.queue.push(Entry::Row(Box::new(row)), false);
        if at_rest && r.ending.load(Ordering::Relaxed) {
            r.queue.push(Entry::End, true);
            *current = None;
        }
    }

    fn event(&self, event: Event) {
        if let Some(r) = &*lock(&self.current) {
            r.queue.push(Entry::Event(event.clone()), event.critical());
        }
        if !matches!(
            event.name,
            "mode_change" | "control_overrun" | "read_degraded" | "speed_limited"
        ) {
            let mut recent = lock(&self.recent);
            if recent.len() == MAX_RECENT {
                recent.pop_front();
            }
            recent.push_back(event.clone());
        }
        self.log.event(event);
    }
}

fn base_name(prefix: Option<&str>) -> Result<String, Error> {
    let time = jiff::Zoned::now().strftime("%Y%m%d-%H%M%S");
    let Some(prefix) = prefix.filter(|p| !p.is_empty()) else {
        return Ok(format!("episode-{time}"));
    };
    let plain = |c: char| c.is_ascii_alphanumeric() || "_-.".contains(c);
    if prefix.starts_with('.') || prefix.len() > 100 || !prefix.chars().all(plain) {
        let message = "a recording's prefix has at most 100 letters, digits, _, - and .";
        return Err(message.into());
    }
    Ok(format!("{prefix}-episode-{time}"))
}

/// `base`, or with a number if that is taken.
fn unused(dir: &Path, base: &str) -> (String, PathBuf) {
    let mut name = base.to_owned();
    for n in 1.. {
        let path = dir.join(format!("{name}.rrd"));
        if !path.exists() {
            return (name, path);
        }
        name = format!("{base}-{n}");
    }
    unreachable!("there is always another number")
}

struct Writer {
    stream: RecordingStream,
    t0: f64,
    /// When the last image of each camera was taken, to write each only once.
    last_images: BTreeMap<String, f64>,
}

type Written = rerun::RecordingStreamResult<()>;

impl Writer {
    fn run(&mut self, source: &Recording, path: &Path) {
        eprintln!("chuckd: recording to {}", path.display());
        let mut give_up: Option<Instant> = None;
        let mut trouble = None;
        loop {
            // In case the control loop no longer tells when the arm is at rest.
            if source.ending.load(Ordering::Relaxed) {
                give_up.get_or_insert_with(|| Instant::now() + EPILOGUE);
            }
            if give_up.is_some_and(|at| Instant::now() > at) {
                break;
            }
            let Some(entry) = source.queue.pop(Duration::from_millis(200)) else {
                continue;
            };
            if let Entry::Observed(o) = &entry {
                source.images.fetch_sub(o.images.len(), Ordering::Relaxed);
            }
            if matches!(entry, Entry::End) {
                break;
            }
            if let Err(e) = self.write(entry) {
                trouble.get_or_insert(e.to_string());
            }
        }
        let dropped = source.queue.dropped();
        if dropped > 0 {
            let text = format!("{dropped} entries are missing: writing fell behind");
            let _ = self
                .stream
                .log("events", &TextLog::new(text.as_str()).with_level("WARN"));
            trouble.get_or_insert(text);
        }
        if let Err(e) = self.stream.flush_blocking() {
            trouble.get_or_insert(e.to_string());
        }
        self.stream.disconnect();
        match trouble {
            None => eprintln!("chuckd: wrote {}", path.display()),
            Some(e) => eprintln!("chuckd: {} is incomplete: {e}", path.display()),
        }
    }

    /// What is logged next happened at `t_mono`.
    fn at(&self, t_mono: f64) {
        self.stream.reset_time();
        // In nanoseconds, since `set_duration_secs` drops negative times: what a
        // session sees first may be from just before it.
        let nanos = ((t_mono - self.t0) * 1e9).round() as i64;
        (self.stream).set_time("time", TimeCell::from_duration_nanos(nanos));
    }

    fn log(&self, path: &str, what: &impl AsComponents) -> Written {
        self.stream.log(path, what)
    }

    fn scalar(&self, path: &str, value: f64) -> Written {
        self.log(path, &Scalars::single(value))
    }

    fn vector(&self, path: &str, values: &[f64]) -> Written {
        self.log(path, &Scalars::new(values.iter().copied()))
    }

    fn write(&mut self, entry: Entry) -> Written {
        match entry {
            Entry::Row(row) => self.row(&row),
            Entry::Event(e) => {
                self.at(e.t_mono);
                self.stream.set_time_sequence("tick", e.tick);
                let level = match e.name {
                    _ if e.critical() => "ERROR",
                    "read_degraded" | "control_overrun" | "policy_timeout" | "speed_limited" => {
                        "WARN"
                    }
                    _ => "INFO",
                };
                let text = format!("{}: {}", e.name, e.detail);
                self.log("events", &TextLog::new(text).with_level(level))
            }
            Entry::Observed(o) => self.observed(o),
            Entry::Acted(a) => {
                self.at(a.t_mono);
                self.stream.set_time_sequence("obs", a.obs as i64);
                for (name, values) in &a.target {
                    self.vector(&format!("policy/action_{name}"), values)?;
                }
                if let Some((q, error_m)) = &a.solved {
                    self.vector("policy/ik_q", q)?;
                    self.scalar("policy/ik_error_m", *error_m)?;
                }
                self.scalar("policy/latency_s", a.latency_s)?;
                if let Some(why) = a.refused {
                    let text = format!("action refused: {why}");
                    self.log("events", &TextLog::new(text).with_level("WARN"))?;
                }
                Ok(())
            }
            Entry::Log(about, now, log) => self.metrics(about, now, log),
            Entry::Config(t, text) => {
                self.at(t);
                self.log(CONFIG, &TextDocument::new(text))
            }
            Entry::End => Ok(()),
        }
    }

    fn row(&self, r: &ControlRow) -> Written {
        self.at(r.t_mono);
        self.stream.set_time_sequence("tick", r.tick);
        self.log("control/mode", &TextLog::new(r.mode))?;
        for (name, value) in [
            ("clamped", f64::from(r.clamped)),
            ("slowed", f64::from(r.slowed)),
            ("stale", f64::from(r.stale)),
            ("dt", r.dt),
            ("backend_s", r.read_state_s + r.write_positions_s),
            ("q_age", r.q_age),
            ("faults", f64::from(r.faults)),
            ("ws_scale", r.ws_scale),
            ("ws_breach_m", r.ws_breach_m),
        ] {
            self.scalar(&format!("control/{name}"), value)?;
        }
        // Only on ticks that took up an action, and only what was measured.
        if r.action_age_s >= 0.0 {
            self.scalar("control/action_age_s", r.action_age_s)?;
        }
        if r.volt_min.is_finite() {
            self.scalar("control/volt_min", r.volt_min)?;
        }
        for (name, values) in [
            ("q_meas", Some(&r.q_meas)),
            ("q_cmd", r.q_cmd.as_ref()),
            ("target", r.target.as_ref()),
            ("load", r.load.as_ref()),
        ] {
            if let Some(values) = values {
                self.vector(&format!("control/{name}"), values)?;
            }
        }
        if let Some(tip) = r.ee_pos {
            self.vector("control/ee_pos", &tip)?;
            self.log("world/ee_tip", &Points3D::new([tip.map(|x| x as f32)]))?;
        }
        Ok(())
    }

    fn observed(&mut self, o: Observed) -> Written {
        for (name, frame) in o.images {
            if self.last_images.insert(name.clone(), frame.at) == Some(frame.at) {
                continue;
            }
            self.at(frame.at);
            self.stream.set_time_sequence("obs", o.id as i64);
            match &frame.jpeg {
                Some(jpeg) => self.log(
                    &name,
                    &EncodedImage::from_file_contents(jpeg.clone()).with_media_type("image/jpeg"),
                )?,
                None => self.array(&name, Array::clone(&frame.image))?,
            }
        }
        self.at(o.t_mono);
        self.stream.set_time_sequence("obs", o.id as i64);
        for (name, value) in o.vectors {
            self.array(&format!("obs/{name}"), Array::clone(&value))?;
        }
        Ok(())
    }

    fn metrics(&self, about: f64, now: f64, log: Log) -> Written {
        for line in log.lines {
            self.at(now - line.age_s);
            let text = TextLog::new(line.text).with_level(line.level.as_str());
            self.log("policy/log", &text)?;
        }
        self.at(about);
        self.stream.set_time_sequence("obs", log.obs as i64);
        for (name, value) in log.scalars {
            self.scalar(&format!("metrics/{name}"), value)?;
        }
        for (name, text) in log.text {
            self.log(&format!("metrics/{name}"), &TextLog::new(text))?;
        }
        for (name, array) in log.arrays {
            self.array(&format!("metrics/{name}"), array)?;
        }
        Ok(())
    }

    /// A vector as curves, RGB as an image, and anything else as a tensor.
    fn array(&self, path: &str, a: Array) -> Written {
        match (a.dtype, &a.shape[..]) {
            (Dtype::U8, &[h, w, 3]) => {
                let size = [w as u32, h as u32];
                self.log(path, &Image::from_rgb24(a.data, size))
            }
            (_, [_]) => self.vector(path, &a.to_f64()),
            _ => {
                let shape = a.shape.iter().map(|&n| n as u64).collect::<Vec<_>>();
                self.log(path, &Tensor::new(tensor(&a, shape)))
            }
        }
    }
}

fn tensor(a: &Array, shape: Vec<u64>) -> TensorData {
    use rerun::external::re_sdk_types::encodings::TensorBuffer;
    let values = a.to_f64();
    let buffer = match a.dtype {
        Dtype::Bool | Dtype::U8 => TensorBuffer::U8(a.data.clone().into()),
        Dtype::F32 => {
            TensorBuffer::F32(values.iter().map(|&x| x as f32).collect::<Vec<_>>().into())
        }
        Dtype::I64 | Dtype::F64 => TensorBuffer::F64(values.into()),
    };
    TensorData::new(shape, buffer)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_tells_when_it_was_and_can_be_a_file() {
        assert!(base_name(None).unwrap().starts_with("episode-2"));
        assert!(
            base_name(Some("lift"))
                .unwrap()
                .starts_with("lift-episode-")
        );
        for bad in ["../x", "a/b", ".hidden", "a b"] {
            assert!(base_name(Some(bad)).is_err(), "{bad}");
        }
    }
}
