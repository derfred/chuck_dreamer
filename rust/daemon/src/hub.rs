//! What the daemon records: control ticks, events, and what policies log.
//!
//! A recorder process pulls a session's entries over the socket and writes the
//! file, so a recording is complete even if the policy crashed.

use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use chuck_rt_core::clock;
use chuck_rt_core::telemetry::{ControlRow, Event, Sink};
use serde_json::{Value, json};

use crate::wire::Message;

/// Policy entries with images may wait up to this many; see also `max_rows`.
const MAX_HEAVY: usize = 256;
/// A reply stops growing at this size, or this many entries.
const BATCH_BYTES: usize = 64 << 20;
const BATCH_ENTRIES: usize = 512;
/// Recordings nobody has fetched yet are given up beyond this many.
const MAX_RECORDINGS: usize = 2;

enum Entry {
    Row(ControlRow),
    Event(Event),
    /// From the policy, with its `t_mono` already on our clock.
    Client(Message),
}

struct Recording {
    session: u64,
    t0: f64,
    entries: VecDeque<Entry>,
    /// How many of them carry arrays.
    heavy: usize,
    dropped: u64,
    ended: bool,
}

pub struct Hub {
    recordings: Mutex<VecDeque<Recording>>,
    changed: Condvar,
    max_rows: usize,
    log: Sender<Event>,
}

impl Hub {
    /// Critical events also go to the receiver, for `log_events`.
    pub fn new(max_rows: usize) -> (Self, Receiver<Event>) {
        let (log, events) = channel();
        let hub = Self {
            recordings: Mutex::default(),
            changed: Condvar::new(),
            max_rows,
            log,
        };
        (hub, events)
    }

    fn lock(&self) -> MutexGuard<'_, VecDeque<Recording>> {
        self.recordings
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub fn begin(&self, session: u64) {
        let mut recordings = self.lock();
        while recordings.len() >= MAX_RECORDINGS {
            recordings.pop_front();
        }
        recordings.push_back(Recording {
            session,
            t0: clock::monotonic(),
            entries: VecDeque::new(),
            heavy: 0,
            dropped: 0,
            ended: false,
        });
        self.changed.notify_all();
    }

    pub fn end(&self, session: u64) {
        for r in self.lock().iter_mut().filter(|r| r.session == session) {
            r.ended = true;
        }
        self.changed.notify_all();
    }

    /// Never blocks for longer than it takes to swap a few pointers.
    fn push(&self, entry: Entry, critical: bool) {
        let mut recordings = self.lock();
        let Some(r) = recordings.back_mut().filter(|r| !r.ended) else {
            return;
        };
        let heavy = matches!(&entry, Entry::Client(m) if !m.arrays.is_empty());
        let full = if heavy {
            r.heavy >= MAX_HEAVY
        } else {
            r.entries.len() - r.heavy >= self.max_rows
        };
        if full && !critical {
            r.dropped += 1;
            return;
        }
        r.heavy += usize::from(heavy);
        r.entries.push_back(entry);
        drop(recordings);
        self.changed.notify_all();
    }

    /// Something a policy logged at `t_mono`.
    pub fn client(&self, mut entry: Message, t_mono: f64) {
        entry.header.insert("t_mono".into(), t_mono.into());
        self.push(Entry::Client(entry), false);
    }

    /// The next entries of a recording, waiting a little for the first.
    pub fn fetch(&self, session: u64, wait: Duration) -> Result<Message, String> {
        let deadline = Instant::now() + wait;
        let mut recordings = self.lock();
        let (t0, entries, dropped, ended) = loop {
            let r = recordings
                .iter_mut()
                .find(|r| r.session == session)
                .ok_or_else(|| format!("session {session} is not being recorded"))?;
            let left = deadline.saturating_duration_since(Instant::now());
            if !r.entries.is_empty() || r.ended || left.is_zero() {
                let entries = take_batch(r);
                let ended = r.ended && r.entries.is_empty();
                break (r.t0, entries, r.dropped, ended);
            }
            (recordings, _) = self
                .changed
                .wait_timeout(recordings, left)
                .unwrap_or_else(PoisonError::into_inner);
        };
        if ended {
            recordings.retain(|r| r.session != session);
            self.changed.notify_all();
        }
        drop(recordings);

        let mut reply = Message::default();
        let mut records = Vec::with_capacity(entries.len());
        for (i, entry) in entries.into_iter().enumerate() {
            records.push(match entry {
                Entry::Row(row) => row_json(&row, t0),
                Entry::Event(e) => json!({
                    "kind": "event", "t_wall": e.t_wall, "t_mono": e.t_mono - t0,
                    "tick": e.tick, "event": e.name, "detail": e.detail,
                }),
                Entry::Client(mut m) => {
                    let t = m.header["t_mono"].as_f64().unwrap_or(t0) - t0;
                    m.header.insert("t_mono".into(), t.into());
                    let arrays = m.arrays.into_iter();
                    reply
                        .arrays
                        .extend(arrays.map(|(name, a)| (format!("{i}/{name}"), a)));
                    Value::Object(m.header)
                }
            });
        }
        reply.header.insert("records".into(), records.into());
        reply.header.insert("dropped".into(), dropped.into());
        reply.header.insert("ended".into(), ended.into());
        Ok(reply)
    }

    /// Give recorders up to `timeout` to fetch what is left.
    pub fn wait_fetched(&self, timeout: Duration) -> bool {
        let (left, _) = self
            .changed
            .wait_timeout_while(self.lock(), timeout, |r| !r.is_empty())
            .unwrap_or_else(PoisonError::into_inner);
        left.is_empty()
    }
}

fn take_batch(r: &mut Recording) -> Vec<Entry> {
    let (mut batch, mut bytes) = (Vec::new(), 0);
    while batch.len() < BATCH_ENTRIES && bytes < BATCH_BYTES {
        let Some(entry) = r.entries.pop_front() else {
            break;
        };
        if let Entry::Client(m) = &entry {
            r.heavy -= usize::from(!m.arrays.is_empty());
            bytes += m.arrays.values().map(|a| a.data.len()).sum::<usize>();
        }
        batch.push(entry);
    }
    batch
}

/// The keyword arguments of Python's `TelemetryRecord`.
fn row_json(r: &ControlRow, t0: f64) -> Value {
    json!({
        "kind": "control", "t_wall": r.t_wall, "t_mono": r.t_mono - t0, "tick": r.tick,
        "mode": r.mode, "clamped": r.clamped, "stale": r.stale, "dt": r.dt,
        "q_meas": r.q_meas, "q_cmd": r.q_cmd, "target": r.target,
        "read_state_s": r.read_state_s, "write_positions_s": r.write_positions_s,
        "action_age_s": r.action_age_s, "q_age": r.q_age, "read_s": r.read_s,
        "faults": r.faults, "ws_scale": r.ws_scale, "ws_breach_m": r.ws_breach_m,
        "ee_pos": r.ee_pos, "load": r.load, "volt_min": r.volt_min,
    })
}

impl Sink for Hub {
    fn row(&self, row: ControlRow) {
        self.push(Entry::Row(row), false);
    }

    fn event(&self, event: Event) {
        let critical = event.critical();
        if critical {
            // Printed elsewhere: stderr may block, and this may be the control
            // thread.
            let _ = self.log.send(event.clone());
        }
        self.push(Entry::Event(event), critical);
    }
}

/// Print events until the hub is gone.
pub fn log_events(events: &Receiver<Event>) {
    for e in events {
        eprintln!("chuckd: {} at tick {}: {}", e.name, e.tick, e.detail);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::Array;
    use std::sync::Arc;

    const NOW: Duration = Duration::ZERO;

    fn records(m: &Message) -> &Vec<Value> {
        m.header["records"].as_array().unwrap()
    }

    #[test]
    fn a_recording_holds_its_session_and_nothing_else() {
        let (hub, _events) = Hub::new(10);
        hub.row(ControlRow::default());
        assert!(hub.fetch(1, NOW).is_err());
        hub.begin(1);
        hub.row(ControlRow {
            volt_min: f64::NAN,
            ..ControlRow::default()
        });
        let mut step = Message::new(json!({"kind": "obs"}));
        let image = Array {
            dtype: "|u1".into(),
            shape: vec![1],
            data: Arc::new(vec![7]),
        };
        step.arrays.insert("image".into(), image.clone());
        hub.client(step, clock::monotonic());
        hub.end(1);
        hub.row(ControlRow::default());

        let got = hub.fetch(1, NOW).unwrap();
        assert_eq!(records(&got).len(), 2);
        assert_eq!(records(&got)[0]["volt_min"], Value::Null);
        assert_eq!(got.arrays["1/image"], image);
        assert_eq!(got.header["ended"], true);
        assert!(hub.wait_fetched(NOW));
    }

    #[test]
    fn a_full_recording_drops_rows_but_no_stop() {
        let (hub, events) = Hub::new(2);
        hub.begin(1);
        (0..5).for_each(|_| hub.row(ControlRow::default()));
        hub.event(Event::now("estop", 3, "why".into()));
        let got = hub.fetch(1, NOW).unwrap();
        assert_eq!(records(&got).len(), 3);
        assert_eq!(records(&got)[2]["event"], "estop");
        assert_eq!(got.header["dropped"], 3);
        assert_eq!(got.header["ended"], false);
        assert_eq!(events.try_recv().unwrap().name, "estop");
    }
}
