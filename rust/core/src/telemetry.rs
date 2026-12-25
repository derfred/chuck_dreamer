//! What the control thread reports, and the bounded queue that carries it.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::Duration;

use crate::channel::lock;
use crate::clock;

/// One control tick.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ControlRow {
    pub t_wall: f64,
    pub t_mono: f64,
    pub tick: i64,
    pub mode: &'static str,
    pub clamped: bool,
    /// Whether the command was held back to keep to the velocity limits.
    pub slowed: bool,
    pub stale: bool,
    pub dt: f64,
    pub q_meas: Vec<f64>,
    /// `None` on a tick that wrote nothing.
    pub q_cmd: Option<Vec<f64>>,
    pub target: Option<Vec<f64>>,
    pub read_state_s: f64,
    pub write_positions_s: f64,
    /// Age of the setpoint this tick picked up; -1 when it picked up none.
    pub action_age_s: f64,
    pub q_age: f64,
    pub read_s: f64,
    pub faults: u32,
    pub ws_scale: f64,
    pub ws_breach_m: f64,
    pub ee_pos: Option<[f64; 3]>,
    pub load: Option<Vec<f64>>,
    pub volt_min: f64,
}

/// Something that happened, rather than a tick.
#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    pub t_wall: f64,
    pub t_mono: f64,
    pub tick: i64,
    pub name: &'static str,
    pub detail: String,
}

impl Event {
    pub fn now(name: &'static str, tick: i64, detail: String) -> Self {
        Self {
            t_wall: clock::wall(),
            t_mono: clock::monotonic(),
            tick,
            name,
            detail,
        }
    }

    /// Whether losing this event would hide a stop from the operator.
    pub fn critical(&self) -> bool {
        matches!(
            self.name,
            "estop" | "workspace_breach" | "control_failed" | "bad_setpoint"
        )
    }
}

/// Where the control thread sends its rows. Must not block.
pub trait Sink: Send + Sync {
    fn row(&self, row: ControlRow);
    fn event(&self, event: Event);
}

/// Bounded FIFO whose `push` drops and counts instead of waiting.
#[derive(Debug)]
pub struct Queue<T> {
    inner: Mutex<(VecDeque<T>, u64)>,
    ready: Condvar,
    /// 0: unbounded.
    capacity: usize,
}

impl<T> Queue<T> {
    pub fn new(capacity: usize) -> Self {
        Self {
            inner: Mutex::new((VecDeque::new(), 0)),
            ready: Condvar::new(),
            capacity,
        }
    }

    /// Append `item`; when full, drop it unless it is `critical`.
    pub fn push(&self, item: T, critical: bool) {
        let mut inner = lock(&self.inner);
        if self.capacity > 0 && inner.0.len() >= self.capacity && !critical {
            inner.1 += 1;
            return;
        }
        inner.0.push_back(item);
        self.ready.notify_one();
    }

    /// The oldest item, waiting up to `timeout` for one.
    pub fn pop(&self, timeout: Duration) -> Option<T> {
        let (mut inner, _) = self
            .ready
            .wait_timeout_while(lock(&self.inner), timeout, |i| i.0.is_empty())
            .unwrap_or_else(PoisonError::into_inner);
        inner.0.pop_front()
    }

    pub fn drain(&self) -> Vec<T> {
        std::mem::take(&mut lock(&self.inner).0).into()
    }

    pub fn dropped(&self) -> u64 {
        lock(&self.inner).1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_full_queue_drops_and_counts_but_keeps_critical_items() {
        let q = Queue::new(2);
        for i in 0..5 {
            q.push(i, false);
        }
        q.push(99, true);
        assert_eq!(q.dropped(), 3);
        assert_eq!(q.drain(), [0, 1, 99]);
    }

    #[test]
    fn pop_waits_for_an_item_and_gives_up_in_time() {
        let q = Queue::new(0);
        assert_eq!(q.pop(Duration::from_millis(5)), None);
        std::thread::scope(|s| {
            let reader = s.spawn(|| q.pop(Duration::from_secs(5)));
            q.push(7, false);
            assert_eq!(reader.join().unwrap(), Some(7));
        });
    }
}
