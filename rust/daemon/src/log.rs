//! The daemon's log, on stderr.

use std::sync::Arc;
use std::time::Duration;

use chuck_rt_core::telemetry::{ControlRow, Event, Queue, Sink};

const MAX_EVENTS: usize = 1000;

/// Takes the control loop's events; a thread of its own prints them, since
/// stderr may block. Rows go nowhere until there are recordings.
pub struct Log(Queue<Event>);

impl Log {
    pub fn start() -> std::io::Result<Arc<Self>> {
        let log = Arc::new(Self(Queue::new(MAX_EVENTS)));
        let queue = Arc::downgrade(&log);
        std::thread::Builder::new()
            .name("log".into())
            .spawn(move || {
                while let Some(log) = queue.upgrade() {
                    if let Some(e) = log.0.pop(Duration::from_millis(200)) {
                        eprintln!("chuckd: [tick {}] {}: {}", e.tick, e.name, e.detail);
                    }
                }
            })?;
        Ok(log)
    }
}

impl Sink for Log {
    fn row(&self, _: ControlRow) {}

    fn event(&self, event: Event) {
        let critical = event.critical();
        self.0.push(event, critical);
    }
}
