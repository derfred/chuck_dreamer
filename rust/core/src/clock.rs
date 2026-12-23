//! Timestamps on the clock Python calls `time.monotonic()`.
//!
//! Setpoints are stamped in Python and measurements in Rust, and the loop
//! subtracts one from the other, so both sides need the same epoch.

use std::sync::OnceLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

static ANCHOR: OnceLock<(Instant, f64)> = OnceLock::new();

/// State what the shared clock reads right now. Only the first call counts.
pub fn anchor(monotonic_s: f64) {
    let _ = ANCHOR.set((Instant::now(), monotonic_s));
}

/// Seconds on the shared monotonic clock.
pub fn monotonic() -> f64 {
    let (at, base) = ANCHOR.get_or_init(|| (Instant::now(), 0.0));
    base + at.elapsed().as_secs_f64()
}

/// Seconds since the Unix epoch.
pub fn wall() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}
