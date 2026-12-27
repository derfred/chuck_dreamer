//! Threads that wake up in time, also on macOS.
//!
//! macOS puts off the timers of ordinary threads to save power. On its CI
//! machines a wait of 20 ms ends 80 ms late half of the time, and up to 160 ms.
//! Neither a higher quality of service nor a latency-critical activity changes
//! that; the policy for real-time threads does.

use std::io;
use std::time::Duration;

/// Have the calling thread, which works for a moment once per `period`, wake up
/// in time. Does nothing except on macOS.
pub fn wake_in_time(period: Duration) -> io::Result<()> {
    imp::wake_in_time(period)
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use super::{Duration, io};

    pub fn wake_in_time(_: Duration) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(target_os = "macos")]
#[allow(deprecated)] // libc would have us use the crate mach2 for the timebase
mod imp {
    use super::{Duration, io};

    /// The longest a tick is expected to compute. One that takes longer only
    /// has to share the processor.
    const COMPUTES: Duration = Duration::from_millis(2);
    /// From when it should wake up to when it should be done: about how late it
    /// may be.
    const WITHIN: Duration = Duration::from_millis(4);

    pub fn wake_in_time(period: Duration) -> io::Result<()> {
        let mut base = libc::mach_timebase_info { numer: 0, denom: 0 };
        // SAFETY: it fills in the struct it is given.
        if unsafe { libc::mach_timebase_info(&mut base) } != 0 || base.numer == 0 {
            return Err(io::Error::other("the system's clock has no rate"));
        }
        let ticks = |d: Duration| {
            let ticks = d.as_nanos() * u128::from(base.denom) / u128::from(base.numer);
            u32::try_from(ticks).unwrap_or(u32::MAX)
        };
        let mut policy = libc::thread_time_constraint_policy {
            period: ticks(period),
            computation: ticks(COMPUTES.min(period / 4)),
            constraint: ticks(WITHIN.min(period / 2)),
            preemptible: 1,
        };
        // In the integers it consists of.
        let count = size_of_val(&policy) / size_of::<libc::integer_t>();
        // SAFETY: the policy is of the kind that is named, and as long as is
        // said. The port of the calling thread is valid while it runs.
        let refused = unsafe {
            libc::thread_policy_set(
                libc::pthread_mach_thread_np(libc::pthread_self()),
                libc::THREAD_TIME_CONSTRAINT_POLICY as libc::thread_policy_flavor_t,
                (&raw mut policy).cast(),
                count as libc::mach_msg_type_number_t,
            )
        };
        if refused == 0 {
            Ok(())
        } else {
            Err(io::Error::other(format!(
                "no real-time scheduling: error {refused}"
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    #[test]
    fn a_thread_wakes_up_in_time() {
        let period = Duration::from_millis(20);
        wake_in_time(period).unwrap();
        let mut late: Vec<_> = (0..50)
            .map(|_| {
                let begun = Instant::now();
                std::thread::sleep(period);
                begun.elapsed() - period
            })
            .collect();
        late.sort();
        println!("late by {:?}, at most {:?}", late[25], late[49]);
        // The median: a busy machine may be late now and then.
        assert!(late[25] < Duration::from_millis(5), "{late:?}");
    }
}
