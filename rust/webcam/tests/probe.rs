//! TEMPORARY: how late a thread wakes up, and what helps.
#![cfg(target_os = "macos")]
#![allow(clippy::undocumented_unsafe_blocks, deprecated)]
use std::sync::{Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use objc2_foundation::{NSActivityOptions, NSProcessInfo, NSString};

fn measure(what: &str) {
    let (m, c) = (Mutex::new(()), Condvar::new());
    let mut late: Vec<f64> = (0..200)
        .map(|_| {
            let t = Instant::now();
            let g = m.lock().unwrap();
            drop(c.wait_timeout(g, Duration::from_millis(20)).unwrap());
            t.elapsed().as_secs_f64() * 1e3 - 20.0
        })
        .collect();
    late.sort_by(f64::total_cmp);
    let (a, b, c, d) = (late[100], late[180], late[198], late[199]);
    println!("late ms, {what}: p50 {a:.2} p90 {b:.2} p99 {c:.2} max {d:.2}");
}

fn on_thread(what: &'static str, prepare: fn() -> i32) {
    thread::spawn(move || {
        println!("{what}: returned {}", prepare());
        measure(what);
    })
    .join()
    .unwrap();
}

fn qos() -> i32 {
    unsafe { libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0) }
}

fn realtime() -> i32 {
    unsafe {
        let mut base = libc::mach_timebase_info { numer: 0, denom: 0 };
        libc::mach_timebase_info(&mut base);
        let ticks =
            |ms: u64| (ms * 1_000_000 * u64::from(base.denom) / u64::from(base.numer)) as u32;
        let mut policy = libc::thread_time_constraint_policy {
            period: ticks(20),
            computation: ticks(2),
            constraint: ticks(10),
            preemptible: 1,
        };
        libc::thread_policy_set(
            libc::pthread_mach_thread_np(libc::pthread_self()),
            libc::THREAD_TIME_CONSTRAINT_POLICY as _,
            (&raw mut policy).cast(),
            4,
        )
    }
}

#[test]
fn probe() {
    on_thread("plain", || 0);
    on_thread("qos", qos);
    on_thread("realtime", realtime);
    let reason = NSString::from_str("probe");
    let options = NSActivityOptions::LatencyCritical | NSActivityOptions::UserInitiated;
    let activity = NSProcessInfo::processInfo().beginActivityWithOptions_reason(options, &reason);
    on_thread("activity", || 0);
    on_thread("activity+qos", qos);
    on_thread("activity+realtime", realtime);
    drop(activity);
    on_thread("plain again", || 0);
}
