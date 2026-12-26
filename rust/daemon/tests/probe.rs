//! TEMPORARY: how late a thread wakes up.
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

#[test]
fn probe() {
    let (m, c) = (Mutex::new(()), Condvar::new());
    let mut late: Vec<f64> = (0..500)
        .map(|_| {
            let t = Instant::now();
            let g = m.lock().unwrap();
            drop(c.wait_timeout(g, Duration::from_millis(20)).unwrap());
            t.elapsed().as_secs_f64() * 1e3 - 20.0
        })
        .collect();
    late.sort_by(f64::total_cmp);
    println!(
        "late ms: p50 {:.2} p90 {:.2} p99 {:.2} max {:.2}",
        late[250], late[450], late[495], late[499]
    );
}
