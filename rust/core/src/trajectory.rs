//! One planned quintic joint-space segment, and the planning that chains them.

use thiserror::Error;

use crate::all_finite;

#[derive(Debug, Error, PartialEq)]
pub enum TrajectoryError {
    #[error("{name} has {got} joints, expected {want}")]
    JointCount {
        name: &'static str,
        got: usize,
        want: usize,
    },
    #[error("{0} contains a non-finite value")]
    NonFinite(&'static str),
    #[error("invalid trajectory config: {0}")]
    Config(&'static str),
}

/// Limits and tuning of the planner. Velocities in rad/s, times in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct TrajectoryConfig {
    pub v_max: Vec<f64>,
    pub a_max: Vec<f64>,
    /// Initial policy-period estimate.
    pub p_nominal: f64,
    /// Terminal-velocity damping; 0.0 disables the terminal velocity.
    pub beta: f64,
    /// Nominal horizon `T = kappa_inv * P`.
    pub kappa_inv: f64,
    /// Clamp on a single measured policy interval.
    pub p_min: f64,
    pub p_max: f64,
    /// EMA weight of the smoothed period estimate.
    pub p_alpha: f64,
    /// Coast-to-stop duration.
    pub t_brake: f64,
    /// "At rest" threshold, as a fraction of `v_max`.
    pub v_eps_frac: f64,
    /// Clamp on one control tick.
    pub dt_max: f64,
    /// Sample count of the limit check.
    pub horizon_samples: usize,
}

impl TrajectoryConfig {
    /// The default tuning for the given per-joint limits.
    pub fn new(v_max: Vec<f64>, a_max: Vec<f64>, p_nominal: f64) -> Self {
        Self {
            v_max,
            a_max,
            p_nominal,
            beta: 0.5,
            kappa_inv: 2.0,
            p_min: 0.020,
            p_max: 0.300,
            p_alpha: 0.1,
            t_brake: 0.080,
            v_eps_frac: 1e-6,
            dt_max: 0.050,
            horizon_samples: 17,
        }
    }

    pub fn validate(&self) -> Result<(), TrajectoryError> {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        let check = |ok: bool, msg: &'static str| {
            if ok {
                Ok(())
            } else {
                Err(TrajectoryError::Config(msg))
            }
        };
        check(!self.v_max.is_empty(), "no joints")?;
        check(
            self.v_max.len() == self.a_max.len(),
            "v_max and a_max differ in length",
        )?;
        check(
            self.v_max.iter().chain(&self.a_max).all(|&x| positive(x)),
            "v_max and a_max must be positive and finite",
        )?;
        check(positive(self.p_nominal), "p_nominal must be positive")?;
        check(positive(self.kappa_inv), "kappa_inv must be positive")?;
        check(positive(self.t_brake), "t_brake must be positive")?;
        check(positive(self.dt_max), "dt_max must be positive")?;
        check(
            positive(self.p_min) && self.p_max.is_finite() && self.p_min <= self.p_max,
            "need 0 < p_min <= p_max",
        )?;
        check(
            (0.0..=1.0).contains(&self.p_alpha),
            "p_alpha must be in [0, 1]",
        )?;
        check(self.beta.is_finite(), "beta must be finite")?;
        check(
            self.v_eps_frac.is_finite() && self.v_eps_frac >= 0.0,
            "v_eps_frac must be >= 0",
        )?;
        check(self.horizon_samples >= 2, "horizon_samples must be >= 2")
    }

    pub fn n_joints(&self) -> usize {
        self.v_max.len()
    }
}

/// The reference at one instant.
#[derive(Debug, Clone, PartialEq)]
pub struct Reference {
    pub q: Vec<f64>,
    pub qd: Vec<f64>,
    pub qdd: Vec<f64>,
}

/// Coefficients of one joint's quintic over normalised time `s = t/T`.
type Coeffs = [f64; 6];

/// Position, velocity and acceleration at one end of a segment, per joint.
type Boundary = (f64, f64, f64);

/// Boundary conditions: `(q0, v0, a0)` at `s=0` and `(q1, v1, 0)` at `s=1`.
///
/// Terminal acceleration is always zero: there is no sensible estimator for
/// it, and zero makes the hand-off into a braking segment continuous.
fn coeffs((q0, v0, a0): Boundary, q1: f64, v1: f64, t: f64) -> Coeffs {
    let (w0, w1, z0, d) = (v0 * t, v1 * t, a0 * t * t, q1 - q0);
    [
        q0,
        w0,
        0.5 * z0,
        10.0 * d - 6.0 * w0 - 4.0 * w1 - 1.5 * z0,
        -15.0 * d + 8.0 * w0 + 7.0 * w1 + 1.5 * z0,
        6.0 * d - 3.0 * w0 - 3.0 * w1 - 0.5 * z0,
    ]
}

/// `(q, dq/ds, d2q/ds2)` at normalised time `s`.
fn eval_normalised(c: &Coeffs, s: f64) -> Boundary {
    let (s2, s3, s4, s5) = (s * s, s.powi(3), s.powi(4), s.powi(5));
    (
        c[0] + c[1] * s + c[2] * s2 + c[3] * s3 + c[4] * s4 + c[5] * s5,
        c[1] + 2.0 * c[2] * s + 3.0 * c[3] * s2 + 4.0 * c[4] * s3 + 5.0 * c[5] * s4,
        2.0 * c[2] + 6.0 * c[3] * s + 12.0 * c[4] * s2 + 20.0 * c[5] * s3,
    )
}

/// The largest velocity or acceleration of a segment as a fraction of its
/// limit, so `<= 1.0` if it keeps to all of them.
fn effort(cs: &[Coeffs], t: f64, cfg: &TrajectoryConfig) -> f64 {
    let step = 1.0 / (cfg.horizon_samples - 1) as f64;
    let mut worst = 0.0_f64;
    for (c, (&v_max, &a_max)) in cs.iter().zip(cfg.v_max.iter().zip(&cfg.a_max)) {
        for i in 0..cfg.horizon_samples {
            let (_, v, a) = eval_normalised(c, (i as f64 * step).min(1.0));
            worst = worst
                .max((v / t).abs() / v_max)
                .max((a / (t * t)).abs() / a_max);
        }
    }
    worst
}

fn plan(start: &[Boundary], q1: &[f64], v1: &[f64], t: f64) -> Vec<Coeffs> {
    start
        .iter()
        .zip(q1.iter().zip(v1))
        .map(|(&b, (&q1, &v1))| coeffs(b, q1, v1, t))
        .collect()
}

/// Step between the horizons tried, and how many: up to 1500 times the nominal.
const HORIZON_GROWTH: f64 = 1.05;
const HORIZONS: usize = 150;

/// The shortest segment that keeps to the joint limits, and its duration.
///
/// Never shorter than `kappa_inv * p_est`: a small motion would be over long
/// before the next action arrives, and the arm would stutter to a halt on every
/// policy cycle.
///
/// A longer segment is not always a gentler one, since an arm that accelerates
/// at the start of it goes on doing so for longer. Where that rules out every
/// horizon, the segment starts from less acceleration than there is. With none,
/// and a start within the velocity limits, a long enough one always fits.
fn plan_within_limits(
    mut start: Vec<Boundary>,
    q1: &[f64],
    v1: &[f64],
    cfg: &TrajectoryConfig,
    p_est: f64,
) -> (Vec<Coeffs>, f64) {
    // The limits are checked at samples, so the last segment may have been a
    // little over them in between. Not to be built upon.
    for (b, (&v, &a)) in start.iter_mut().zip(cfg.v_max.iter().zip(&cfg.a_max)) {
        b.1 = b.1.clamp(-v, v);
        b.2 = b.2.clamp(-a, a);
    }
    let floor = cfg.kappa_inv * p_est;
    let mut gentlest = (f64::INFINITY, Vec::new(), floor);
    for keep in [1.0, 0.5, 0.25, 0.0] {
        let from: Vec<Boundary> = start.iter().map(|b| (b.0, b.1, keep * b.2)).collect();
        let mut t = floor;
        for _ in 0..HORIZONS {
            let cs = plan(&from, q1, v1, t);
            let effort = effort(&cs, t, cfg);
            if effort <= 1.0 + 1e-9 {
                return (cs, t);
            }
            if effort < gentlest.0 {
                gentlest = (effort, cs, t);
            }
            t *= HORIZON_GROWTH;
        }
    }
    (gentlest.1, gentlest.2)
}

/// Whether `a` and `b` have strictly opposite signs.
fn reverses(a: f64, b: f64) -> bool {
    (a < 0.0 && b > 0.0) || (a > 0.0 && b < 0.0)
}

/// One planned segment.
///
/// Only [`tick`](Self::tick) mutates it, by advancing along the segment;
/// `update`, `stop` and `brake` return new segments. The config is passed to
/// every call that needs it rather than stored, and must be the same one.
#[derive(Debug, Clone, PartialEq)]
pub struct Trajectory {
    c: Vec<Coeffs>,
    /// Segment duration; infinite for a hold.
    duration: f64,
    s: f64,
    q_end: Vec<f64>,
    /// The previous segment's `q_end`, for detecting a direction reversal.
    q_prev_end: Option<Vec<f64>>,
    /// `obs.t` of the action this segment answers; `None` after a hold/brake.
    t_target: Option<f64>,
    p_est: f64,
}

impl Trajectory {
    /// Hold still at `q`.
    pub fn hold(q: &[f64], cfg: &TrajectoryConfig) -> Result<Self, TrajectoryError> {
        check_joints("q", q, cfg)?;
        Ok(Self::hold_unchecked(q.to_vec(), cfg))
    }

    fn hold_unchecked(q: Vec<f64>, cfg: &TrajectoryConfig) -> Self {
        Self {
            c: q.iter().map(|&q| [q, 0.0, 0.0, 0.0, 0.0, 0.0]).collect(),
            duration: f64::INFINITY,
            s: 0.0,
            q_end: q,
            q_prev_end: None,
            t_target: None,
            p_est: cfg.p_nominal,
        }
    }

    /// From rest at `from` to rest at `to`, all joints arriving together and
    /// the first of them at its limit on the way.
    pub fn between(
        from: &[f64],
        to: &[f64],
        cfg: &TrajectoryConfig,
    ) -> Result<Self, TrajectoryError> {
        check_joints("from", from, cfg)?;
        check_joints("to", to, cfg)?;
        // The peaks of a quintic from rest to rest over one metre and second.
        let (v_peak, a_peak) = (1.875, 10.0 / 3f64.sqrt());
        let limits = cfg.v_max.iter().zip(&cfg.a_max);
        let t = (from.iter().zip(to).zip(limits))
            .map(|((a, b), (v, acc))| {
                let d = (b - a).abs();
                (v_peak * d / v).max((a_peak * d / acc).sqrt())
            })
            .fold(cfg.t_brake, f64::max);
        let start: Vec<Boundary> = from.iter().map(|&q| (q, 0.0, 0.0)).collect();
        Ok(Self {
            c: plan(&start, to, &vec![0.0; to.len()], t),
            duration: t,
            s: 0.0,
            q_end: to.to_vec(),
            q_prev_end: None,
            t_target: None,
            p_est: cfg.p_nominal,
        })
    }

    pub fn duration(&self) -> f64 {
        self.duration
    }

    /// Progress along the segment, in normalised time.
    pub fn s(&self) -> f64 {
        self.s
    }

    pub fn q_end(&self) -> &[f64] {
        &self.q_end
    }

    /// Smoothed policy-period estimate, seconds.
    pub fn p_est(&self) -> f64 {
        self.p_est
    }

    pub fn expired(&self) -> bool {
        self.s >= 1.0
    }

    fn boundary(&self) -> Vec<Boundary> {
        let (s, t) = (self.s.clamp(0.0, 1.0), self.duration);
        self.c
            .iter()
            .map(|c| {
                let (q, v, a) = eval_normalised(c, s);
                (q, v / t, a / (t * t))
            })
            .collect()
    }

    /// The reference right now.
    pub fn eval(&self) -> Reference {
        let b = self.boundary();
        Reference {
            q: b.iter().map(|b| b.0).collect(),
            qd: b.iter().map(|b| b.1).collect(),
            qdd: b.iter().map(|b| b.2).collect(),
        }
    }

    /// Whether the reference has stopped moving: true throughout a hold, and
    /// for a coast-down once it has played out.
    pub fn stationary(&self, cfg: &TrajectoryConfig) -> bool {
        self.boundary()
            .iter()
            .zip(&cfg.v_max)
            .all(|(b, v_max)| b.1.abs() <= cfg.v_eps_frac * v_max)
    }

    /// Advance by `dt` seconds; `None` once the segment has run out.
    pub fn tick(&mut self, dt: f64, cfg: &TrajectoryConfig) -> Option<Reference> {
        self.s += dt.min(cfg.dt_max) / self.duration;
        if self.expired() {
            None
        } else {
            Some(self.eval())
        }
    }

    /// Plan a new segment toward `q_target`, an action computed at `t_obs`.
    ///
    /// `q_meas` seeds the plan after a hold or brake. `q_ref_actual` is the
    /// command actually issued last tick, which differs from this segment's
    /// own reference whenever a safety limiter clipped it.
    pub fn update(
        &self,
        q_target: &[f64],
        t_obs: f64,
        q_meas: &[f64],
        q_ref_actual: Option<&[f64]>,
        cfg: &TrajectoryConfig,
    ) -> Result<Self, TrajectoryError> {
        check_joints("q_target", q_target, cfg)?;
        check_joints("q_meas", q_meas, cfg)?;
        if let Some(q) = q_ref_actual {
            check_joints("q_ref_actual", q, cfg)?;
        }
        if !t_obs.is_finite() {
            return Err(TrajectoryError::NonFinite("t_obs"));
        }

        let (start, v1, p_est) = match self.t_target {
            // First action after a reset: no velocity history to build on.
            None => (
                q_meas.iter().map(|&q| (q, 0.0, 0.0)).collect(),
                vec![0.0; q_target.len()],
                cfg.p_nominal,
            ),
            Some(t_target) => {
                let mut start = self.boundary();
                if let Some(q) = q_ref_actual {
                    start.iter_mut().zip(q).for_each(|(b, &q)| b.0 = q);
                }
                // The instantaneous interval drives the finite difference, the
                // smoothed one the horizon, so that one slow inference does not
                // stretch the next segment.
                let dt = (t_obs - t_target).clamp(cfg.p_min, cfg.p_max);
                let p_est = (1.0 - cfg.p_alpha) * self.p_est + cfg.p_alpha * dt;
                (start, self.terminal_velocity(q_target, dt, cfg), p_est)
            }
        };

        let (c, duration) = plan_within_limits(start, q_target, &v1, cfg, p_est);
        Ok(Self {
            c,
            duration,
            s: 0.0,
            q_end: q_target.to_vec(),
            q_prev_end: Some(self.q_end.clone()),
            t_target: Some(t_obs),
            p_est,
        })
    }

    fn terminal_velocity(&self, q_target: &[f64], dt: f64, cfg: &TrajectoryConfig) -> Vec<f64> {
        (0..q_target.len())
            .map(|i| {
                let dq = q_target[i] - self.q_end[i];
                // Carrying velocity through a reversal makes the arm ring under
                // an oscillating policy.
                match &self.q_prev_end {
                    Some(prev) if reverses(dq, self.q_end[i] - prev[i]) => 0.0,
                    _ => (cfg.beta * dq / dt).clamp(-cfg.v_max[i], cfg.v_max[i]),
                }
            })
            .collect()
    }

    /// Hold at the reference as it is right now.
    pub fn stop(&self, cfg: &TrajectoryConfig) -> Self {
        Self::hold_unchecked(self.eval().q, cfg)
    }

    /// Coast smoothly to a stop from where the reference is now.
    pub fn brake(&self, cfg: &TrajectoryConfig) -> Self {
        let start = self.boundary();
        if start.iter().all(|b| b.1 == 0.0) {
            return self.stop(cfg);
        }
        let t = cfg.t_brake;
        let q1: Vec<f64> = start.iter().map(|b| b.0 + b.1 * t / 2.0).collect();
        Self {
            c: plan(&start, &q1, &vec![0.0; q1.len()], t),
            duration: t,
            s: 0.0,
            q_end: q1,
            q_prev_end: None,
            t_target: None,
            p_est: self.p_est,
        }
    }
}

fn check_joints(
    name: &'static str,
    q: &[f64],
    cfg: &TrajectoryConfig,
) -> Result<(), TrajectoryError> {
    if q.len() != cfg.n_joints() {
        return Err(TrajectoryError::JointCount {
            name,
            got: q.len(),
            want: cfg.n_joints(),
        });
    }
    if !all_finite(q) {
        return Err(TrajectoryError::NonFinite(name));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> TrajectoryConfig {
        TrajectoryConfig::new(vec![1.5; 2], vec![3.0; 2], 0.1)
    }

    #[test]
    fn hold_never_expires() {
        let cfg = cfg();
        let mut t = Trajectory::hold(&[0.1, -0.2], &cfg).unwrap();
        for _ in 0..1000 {
            assert_eq!(t.tick(0.02, &cfg).unwrap().q, [0.1, -0.2]);
        }
        assert!(t.stationary(&cfg) && !t.expired());
    }

    #[test]
    fn segment_reaches_its_target_and_runs_out() {
        let cfg = cfg();
        let hold = Trajectory::hold(&[0.0; 2], &cfg).unwrap();
        let mut t = hold
            .update(&[0.5, -0.5], 0.0, &[0.0; 2], None, &cfg)
            .unwrap();
        let ticks = (0..10_000)
            .take_while(|_| t.tick(0.01, &cfg).is_some())
            .count();
        assert!(ticks > 10);
        let end = t.eval();
        assert!((end.q[0] - 0.5).abs() < 1e-12 && (end.q[1] + 0.5).abs() < 1e-12);
    }

    /// `ticks` of 20 ms into a segment from 0 to 1 rad, which takes over a second.
    fn moving(ticks: u32, cfg: &TrajectoryConfig) -> Trajectory {
        let hold = Trajectory::hold(&[0.0; 2], cfg).unwrap();
        let mut t = hold.update(&[1.0; 2], 0.0, &[0.0; 2], None, cfg).unwrap();
        for _ in 0..ticks {
            t.tick(0.02, cfg);
        }
        t
    }

    #[test]
    fn stop_holds_the_live_reference_not_the_end_of_the_segment() {
        let cfg = cfg();
        for ticks in [1, 5, 30] {
            let t = moving(ticks, &cfg);
            let s = t.stop(&cfg);
            assert_eq!(s.q_end(), t.eval().q);
            assert!(s.q_end()[0] < 0.9 && s.stationary(&cfg));
        }
    }

    #[test]
    fn brake_coasts_a_short_way_from_the_live_reference_to_rest() {
        let cfg = cfg();
        let t = moving(20, &cfg);
        let before = t.eval();
        let mut b = t.brake(&cfg);
        assert!((b.eval().q[0] - before.q[0]).abs() < 1e-12);
        assert!((b.eval().qd[0] - before.qd[0]).abs() < 1e-12);
        assert!(!b.stationary(&cfg));
        let travel = b.q_end()[0] - before.q[0];
        assert!(travel > 0.0 && travel < 0.2, "{travel}");
        // At rest on the very tick that completes the coast.
        while b.tick(0.02, &cfg).is_some() {}
        assert!(b.stationary(&cfg));
    }

    #[test]
    fn a_long_way_at_low_speed_keeps_to_the_limits_and_uses_them() {
        let cfg = TrajectoryConfig::new(vec![0.05; 2], vec![0.5; 2], 0.02);
        let mut t = Trajectory::between(&[3.0, 0.1], &[-3.0, 0.0], &cfg).unwrap();
        let mut fastest = 0.0_f64;
        while let Some(r) = t.tick(0.02, &cfg) {
            fastest = fastest.max(r.qd[0].abs());
            assert!(r.qdd[0].abs() <= 0.5);
        }
        assert!(fastest <= 0.05 + 1e-12 && fastest > 0.0499);
        assert!((t.eval().q[0] + 3.0).abs() < 1e-9 && t.stationary(&cfg));
        let still = Trajectory::between(&[1.0; 2], &[1.0; 2], &cfg).unwrap();
        assert_eq!(still.eval().q, [1.0; 2]);
    }

    #[test]
    fn braking_at_rest_stays_in_place() {
        let cfg = cfg();
        let b = Trajectory::hold(&[0.3; 2], &cfg).unwrap().brake(&cfg);
        assert!(b.stationary(&cfg) && b.q_end() == [0.3; 2]);
    }

    struct Ride {
        /// Largest velocity and acceleration, as fractions of the limits.
        v: f64,
        a: f64,
        /// Furthest position, and the last.
        far: f64,
        end: f64,
        /// When it had come within 1% of the first target.
        there: Option<f64>,
    }

    /// Follow `target(t)`, renewed at `rate`, from rest at 0 for `secs`.
    fn ride(rate: f64, secs: f64, cfg: &TrajectoryConfig, target: impl Fn(f64) -> f64) -> Ride {
        const DT: f64 = 0.02;
        let goal = target(0.0);
        let mut r = Ride {
            v: 0.0,
            a: 0.0,
            far: 0.0,
            end: 0.0,
            there: None,
        };
        let mut t = Trajectory::hold(&[0.0; 2], cfg).unwrap();
        let mut due = 0.0;
        for k in 0..(secs / DT) as usize {
            let now = k as f64 * DT;
            if now >= due - 1e-9 {
                due += 1.0 / rate;
                let to = target(now);
                t = t
                    .update(&[to, -to], now, &[r.end, -r.end], None, cfg)
                    .unwrap();
            }
            let Some(at) = t.tick(DT, cfg) else {
                t = t.brake(cfg);
                continue;
            };
            r.v = r.v.max(at.qd[0].abs() / cfg.v_max[0]);
            r.a = r.a.max(at.qdd[0].abs() / cfg.a_max[0]);
            r.far = r.far.max(at.q[0]);
            r.end = at.q[0];
            if r.there.is_none() && (r.end - goal).abs() < 0.01 * goal.abs() {
                r.there = Some(now);
            }
        }
        r
    }

    #[test]
    fn replanning_keeps_to_the_limits_and_arrives() {
        for (v, a) in [(0.8, 2.0), (1.5, 3.0), (0.1, 5.0)] {
            for rate in [5.0, 10.0, 20.0, 50.0] {
                for goal in [0.05, 0.6, 2.5] {
                    let cfg = TrajectoryConfig::new(vec![v; 2], vec![a; 2], 1.0 / rate);
                    let r = ride(rate, 60.0, &cfg, |_| goal);
                    let case = format!("v {v} a {a} rate {rate} goal {goal}");
                    assert!(r.v < 1.01 && r.a < 1.02, "{case}: {} {}", r.v, r.a);
                    assert!((r.end - goal).abs() < 1e-3, "{case}: ends at {}", r.end);
                    assert!(r.far < goal + 0.01, "{case}: went to {}", r.far);
                    // The least it could take, and what a smooth motion adds.
                    let least = goal / v + v / a;
                    assert!(
                        r.there.unwrap() < 1.6 * least + 0.2,
                        "{case}: {:?}",
                        r.there
                    );
                }
            }
        }
    }

    #[test]
    fn a_target_faster_than_the_limits_is_followed_within_them() {
        for rate in [5.0, 20.0, 50.0] {
            let cfg = TrajectoryConfig::new(vec![0.8; 2], vec![2.0; 2], 1.0 / rate);
            for hz in [0.1, 0.5, 2.0] {
                let sway = |t: f64| (std::f64::consts::TAU * hz * t).sin();
                let square = |t: f64| if (t * hz) as i64 % 2 == 0 { 1.0 } else { -1.0 };
                for r in [ride(rate, 20.0, &cfg, sway), ride(rate, 20.0, &cfg, square)] {
                    assert!(
                        r.v < 1.02 && r.a < 1.05,
                        "rate {rate} hz {hz}: {} {}",
                        r.v,
                        r.a
                    );
                }
            }
        }
    }

    #[test]
    fn bad_input_is_refused() {
        let cfg = cfg();
        let hold = Trajectory::hold(&[0.0; 2], &cfg).unwrap();
        let nan = hold.update(&[f64::NAN, 0.0], 0.0, &[0.0; 2], None, &cfg);
        assert_eq!(nan, Err(TrajectoryError::NonFinite("q_target")));
        assert!(hold.update(&[0.0; 3], 0.0, &[0.0; 2], None, &cfg).is_err());
        assert!(
            TrajectoryConfig::new(vec![0.0], vec![1.0], 0.1)
                .validate()
                .is_err()
        );
    }
}
