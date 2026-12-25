//! From a pose of the tip to the joints that bring it there.
//!
//! Five joints place the tip, so of a position and an orientation only the
//! position can be had for certain. It comes first; the two degrees of freedom
//! that are left turn the tip as far towards the wanted orientation as they
//! can, or without one, keep the arm near its rest pose.

use nalgebra::{Matrix3, Matrix3x5, SVector, UnitQuaternion, Vector3};

use crate::fk::{ArmFk, JointVec, N_POSITIONING, TipModel};

type Joints = SVector<f64, N_POSITIONING>;

/// Close enough to stop.
const TOLERANCE_M: f64 = 1e-5;
const TOLERANCE_RAD: f64 = 1e-3;
const ITERATIONS: usize = 200;
/// Without this much progress for so many iterations, there is no more to come.
const STALL_RATIO: f64 = 1e-3;
const STALL_ITERATIONS: usize = 8;
/// Longest joint step, so that the linearisation still means something.
const MAX_STEP_RAD: f64 = 0.2;
/// Keeps steps small near a stretched-out arm.
const DAMPING: f64 = 0.01;
/// Part of the way to the rest pose per iteration.
const REST_GAIN: f64 = 0.1;
/// What a metre off counts for, in radians off.
const RAD_PER_M: f64 = 1000.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TipTarget {
    /// Arm frame, metres.
    pub position: Vector3<f64>,
    pub orientation: Option<UnitQuaternion<f64>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Solution {
    pub q: JointVec,
    /// From the target to where `q` puts the tip.
    pub error_m: f64,
    /// `None` when no orientation was asked for.
    pub error_rad: Option<f64>,
}

/// Damped least squares within joint limits.
#[derive(Debug, Clone)]
pub struct Ik {
    fk: ArmFk,
    lower: Joints,
    upper: Joints,
    rest: Joints,
}

impl Ik {
    pub fn new(fk: ArmFk, lower: JointVec, upper: JointVec, rest: JointVec) -> Self {
        Self {
            fk,
            lower: lower.into(),
            upper: upper.into(),
            rest: rest.into(),
        }
    }

    /// The best pose found from `seed` on, which is close to the target or, when
    /// that is out of reach, to the point of the reach nearest to it.
    ///
    /// Start from the last solution, so that a target that moves a little moves
    /// the joints a little.
    pub fn solve(&self, target: &TipTarget, seed: &JointVec) -> Solution {
        let mut x = self.clamped(&(*seed).into());
        let mut best = self.judge(target, &x);
        let mut stalled = 0;
        for _ in 0..ITERATIONS {
            let position = best.error_m <= TOLERANCE_M;
            if position && best.error_rad.is_none_or(|e| e <= TOLERANCE_RAD) {
                break;
            }
            x = self.clamped(&(x + self.step(target, &x)));
            let now = self.judge(target, &x);
            let progress = badness(&now) < badness(&best) * (1.0 - STALL_RATIO);
            if badness(&now) < badness(&best) {
                best = now;
            }
            stalled = if progress { 0 } else { stalled + 1 };
            if stalled >= STALL_ITERATIONS {
                break;
            }
        }
        best
    }

    fn clamped(&self, x: &Joints) -> Joints {
        x.zip_zip_map(&self.lower, &self.upper, |x, l, u| x.clamp(l, u))
    }

    fn judge(&self, target: &TipTarget, x: &Joints) -> Solution {
        let q: JointVec = (*x).into();
        let pose = self.fk.pose(&q);
        Solution {
            q,
            error_m: (target.position - pose.translation.vector).norm(),
            error_rad: (target.orientation).map(|o| o.angle_to(&pose.rotation)),
        }
    }

    fn step(&self, target: &TipTarget, x: &Joints) -> Joints {
        let q: JointVec = (*x).into();
        let pose = self.fk.pose(&q);
        let off = target.position - pose.translation.vector;
        let turn = target
            .orientation
            .map(|o| (o * pose.rotation.inverse()).scaled_axis());
        let (linear, angular) = (self.fk.jacobian(&q), self.fk.angular_jacobian(&q));

        // A joint that is at its limit and would go on past it takes no part,
        // so that the others make up for it.
        let mut free = Joints::repeat(1.0);
        loop {
            let mask = Matrix3x5::from_fn(|_, i| free[i]);
            let j = linear.component_mul(&mask);
            let mut step = damped(&j, &off);
            let rest = match &turn {
                Some(turn) => {
                    let j_turn = angular.component_mul(&mask);
                    let j_free = j_turn - j_turn * inverse(&j) * j;
                    damped(&j_free, &(turn - j_turn * step))
                }
                None => (self.rest - x).component_mul(&free) * REST_GAIN,
            };
            // Undamped, or this would pull at the position.
            step += rest - inverse(&j) * (j * rest);
            let longest = step.amax();
            if longest > MAX_STEP_RAD {
                step *= MAX_STEP_RAD / longest;
            }
            let blocked = |i: usize| {
                free[i] > 0.0
                    && ((x[i] <= self.lower[i] && step[i] < 0.0)
                        || (x[i] >= self.upper[i] && step[i] > 0.0))
            };
            let blocked: Vec<_> = (0..N_POSITIONING).filter(|&i| blocked(i)).collect();
            if blocked.is_empty() {
                return step;
            }
            for i in blocked {
                free[i] = 0.0;
            }
        }
    }
}

/// Position first: an orientation is worth no more than a millimetre or so.
fn badness(s: &Solution) -> f64 {
    let off = (s.error_m - TOLERANCE_M).max(0.0) * RAD_PER_M;
    match s.error_rad {
        Some(turned) => off + turned,
        None => s.error_m,
    }
}

/// `j⁺ e`, with small steps where `j` is nearly singular.
fn damped(j: &Matrix3x5<f64>, e: &Vector3<f64>) -> Joints {
    let a = j * j.transpose() + Matrix3::identity() * DAMPING.powi(2);
    a.cholesky()
        .map_or(Joints::zeros(), |a| j.transpose() * a.solve(e))
}

/// `j⁺`
fn inverse(j: &Matrix3x5<f64>) -> nalgebra::Matrix5x3<f64> {
    let a = j * j.transpose() + Matrix3::identity() * 1e-9;
    a.try_inverse()
        .map_or(nalgebra::Matrix5x3::zeros(), |a| j.transpose() * a)
}

#[cfg(test)]
mod tests {
    use super::*;

    const URDF: &str = include_str!("../../../assets/urdf/SO101/so101_new_calib.urdf");
    const LOWER: JointVec = [-1.92, -3.32, -0.174, -1.66, -2.79];
    const UPPER: JointVec = [1.92, 0.174, 3.1, 1.66, 2.79];
    const READY: JointVec = [0.0, -1.57, 1.57, 0.0, 0.0];

    fn fk() -> ArmFk {
        ArmFk::from_urdf(URDF, [0.0; 5]).unwrap()
    }

    fn ik() -> Ik {
        Ik::new(fk(), LOWER, UPPER, READY)
    }

    fn at(position: Vector3<f64>) -> TipTarget {
        TipTarget {
            position,
            orientation: None,
        }
    }

    /// Poses all over the joint range, the same every time.
    fn poses(n: u64) -> impl Iterator<Item = JointVec> {
        let mut state = 1_u64;
        let mut random = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1_u64 << 31) as f64
        };
        (0..n).map(move |_| std::array::from_fn(|i| LOWER[i] + random() * (UPPER[i] - LOWER[i])))
    }

    fn within_limits(q: &JointVec) -> bool {
        (0..5).all(|i| (LOWER[i]..=UPPER[i]).contains(&q[i]))
    }

    #[test]
    fn whatever_the_arm_can_reach_is_found_from_nearby() {
        for q in poses(500) {
            let seed = std::array::from_fn(|i| q[i] + 0.1 * (i as f64 - 2.0));
            let s = ik().solve(&at(fk().tip(&q)), &seed);
            assert!(s.error_m <= 1e-4, "{q:?}: {s:?}");
            assert!((fk().tip(&s.q) - fk().tip(&q)).norm() - s.error_m < 1e-9);
            assert!(within_limits(&s.q));
        }
    }

    #[test]
    fn a_moving_target_moves_the_joints_smoothly_and_back_to_where_they_were() {
        let (ik, p0) = (ik(), fk().tip(&READY));
        let mut q = READY;
        for k in 0..=400 {
            let a = std::f64::consts::TAU * f64::from(k) / 200.0;
            let p = p0 + Vector3::new(0.0, 0.06 * a.sin(), 0.03 * (2.0 * a).sin());
            let s = ik.solve(&at(p), &q);
            assert!(s.error_m <= TOLERANCE_M);
            assert!(
                (0..5).all(|i| (s.q[i] - q[i]).abs() < 0.03),
                "a jump at {k}"
            );
            q = s.q;
        }
        assert!((0..5).all(|i| (q[i] - READY[i]).abs() < 0.02), "{q:?}");
    }

    #[test]
    fn out_of_reach_the_arm_stretches_towards_the_target() {
        let s = ik().solve(&at(Vector3::new(1.0, 0.0, 0.1)), &READY);
        let tip = fk().tip(&s.q);
        assert!(tip.x > 0.4 && tip.y.abs() < 0.02, "{tip}");
        assert!((s.error_m - (Vector3::new(1.0, 0.0, 0.1) - tip).norm()).abs() < 1e-9);
        assert!(within_limits(&s.q));
    }

    #[test]
    fn a_joint_at_its_limit_leaves_the_rest_to_the_others() {
        let mut seed = READY;
        seed[0] = UPPER[0];
        // The way there is to pan further, which it cannot.
        let target = fk().tip(&seed) + Vector3::new(-0.03, 0.0, 0.02);
        let s = ik().solve(&at(target), &seed);
        assert!(within_limits(&s.q) && s.error_m < 0.03, "{s:?}");
    }

    #[test]
    fn an_orientation_the_arm_can_have_is_had() {
        for q in poses(200) {
            let pose = fk().pose(&q);
            let target = TipTarget {
                position: pose.translation.vector,
                orientation: Some(pose.rotation),
            };
            let seed = std::array::from_fn(|i| q[i] + 0.05 * (i as f64 - 2.0));
            let s = ik().solve(&target, &seed);
            assert!(
                s.error_m < 1e-4 && s.error_rad.unwrap() < 0.01,
                "{q:?}: {s:?}"
            );
        }
    }

    #[test]
    fn an_orientation_it_cannot_have_does_not_cost_it_the_position() {
        let position = fk().tip(&READY) + Vector3::new(0.0, 0.05, 0.0);
        let sideways = UnitQuaternion::from_euler_angles(0.3, 0.2, 1.5);
        let target = TipTarget {
            position,
            orientation: Some(sideways),
        };
        let s = ik().solve(&target, &READY);
        assert!(s.error_m < 1e-4 && s.error_rad.unwrap() > 0.1, "{s:?}");
    }
}
