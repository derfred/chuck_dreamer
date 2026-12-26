//! Constrains the trajectory's reference before it reaches the servos.

use thiserror::Error;

use crate::fk::TipModel;
use crate::state::ControlState;
use crate::workspace::{WorkspaceError, WorkspaceLimit, WorkspaceLimiter};

#[derive(Debug, Error, PartialEq)]
#[error("invalid safety config: {0}")]
pub struct SafetyConfigError(&'static str);

/// What limiting did to one tick's command, for telemetry.
#[derive(Debug, Clone, PartialEq)]
pub struct Limits {
    pub clamped: bool,
    /// `None` without a workspace envelope.
    pub workspace: Option<WorkspaceLimit>,
}

#[derive(Debug, Clone)]
pub struct SafetyLimiter<M> {
    lower: Vec<f64>,
    upper: Vec<f64>,
    v_max: Vec<f64>,
    /// Longest measurement age the arm may keep moving on.
    stale_hold_s: f64,
    workspace: Option<WorkspaceLimiter<M>>,
}

impl<M: TipModel> SafetyLimiter<M> {
    /// Joint bounds may be infinite; everything else must be finite.
    pub fn new(
        lower: Vec<f64>,
        upper: Vec<f64>,
        v_max: Vec<f64>,
        stale_hold_s: f64,
        workspace: Option<WorkspaceLimiter<M>>,
    ) -> Result<Self, SafetyConfigError> {
        if lower.len() != upper.len() || lower.len() != v_max.len() {
            return Err(SafetyConfigError("lower, upper and v_max differ in length"));
        }
        // Written so that a NaN bound fails it.
        if !lower.iter().zip(&upper).all(|(l, u)| l <= u) {
            return Err(SafetyConfigError("a joint's lower bound exceeds its upper"));
        }
        if !v_max.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(SafetyConfigError("v_max must be positive and finite"));
        }
        if !(stale_hold_s.is_finite() && stale_hold_s >= 0.0) {
            return Err(SafetyConfigError("stale_hold_s must be >= 0"));
        }
        Ok(Self {
            lower,
            upper,
            v_max,
            stale_hold_s,
            workspace,
        })
    }

    /// The same without its envelope.
    pub fn unbounded(mut self) -> Self {
        self.workspace = None;
        self
    }

    pub fn n_joints(&self) -> usize {
        self.lower.len()
    }

    /// How far outside the envelope the arm is at `q`, metres; 0.0 when inside
    /// or without an envelope.
    pub fn outside_by(&self, q: &[f64]) -> f64 {
        self.workspace.as_ref().map_or(0.0, |w| w.outside_at(q))
    }

    /// Whether the arm may start from `q`: a tip outside by more than the
    /// tolerance would e-stop on the first tick.
    pub fn breached_at(&self, q: &[f64]) -> bool {
        self.workspace.as_ref().is_some_and(|w| w.breached_at(q))
    }

    /// The command to send for the reference `q_ref`, given the measurement.
    ///
    /// The caller must check `limits.workspace` for a breach, in which case
    /// nothing may be written.
    pub fn limit(
        &self,
        state: &ControlState,
        q_ref: &[f64],
    ) -> Result<(Vec<f64>, Limits), WorkspaceError> {
        let mut q: Vec<f64> = q_ref
            .iter()
            .zip(self.lower.iter().zip(&self.upper))
            .map(|(q, (&l, &u))| q.clamp(l, u))
            .collect();
        let mut clamped = q != q_ref;

        if state.stale() {
            // Trust the measurement only as far as the arm can have moved since
            // it was taken. The cap makes a starved loop converge to a hold
            // instead of drifting on open-loop.
            let age = state.q_age.min(self.stale_hold_s).max(0.0);
            for (q, (&m, &v)) in q.iter_mut().zip(state.q.iter().zip(&self.v_max)) {
                *q = q.clamp(m - v * age, m + v * age);
            }
        }

        // Last, because it judges where the tip ends up and so must see the
        // command the joint-space limits have settled on.
        let workspace = match &self.workspace {
            None => None,
            Some(ws) => {
                let (limited, info) = ws.limit(&state.q, &q)?;
                q = limited;
                clamped |= info.scale < 1.0;
                Some(info)
            }
        };
        Ok((q, Limits { clamped, workspace }))
    }

    /// `q_cmd`, or as much of the way to it from `q_last` as `dt` seconds at
    /// the velocity limits allow; `None` if it is not further than that.
    ///
    /// The planner keeps to the limits by itself. This also holds for what the
    /// clamps above do to its reference, and for its mistakes. The step is
    /// scaled as a whole, so that the arm stays on the line between the two; if
    /// that line leads out of the envelope, it stays where it was.
    pub fn slowed(&self, q_last: &[f64], q_cmd: &[f64], dt: f64) -> Option<Vec<f64>> {
        let reach = dt.max(0.0) * SPEED_MARGIN;
        let scale = (q_cmd.iter().zip(q_last))
            .zip(&self.v_max)
            .map(|((c, l), v)| v * reach / (c - l).abs())
            .fold(1.0, f64::min);
        if scale >= 1.0 {
            return None;
        }
        let step = |(c, l): (&f64, &f64)| l + scale * (c - l);
        let q: Vec<f64> = q_cmd.iter().zip(q_last).map(step).collect();
        let allowed = self.outside_by(q_last).max(self.outside_by(q_cmd));
        Some(if self.outside_by(&q) > allowed {
            q_last.to_vec()
        } else {
            q
        })
    }
}

/// The planner checks its limits at samples, and may be this much over them in
/// between. Slowing it down for that would only make for a rougher motion.
const SPEED_MARGIN: f64 = 1.02;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fk::ArmFk;
    use crate::state::faults;

    fn limiter() -> SafetyLimiter<ArmFk> {
        SafetyLimiter::new(vec![-2.0; 6], vec![2.0; 6], vec![1.5; 6], 0.1, None).unwrap()
    }

    fn state(q_age: f64, faults: u32) -> ControlState {
        ControlState {
            q_age,
            faults,
            ..ControlState::at(0.0, vec![0.0; 6])
        }
    }

    fn limit(state: &ControlState, q_ref: f64) -> (Vec<f64>, Limits) {
        limiter().limit(state, &[q_ref; 6]).unwrap()
    }

    #[test]
    fn the_joint_envelope_clamps_and_a_reference_inside_passes() {
        let (q, l) = limit(&state(0.0, 0), 9.0);
        assert!(q == [2.0; 6] && l.clamped);
        let (q, l) = limit(&state(0.0, 0), 0.5);
        assert!(q == [0.5; 6] && !l.clamped);
    }

    #[test]
    fn a_stale_measurement_bounds_the_command_by_its_age() {
        let (q, _) = limit(&state(0.010, faults::READ_STARVED), 1.0);
        assert!(q.iter().all(|q| (q - 0.015).abs() < 1e-15));
    }

    #[test]
    fn the_stale_envelope_is_capped() {
        let (q, _) = limit(&state(10.0, faults::STALE_Q), 2.0);
        assert!(q.iter().all(|q| (q - 0.15).abs() < 1e-15));
    }

    #[test]
    fn health_faults_do_not_shrink_the_envelope() {
        // Whether a servo is hot says nothing about whether q can be trusted.
        let (q, _) = limit(&state(0.0, faults::OVER_TEMP), 1.0);
        assert_eq!(q, [1.0; 6]);
    }

    #[test]
    fn a_jump_is_slowed_to_the_velocity_limit_and_keeps_its_direction() {
        let l = limiter();
        let last = [0.0; 6];
        let step = 1.5 * 0.02 * SPEED_MARGIN;
        let mut to = [0.0; 6];
        (to[0], to[1]) = (1.0, -0.5);
        let q = l.slowed(&last, &to, 0.02).unwrap();
        assert!((q[0] - step).abs() < 1e-12 && (q[1] + step / 2.0).abs() < 1e-12);
        assert_eq!(l.slowed(&last, &[0.03; 6], 0.02), None);
        assert_eq!(l.slowed(&last, &last, 0.0), None);
        assert_eq!(l.slowed(&last, &to, 0.0).unwrap(), last);
    }

    #[test]
    fn bad_bounds_are_refused() {
        let new = |l, u| SafetyLimiter::<ArmFk>::new(vec![l], vec![u], vec![1.0], 0.1, None);
        assert!(new(f64::NEG_INFINITY, f64::INFINITY).is_ok());
        assert!(new(1.0, 0.0).is_err() && new(f64::NAN, 0.0).is_err());
    }
}
