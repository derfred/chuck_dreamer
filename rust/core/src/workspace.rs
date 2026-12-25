//! Cartesian workspace envelope: scales joint commands so the tip decelerates
//! to a stop short of the wall, and reports when it is measured outside.
//!
//! The envelope is a union of convex pieces.

use nalgebra::{DVector, Matrix3x5, Vector3};
use thiserror::Error;

use crate::all_finite;
use crate::fk::{JointVec, N_POSITIONING, TipModel};

#[derive(Debug, Error, PartialEq)]
pub enum WorkspaceError {
    #[error("invalid workspace envelope: {0}")]
    Config(&'static str),
    #[error("q_meas has {meas} joints and q_cmd {cmd}")]
    JointCount { meas: usize, cmd: usize },
    #[error("{0} contains a non-finite value")]
    NonFinite(&'static str),
}

/// One wall, `normal . p <= offset`, with a unit outward normal.
#[derive(Debug, Clone, PartialEq)]
pub struct Wall {
    pub normal: Vector3<f64>,
    pub offset: f64,
    /// An interface to another piece rather than a hazard: it bounds
    /// membership, but is neither ramped nor inset.
    pub open: bool,
}

impl Wall {
    /// How far `p` is beyond the wall (negative: inside), metres.
    fn beyond(&self, p: &Vector3<f64>) -> f64 {
        self.normal.dot(p) - self.offset
    }

    fn excess(&self, p: &Vector3<f64>, inset: f64) -> f64 {
        self.beyond(p) + if self.open { 0.0 } else { inset }
    }
}

/// One convex part of the envelope; never empty.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvexPiece {
    walls: Vec<Wall>,
}

impl ConvexPiece {
    pub fn new(walls: Vec<Wall>) -> Result<Self, WorkspaceError> {
        if walls.is_empty() {
            return Err(WorkspaceError::Config("a piece has no walls"));
        }
        if walls.iter().any(|w| !w.offset.is_finite()) {
            return Err(WorkspaceError::Config("a wall offset is not finite"));
        }
        // Written so that a NaN normal fails it.
        if !walls.iter().all(|w| (w.normal.norm() - 1.0).abs() < 1e-6) {
            return Err(WorkspaceError::Config("a wall normal is not a unit vector"));
        }
        Ok(Self { walls })
    }

    /// An axis-aligned box.
    pub fn from_box(lower: [f64; 3], upper: [f64; 3]) -> Result<Self, WorkspaceError> {
        // Written so that a NaN corner fails it.
        if !lower.iter().zip(&upper).all(|(l, u)| l < u) {
            return Err(WorkspaceError::Config("the box has no volume"));
        }
        let wall = |normal, offset| Wall {
            normal,
            offset,
            open: false,
        };
        Self::new(
            (0..3)
                .flat_map(|axis| {
                    let n = Vector3::ith(axis, 1.0);
                    [wall(-n, -lower[axis]), wall(n, upper[axis])]
                })
                .collect(),
        )
    }

    /// The wall `p` is furthest beyond once closed walls are inset, and by how
    /// much. The first one wins a tie.
    fn worst(&self, p: &Vector3<f64>, inset: f64) -> (f64, &Wall) {
        let mut worst = (self.walls[0].excess(p, inset), &self.walls[0]);
        for w in &self.walls[1..] {
            let e = w.excess(p, inset);
            if e > worst.0 {
                worst = (e, w);
            }
        }
        worst
    }

    /// Largest wall violation; 0.0 when inside.
    fn outside_by(&self, p: &Vector3<f64>) -> f64 {
        self.worst(p, 0.0).0.max(0.0)
    }
}

/// What the limiter did to one tick's command.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkspaceLimit {
    /// 1.0 = untouched, 0.0 = fully held.
    pub scale: f64,
    /// How far the measured tip is outside the envelope, metres.
    pub breach_m: f64,
    /// Whether that is further than the tolerance: the caller must e-stop.
    pub breached: bool,
    /// Measured tip, arm frame, metres.
    pub ee_pos: Vector3<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LimiterConfig {
    /// Width of the slowdown ramp inside each wall.
    pub margin_m: f64,
    /// How far inside each closed wall the ramp brings the tip to rest.
    pub inset_m: f64,
    /// How far outside the measured tip may be before it is a breach.
    pub breach_tol_m: f64,
    /// Halvings tried before a command is replaced by a hold.
    pub verify_iters: usize,
}

const PULL_IN_ITERS: usize = 3;

#[derive(Debug, Clone)]
pub struct WorkspaceLimiter<M> {
    model: M,
    pieces: Vec<ConvexPiece>,
    cfg: LimiterConfig,
}

impl<M: TipModel> WorkspaceLimiter<M> {
    pub fn new(
        model: M,
        pieces: Vec<ConvexPiece>,
        cfg: LimiterConfig,
    ) -> Result<Self, WorkspaceError> {
        let err = |msg| Err(WorkspaceError::Config(msg));
        if pieces.is_empty() {
            return err("no pieces");
        }
        if !(cfg.margin_m.is_finite() && cfg.margin_m > 0.0) {
            return err("margin_m must be positive");
        }
        if !(cfg.inset_m.is_finite() && cfg.inset_m >= 0.0) {
            return err("inset_m must be >= 0");
        }
        if !(cfg.breach_tol_m.is_finite() && cfg.breach_tol_m >= 0.0) {
            return err("breach_tol_m must be >= 0");
        }
        Ok(Self { model, pieces, cfg })
    }

    /// How far `p` is outside the envelope; 0.0 when inside.
    pub fn outside_by(&self, p: &Vector3<f64>) -> f64 {
        min(self.pieces.iter().map(|pc| pc.outside_by(p)))
    }

    pub fn outside_at(&self, q: &[f64]) -> f64 {
        self.outside_by(&self.tip(q))
    }

    pub fn breached_at(&self, q: &[f64]) -> bool {
        self.outside_at(q) > self.cfg.breach_tol_m
    }

    /// Constrain `q_cmd`, given where the arm actually is.
    ///
    /// The step `q_cmd - q_meas` is scaled as a whole, so the path keeps its
    /// direction and the commanded speed tapers to zero just inside the wall.
    /// Outside the envelope the returned command holds position.
    pub fn limit(
        &self,
        q_meas: &[f64],
        q_cmd: &[f64],
    ) -> Result<(Vec<f64>, WorkspaceLimit), WorkspaceError> {
        if q_meas.len() != q_cmd.len() {
            return Err(WorkspaceError::JointCount {
                meas: q_meas.len(),
                cmd: q_cmd.len(),
            });
        }
        for (name, q) in [("q_meas", q_meas), ("q_cmd", q_cmd)] {
            if !all_finite(q) {
                return Err(WorkspaceError::NonFinite(name));
            }
        }

        let p = self.tip(q_meas);
        let breach_m = self.outside_by(&p);
        let breached = breach_m > self.cfg.breach_tol_m;
        let report = |scale| WorkspaceLimit {
            scale,
            breach_m,
            breached,
            ee_pos: p,
        };
        if breached {
            return Ok((q_meas.to_vec(), report(0.0)));
        }
        let step: Vec<f64> = q_cmd.iter().zip(q_meas).map(|(c, m)| c - m).collect();
        if step.iter().all(|&d| d == 0.0) {
            return Ok((q_cmd.to_vec(), report(1.0)));
        }

        // First-order Cartesian step. Where pieces join, the most permissive wins.
        let dp =
            self.model.jacobian(&positioning(q_meas)) * nalgebra::Vector5::from(positioning(&step));
        let scale = self
            .pieces
            .iter()
            .filter(|pc| pc.outside_by(&p) <= self.cfg.breach_tol_m)
            .map(|pc| self.scale_for(pc, &p, &dp))
            .fold(0.0, f64::max);
        let scale = self.verified(q_meas, &step, scale, self.excess(&p));
        Ok((self.pulled_in(advance(q_meas, &step, scale)), report(scale)))
    }

    fn tip(&self, q: &[f64]) -> Vector3<f64> {
        self.model.tip(&positioning(q))
    }

    /// How far `p` is outside the inset envelope (negative: inside).
    fn excess(&self, p: &Vector3<f64>) -> f64 {
        min(self.pieces.iter().map(|pc| pc.worst(p, self.cfg.inset_m).0))
    }

    /// Largest `s` in [0, 1] with `p + s*dp` inside the piece's ramped walls.
    ///
    /// The outward part of the step may cover at most the distance left to
    /// each closed wall's inset line, damped by `d / margin` within the margin.
    /// The damping makes this a velocity limit rather than a position clip.
    fn scale_for(&self, piece: &ConvexPiece, p: &Vector3<f64>, dp: &Vector3<f64>) -> f64 {
        let mut scale = 1.0_f64;
        for w in piece.walls.iter().filter(|w| !w.open) {
            let outward = w.normal.dot(dp);
            if outward > 0.0 {
                let d = (-w.excess(p, self.cfg.inset_m)).max(0.0);
                let budget = d * (d / self.cfg.margin_m).min(1.0);
                scale = scale.min(budget / outward);
            }
        }
        scale
    }

    /// `scale`, halved until the scaled command's actual FK is acceptable:
    /// inside the inset envelope, or no further out than the tip is now.
    ///
    /// The Jacobian is only exact in the limit, so a large joint step can
    /// curve out of an envelope its linear prediction stays inside.
    fn verified(&self, q_meas: &[f64], step: &[f64], mut scale: f64, excess_now: f64) -> f64 {
        let bound = excess_now.max(0.0) + 1e-12;
        for _ in 0..self.cfg.verify_iters {
            if scale <= 0.0 || self.excess(&self.tip(&advance(q_meas, step, scale))) <= bound {
                return scale;
            }
            scale *= 0.5;
        }
        0.0
    }

    /// `q`, moved inward onto the inset envelope if its tip lies past it.
    ///
    /// Holding at the measured pose would let sag or encoder noise ratchet the
    /// arm outward tick by tick; commanding the inset line is a fixed point.
    fn pulled_in(&self, q: Vec<f64>) -> Vec<f64> {
        let mut e_best = self.excess(&self.tip(&q));
        let mut best = q.clone();
        let mut cur = q;
        for _ in 0..PULL_IN_ITERS {
            let p = self.tip(&cur);
            let (e, wall) = self.nearest_piece(&p).worst(&p, self.cfg.inset_m);
            if e <= 1e-9 {
                return cur;
            }
            let j = self.model.jacobian(&positioning(&cur));
            let Some(dq) = least_norm_step(&j, &(-(e + 1e-6) * wall.normal)) else {
                return best;
            };
            cur.iter_mut().zip(dq.iter()).for_each(|(q, d)| *q += d);
            let e_cur = self.excess(&self.tip(&cur));
            if e_cur < e_best {
                e_best = e_cur;
                best.clone_from(&cur);
            }
        }
        best
    }

    fn nearest_piece(&self, p: &Vector3<f64>) -> &ConvexPiece {
        let excess = |pc: &ConvexPiece| pc.worst(p, self.cfg.inset_m).0;
        let mut best = &self.pieces[0];
        for pc in &self.pieces[1..] {
            if excess(pc) < excess(best) {
                best = pc;
            }
        }
        best
    }
}

fn min(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(f64::INFINITY, f64::min)
}

/// The positioning joints of `q`, zero-padded if the arm reports fewer.
fn positioning(q: &[f64]) -> JointVec {
    std::array::from_fn(|i| q.get(i).copied().unwrap_or(0.0))
}

fn advance(q: &[f64], step: &[f64], scale: f64) -> Vec<f64> {
    q.iter().zip(step).map(|(q, d)| q + scale * d).collect()
}

/// The smallest joint step with first-order tip displacement `dp`
/// (`pinv(J) * dp`), or `None` if the decomposition fails.
fn least_norm_step(j: &Matrix3x5<f64>, dp: &Vector3<f64>) -> Option<DVector<f64>> {
    let svd = nalgebra::DMatrix::from_column_slice(3, N_POSITIONING, j.as_slice()).svd(true, true);
    let eps = 1e-15 * svd.singular_values.max();
    let dq = svd
        .solve(&DVector::from_column_slice(dp.as_slice()), eps)
        .ok()?;
    all_finite(dq.as_slice()).then_some(dq)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tip is the first three joints, so the Jacobian is the identity.
    struct Planar;

    impl TipModel for Planar {
        fn tip(&self, q: &JointVec) -> Vector3<f64> {
            Vector3::new(q[0], q[1], q[2])
        }
        fn jacobian(&self, _: &JointVec) -> Matrix3x5<f64> {
            Matrix3x5::identity()
        }
    }

    fn unit_box() -> ConvexPiece {
        ConvexPiece::from_box([0.0; 3], [1.0; 3]).unwrap()
    }

    fn limiter() -> WorkspaceLimiter<Planar> {
        let cfg = LimiterConfig {
            margin_m: 0.1,
            inset_m: 0.002,
            breach_tol_m: 0.003,
            verify_iters: 8,
        };
        WorkspaceLimiter::new(Planar, vec![unit_box()], cfg).unwrap()
    }

    fn q(x: f64) -> [f64; 6] {
        [x, 0.5, 0.5, 0.0, 0.0, 0.0]
    }

    #[test]
    fn a_box_needs_volume_and_real_corners() {
        assert!(ConvexPiece::from_box([0.0; 3], [1.0, 0.0, 1.0]).is_err());
        assert!(ConvexPiece::from_box([f64::NAN, 0.0, 0.0], [1.0; 3]).is_err());
    }

    #[test]
    fn free_motion_passes_and_retreat_is_never_slowed() {
        let l = limiter();
        assert_eq!(l.limit(&q(0.5), &q(0.52)).unwrap().1.scale, 1.0);
        assert_eq!(l.limit(&q(0.99), &q(0.90)).unwrap().1.scale, 1.0);
    }

    #[test]
    fn the_tip_converges_on_the_inset_line() {
        let l = limiter();
        let mut at = q(0.5);
        for _ in 0..5000 {
            let (cmd, lim) = l.limit(&at, &q(at[0] + 0.02)).unwrap();
            assert!(!lim.breached && cmd[0] <= 0.998 + 1e-9);
            at.copy_from_slice(&cmd);
        }
        assert!(at[0] > 0.99);
    }

    #[test]
    fn a_breach_holds_and_is_reported() {
        let (cmd, lim) = limiter().limit(&q(1.01), &q(0.5)).unwrap();
        assert_eq!(cmd, q(1.01));
        assert!(lim.breached && (lim.breach_m - 0.01).abs() < 1e-12);
    }

    #[test]
    fn within_the_tolerance_the_tip_is_pulled_back_in() {
        let (cmd, lim) = limiter().limit(&q(1.002), &q(1.05)).unwrap();
        assert!(!lim.breached && lim.scale == 0.0);
        assert!(cmd[0] <= 0.998 + 1e-9);
    }

    #[test]
    fn non_finite_joints_are_an_error_not_inside() {
        let l = limiter();
        let err = Err(WorkspaceError::NonFinite("q_meas"));
        assert_eq!(l.limit(&q(f64::NAN), &q(0.5)), err);
        assert!(l.limit(&q(0.5), &q(f64::INFINITY)).is_err());
    }
}
