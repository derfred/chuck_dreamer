//! Cartesian workspace envelope: scales joint commands so the tip decelerates
//! to a stop short of the wall, and reports when it is measured outside.
//!
//! The envelope is a union of convex pieces: a box, and maybe a corridor from
//! one of its faces to a rest pose outside it.

use nalgebra::{DVector, Matrix3x5, Vector3};
use thiserror::Error;

use crate::all_finite;
use crate::fk::{N_POSITIONING, TipModel, positioning};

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

/// One side of an axis-aligned box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Face {
    axis: usize,
    upper: bool,
}

/// By name, the floor last.
const FACES: [(&str, Face); 6] = {
    const fn face(axis: usize, upper: bool) -> Face {
        Face { axis, upper }
    }
    [
        ("x-", face(0, false)),
        ("x+", face(0, true)),
        ("y-", face(1, false)),
        ("y+", face(1, true)),
        ("z+", face(2, true)),
        ("z-", face(2, false)),
    ]
};

impl Face {
    pub fn named(name: &str) -> Option<Self> {
        FACES.iter().find(|(n, _)| *n == name).map(|(_, f)| *f)
    }

    pub fn name(self) -> &'static str {
        let named = FACES.iter().find(|(_, f)| *f == self);
        named.map_or("", |(n, _)| n)
    }

    /// The face of the box that `p` is furthest beyond; the floor only if
    /// there is no other. `None` when `p` is inside.
    pub fn towards(lower: [f64; 3], upper: [f64; 3], p: &Vector3<f64>) -> Option<Self> {
        let beyond = |f: &Face| f.wall(lower, upper).beyond(p);
        let floor = FACES[5].1;
        (FACES[..5].iter().map(|(_, f)| *f))
            .filter(|f| beyond(f) > 0.0)
            .max_by(|a, b| beyond(a).total_cmp(&beyond(b)))
            .or((beyond(&floor) > 0.0).then_some(floor))
    }

    fn wall(self, lower: [f64; 3], upper: [f64; 3]) -> Wall {
        let n = Vector3::ith(self.axis, 1.0);
        let (normal, offset) = if self.upper {
            (n, upper[self.axis])
        } else {
            (-n, -lower[self.axis])
        };
        Wall {
            normal,
            offset,
            open: false,
        }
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
        Self::new(FACES.map(|(_, f)| f.wall(lower, upper)).to_vec())
    }

    /// A box, and a corridor from one of its faces to a cube around the tip's
    /// rest position, which lies beyond that face.
    ///
    /// The corridor is the convex hull of the face and the cube, cut at the
    /// face, so it adds only space outside the box. The tip passes the face at
    /// speed. The cube of half-width `radius_m` leaves room for the difference
    /// between the measured and the configured rest pose, and for the arc of a
    /// move that is straight in the joints.
    pub fn box_with_corridor(
        lower: [f64; 3],
        upper: [f64; 3],
        face: Face,
        home: &Vector3<f64>,
        radius_m: f64,
    ) -> Result<Vec<Self>, WorkspaceError> {
        let err = |msg| Err(WorkspaceError::Config(msg));
        let mut inside = Self::from_box(lower, upper)?;
        if !(radius_m.is_finite() && radius_m > 0.0) {
            return err("the corridor needs a positive radius");
        }
        let entry = face.wall(lower, upper);
        if home.iter().any(|x| x.is_nan()) || entry.beyond(home) <= 0.0 {
            return err("the rest position is not beyond the corridor's face");
        }
        for w in &mut inside.walls {
            w.open = w.normal == entry.normal;
        }
        let corners = |lower: [f64; 3], upper: [f64; 3]| {
            (0..8).map(move |i| {
                Vector3::from_fn(|axis, _| {
                    if i >> axis & 1 == 1 {
                        upper[axis]
                    } else {
                        lower[axis]
                    }
                })
            })
        };
        let of_face = corners(lower, upper).filter(|p| entry.beyond(p).abs() < COPLANAR_M);
        let cube = corners(
            std::array::from_fn(|i| home[i] - radius_m),
            std::array::from_fn(|i| home[i] + radius_m),
        );
        let points: Vec<_> = of_face.chain(cube).collect();
        let cut = Wall {
            normal: -entry.normal,
            offset: -entry.offset,
            open: true,
        };
        let mut walls: Vec<_> = (hull(&points).into_iter())
            .filter(|w| !same_plane(w, &cut))
            .collect();
        walls.push(cut);
        Ok(vec![inside, Self::new(walls)?])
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

/// Points closer than this to a plane are on it.
const COPLANAR_M: f64 = 1e-9;

fn same_plane(a: &Wall, b: &Wall) -> bool {
    (a.normal - b.normal).norm() < 1e-6 && (a.offset - b.offset).abs() < 1e-6
}

/// The walls of the convex hull of a few points, by trying every plane through
/// three of them.
fn hull(points: &[Vector3<f64>]) -> Vec<Wall> {
    let mut walls: Vec<Wall> = Vec::new();
    for (i, a) in points.iter().enumerate() {
        for (j, b) in points.iter().enumerate().skip(i + 1) {
            for c in &points[j + 1..] {
                let Some(normal) = (b - a).cross(&(c - a)).try_normalize(1e-12) else {
                    continue;
                };
                for normal in [normal, -normal] {
                    let wall = Wall {
                        normal,
                        offset: normal.dot(a),
                        open: false,
                    };
                    if points.iter().all(|p| wall.beyond(p) < COPLANAR_M)
                        && !walls.iter().any(|w| same_plane(w, &wall))
                    {
                        walls.push(wall);
                    }
                }
            }
        }
    }
    walls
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
    use crate::fk::JointVec;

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

    /// A rest position left of the unit box and above its middle.
    fn with_corridor() -> WorkspaceLimiter<Planar> {
        let home = Vector3::new(-0.5, 0.5, 0.8);
        let face = Face::towards([0.0; 3], [1.0; 3], &home).unwrap();
        assert_eq!(face.name(), "x-");
        let pieces = ConvexPiece::box_with_corridor([0.0; 3], [1.0; 3], face, &home, 0.05).unwrap();
        WorkspaceLimiter::new(Planar, pieces, limiter().cfg).unwrap()
    }

    #[test]
    fn the_corridor_joins_the_rest_position_and_adds_nothing_to_the_box() {
        let l = with_corridor();
        let outside = |x, y, z| l.outside_by(&Vector3::new(x, y, z));
        assert_eq!(outside(-0.5, 0.5, 0.8), 0.0);
        assert_eq!(outside(-0.55, 0.45, 0.85), 0.0);
        assert!((outside(-0.56, 0.5, 0.8) - 0.01).abs() < 1e-9);
        // Halfway it is half as wide as the face, and a little more.
        assert_eq!(outside(-0.25, 0.27, 0.5), 0.0);
        assert!(outside(-0.25, 0.2, 0.5) > 0.0);
        // Next to the face, and beyond the other ones.
        assert!(outside(-0.01, 1.01, 0.5) > 0.0);
        assert!((outside(0.5, 0.5, 1.02) - 0.02).abs() < 1e-9);
        assert!((outside(1.03, 0.5, 0.5) - 0.03).abs() < 1e-9);
    }

    #[test]
    fn the_tip_passes_the_face_at_speed_and_nothing_else() {
        let l = with_corridor();
        let at = |x, y| [x, y, 0.7, 0.0, 0.0, 0.0];
        let scale = |from: [f64; 6], to: [f64; 6]| l.limit(&from, &to).unwrap().1.scale;
        assert_eq!(scale(at(0.01, 0.5), at(-0.01, 0.5)), 1.0);
        assert_eq!(scale(at(-0.01, 0.5), at(0.01, 0.5)), 1.0);
        assert!(scale(at(-0.2, 0.8), at(-0.2, 0.85)) < 0.3);
        assert!(scale(at(0.99, 0.5), at(1.01, 0.5)) < 0.1);
    }

    #[test]
    fn a_corridor_goes_out_by_the_floor_only_if_it_must() {
        let face =
            |x, z| Face::towards([0.0; 3], [1.0; 3], &Vector3::new(x, 0.5, z)).map(Face::name);
        assert_eq!(face(0.5, 0.5), None);
        assert_eq!(face(-0.1, -0.4), Some("x-"));
        assert_eq!(face(0.5, -0.4), Some("z-"));
        assert_eq!(face(1.2, 1.3), Some("z+"));
        let up = Face::named("z+").unwrap();
        let home = Vector3::new(-0.1, 0.5, 0.5);
        assert!(ConvexPiece::box_with_corridor([0.0; 3], [1.0; 3], up, &home, 0.05).is_err());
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
