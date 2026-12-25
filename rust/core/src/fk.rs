//! Tip position and positional Jacobian of the arm, from its URDF.

use std::collections::HashMap;
use std::path::Path;

use nalgebra::{Isometry3, Matrix3x5, Translation3, Unit, UnitQuaternion, Vector3};
use thiserror::Error;

/// Joints that position the tip; the jaw (joint 6) does not.
pub const N_POSITIONING: usize = 5;

/// The positioning joints, in the order the arm reports them.
pub const JOINT_NAMES: [&str; N_POSITIONING] = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
];

/// The fixed TCP frame hanging off the gripper link.
pub const TIP_LINK: &str = "gripper_frame_link";

pub type JointVec = [f64; N_POSITIONING];

/// The positioning joints of `q`, zero-padded if the arm reports fewer.
pub fn positioning(q: &[f64]) -> JointVec {
    std::array::from_fn(|i| q.get(i).copied().unwrap_or(0.0))
}

/// What the workspace limiter needs of an arm model.
pub trait TipModel {
    /// Tip position, arm frame, metres.
    fn tip(&self, q: &JointVec) -> Vector3<f64>;
    /// d(tip)/d(q), in arm-frame axes.
    fn jacobian(&self, q: &JointVec) -> Matrix3x5<f64>;
}

#[derive(Debug, Error)]
pub enum FkError {
    #[error("cannot read URDF {path}: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("URDF is not valid XML: {0}")]
    Xml(#[from] roxmltree::Error),
    #[error("URDF: {0}")]
    Model(String),
}

/// How a joint moves with its reading.
#[derive(Debug, Clone, Copy)]
struct Motion {
    /// Slot in the joint vector.
    slot: usize,
    axis: Unit<Vector3<f64>>,
    /// Slides along the axis instead of turning about it. The SO-101 has none;
    /// a gantry makes tests of the envelope readable.
    prismatic: bool,
}

impl Motion {
    fn at(&self, q: f64) -> Isometry3<f64> {
        if self.prismatic {
            Translation3::from(self.axis.into_inner() * q).into()
        } else {
            Isometry3::from_parts(
                Translation3::identity(),
                UnitQuaternion::from_axis_angle(&self.axis, q),
            )
        }
    }
}

/// One joint on the path from the root link to the tip.
#[derive(Debug, Clone)]
struct ChainJoint {
    origin: Isometry3<f64>,
    /// `None` for a fixed joint.
    motion: Option<Motion>,
}

/// Forward kinematics of the tip. Immutable, so it can be shared freely.
#[derive(Debug, Clone)]
pub struct ArmFk {
    chain: Vec<ChainJoint>,
    dq: JointVec,
}

impl ArmFk {
    pub fn from_urdf_file(path: &Path, dq: JointVec) -> Result<Self, FkError> {
        let xml = std::fs::read_to_string(path).map_err(|source| FkError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_urdf(&xml, dq)
    }

    /// `dq` is the per-arm encoder-zero correction, added to every reading.
    pub fn from_urdf(xml: &str, dq: JointVec) -> Result<Self, FkError> {
        if !crate::all_finite(&dq) {
            return Err(FkError::Model("dq contains a non-finite value".into()));
        }
        let doc = roxmltree::Document::parse(xml)?;
        // Direct children only: <transmission> blocks hold <joint> tags too.
        let mut by_child = HashMap::new();
        for joint in doc
            .root_element()
            .children()
            .filter(|n| n.has_tag_name("joint"))
        {
            let child = link_of(joint, "child")?;
            if by_child.insert(child, joint).is_some() {
                return Err(FkError::Model(format!(
                    "link {child:?} has two parent joints"
                )));
            }
        }

        let mut chain = Vec::new();
        let mut link = TIP_LINK;
        // `remove` also makes a cyclic model terminate.
        while let Some(joint) = by_child.remove(link) {
            chain.push(parse_joint(joint)?);
            link = link_of(joint, "parent")?;
        }
        chain.reverse();

        for (i, name) in JOINT_NAMES.iter().enumerate() {
            let n = chain
                .iter()
                .filter(|j| j.motion.is_some_and(|m| m.slot == i))
                .count();
            if n != 1 {
                return Err(FkError::Model(format!(
                    "joint {name:?} is not on the path to {TIP_LINK:?}"
                )));
            }
        }
        Ok(Self { chain, dq })
    }
}

impl ArmFk {
    /// Walk the chain, handing `visit` each moving joint and its frame after
    /// the motion; returns the tip's frame.
    fn walk(
        &self,
        q: &JointVec,
        mut visit: impl FnMut(&Motion, &Isometry3<f64>),
    ) -> Isometry3<f64> {
        let mut pose = Isometry3::identity();
        for joint in &self.chain {
            pose *= joint.origin;
            if let Some(m) = &joint.motion {
                pose *= m.at(q[m.slot] + self.dq[m.slot]);
                visit(m, &pose);
            }
        }
        pose
    }

    /// Where the tip is and how it is turned, arm frame, metres.
    pub fn pose(&self, q: &JointVec) -> Isometry3<f64> {
        self.walk(q, |_, _| {})
    }

    /// d(rotation of the tip)/d(q), in arm-frame axes: the joints' axes.
    pub fn angular_jacobian(&self, q: &JointVec) -> Matrix3x5<f64> {
        let mut axes = [Vector3::zeros(); N_POSITIONING];
        self.walk(q, |m, pose| {
            if !m.prismatic {
                axes[m.slot] = pose.rotation * m.axis.into_inner();
            }
        });
        Matrix3x5::from_columns(&axes)
    }

    /// Positions of the joint frames and, last, the tip.
    pub fn joint_positions(&self, q: &JointVec) -> [Vector3<f64>; N_POSITIONING + 1] {
        let mut out = [Vector3::zeros(); N_POSITIONING + 1];
        out[N_POSITIONING] = self
            .walk(q, |m, pose| out[m.slot] = pose.translation.vector)
            .translation
            .vector;
        out
    }
}

impl TipModel for ArmFk {
    fn tip(&self, q: &JointVec) -> Vector3<f64> {
        self.walk(q, |_, _| {}).translation.vector
    }

    fn jacobian(&self, q: &JointVec) -> Matrix3x5<f64> {
        let mut joints = [(Vector3::zeros(), Vector3::zeros(), false); N_POSITIONING];
        // The motion leaves its own axis alone, so either side of it will do.
        let tip = self.walk(q, |m, pose| {
            let axis = pose.rotation * m.axis.into_inner();
            joints[m.slot] = (axis, pose.translation.vector, m.prismatic);
        });
        let tip = tip.translation.vector;
        Matrix3x5::from_columns(&joints.map(|(axis, origin, prismatic)| {
            if prismatic {
                axis
            } else {
                axis.cross(&(tip - origin))
            }
        }))
    }
}

type Node<'a> = roxmltree::Node<'a, 'a>;

fn child<'a>(node: Node<'a>, tag: &str) -> Option<Node<'a>> {
    node.children().find(|n| n.has_tag_name(tag))
}

fn link_of<'a>(joint: Node<'a>, tag: &str) -> Result<&'a str, FkError> {
    child(joint, tag)
        .and_then(|n| n.attribute("link"))
        .ok_or_else(|| FkError::Model(format!("a joint has no <{tag} link=...>")))
}

fn vec3(node: Option<Node>, attr: &str, default: Vector3<f64>) -> Result<Vector3<f64>, FkError> {
    let Some(text) = node.and_then(|n| n.attribute(attr)) else {
        return Ok(default);
    };
    let bad = || FkError::Model(format!("{attr}={text:?} is not three finite numbers"));
    let v: Vec<f64> = text
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<_, _>>()
        .map_err(|_| bad())?;
    if v.len() != 3 || !crate::all_finite(&v) {
        return Err(bad());
    }
    Ok(Vector3::new(v[0], v[1], v[2]))
}

fn parse_joint(joint: Node) -> Result<ChainJoint, FkError> {
    let name = joint.attribute("name").unwrap_or("");
    let kind = joint.attribute("type").unwrap_or("");
    let origin = child(joint, "origin");
    let xyz = vec3(origin, "xyz", Vector3::zeros())?;
    let rpy = vec3(origin, "rpy", Vector3::zeros())?;

    let motion = match kind {
        "fixed" => None,
        "revolute" | "continuous" | "prismatic" => {
            let slot = JOINT_NAMES.iter().position(|n| *n == name).ok_or_else(|| {
                FkError::Model(format!(
                    "unexpected moving joint {name:?} on the path to the tip"
                ))
            })?;
            let axis = vec3(child(joint, "axis"), "xyz", Vector3::x())?;
            let axis = Unit::try_new(axis, 1e-9)
                .ok_or_else(|| FkError::Model(format!("joint {name:?} has a zero axis")))?;
            Some(Motion {
                slot,
                axis,
                prismatic: kind == "prismatic",
            })
        }
        other => {
            return Err(FkError::Model(format!(
                "joint {name:?} on the path to the tip has unsupported type {other:?}"
            )));
        }
    };
    Ok(ChainJoint {
        origin: Isometry3::from_parts(
            Translation3::from(xyz),
            UnitQuaternion::from_euler_angles(rpy.x, rpy.y, rpy.z),
        ),
        motion,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const URDF: &str = include_str!("../../../assets/urdf/SO101/so101_new_calib.urdf");

    #[test]
    fn jacobian_matches_finite_differences() {
        let fk = ArmFk::from_urdf(URDF, [0.01, -0.02, 0.0, 0.03, 0.0]).unwrap();
        let q = [0.3, -0.8, 0.9, 0.4, -0.5];
        let j = fk.jacobian(&q);
        let h = 1e-6;
        for i in 0..N_POSITIONING {
            let (mut hi, mut lo) = (q, q);
            hi[i] += h;
            lo[i] -= h;
            let d = (fk.tip(&hi) - fk.tip(&lo)) / (2.0 * h);
            assert!((d - j.column(i)).norm() < 1e-8, "joint {i}");
            let turn = fk.pose(&hi).rotation * fk.pose(&lo).rotation.inverse();
            let d = turn.scaled_axis() / (2.0 * h);
            let j = fk.angular_jacobian(&q);
            assert!((d - j.column(i)).norm() < 1e-8, "joint {i}");
        }
    }

    #[test]
    fn a_model_without_the_expected_joints_is_refused() {
        let renamed = URDF.replace("name=\"elbow_flex\"", "name=\"elbow\"");
        assert!(ArmFk::from_urdf(&renamed, [0.0; 5]).is_err());
        assert!(ArmFk::from_urdf("<robot/>", [0.0; 5]).is_err());
        assert!(ArmFk::from_urdf("not xml", [0.0; 5]).is_err());
    }
}
