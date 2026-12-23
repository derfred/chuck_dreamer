//! Tip FK and the workspace limiter.

use std::path::PathBuf;

use chuck_rt_core::fk::{ArmFk, FkError, JointVec, N_POSITIONING, TipModel};
use chuck_rt_core::workspace::{self, ConvexPiece, LimiterConfig, Wall};
use nalgebra::Vector3;
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike2};
use pyo3::exceptions::{PyFileNotFoundError, PyValueError};
use pyo3::prelude::*;

use crate::{Array1, Vector, to_vec, value_error};

fn positioning(q: &Vector) -> PyResult<JointVec> {
    to_vec(q)
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("expected {N_POSITIONING} joint values")))
}

/// Tip FK of the arm. Unlike the Pinocchio `FK`, safe to share across threads.
#[pyclass(name = "ArmFk", frozen)]
pub struct PyArmFk(pub ArmFk);

#[pymethods]
impl PyArmFk {
    #[new]
    #[pyo3(signature = (urdf, dq=None))]
    fn new(urdf: PathBuf, dq: Option<Vector>) -> PyResult<Self> {
        let dq = dq.as_ref().map(positioning).transpose()?;
        ArmFk::from_urdf_file(&urdf, dq.unwrap_or_default())
            .map(Self)
            .map_err(|e| match e {
                FkError::Io { .. } => PyFileNotFoundError::new_err(e.to_string()),
                _ => value_error(e),
            })
    }

    /// Tip position, arm frame, metres.
    fn __call__<'py>(&self, py: Python<'py>, q: Vector) -> PyResult<Array1<'py>> {
        Ok(tip_to_py(py, self.0.tip(&positioning(&q)?)))
    }

    /// `(3, 5)` positional Jacobian, arm-frame axes.
    fn jacobian<'py>(&self, py: Python<'py>, q: Vector) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let j = self.0.jacobian(&positioning(&q)?);
        let rows: Vec<Vec<f64>> = j.row_iter().map(|r| r.iter().copied().collect()).collect();
        PyArray2::from_vec2(py, &rows).map_err(value_error)
    }

    /// `(6, 3)` positions of the five joint frames and the tip, arm frame.
    fn chain<'py>(&self, py: Python<'py>, q: Vector) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let points = self.0.joint_positions(&positioning(&q)?);
        let rows: Vec<Vec<f64>> = points.iter().map(|p| p.as_slice().to_vec()).collect();
        PyArray2::from_vec2(py, &rows).map_err(value_error)
    }
}

fn tip_to_py(py: Python<'_>, p: Vector3<f64>) -> Array1<'_> {
    PyArray1::from_slice(py, p.as_slice())
}

/// `limit` returns `(q_cmd, scale, breach_m, breached, ee_pos)`.
type PyLimit<'py> = (Array1<'py>, f64, f64, bool, Array1<'py>);

#[pyclass(frozen)]
pub struct WorkspaceLimiter(pub workspace::WorkspaceLimiter<ArmFk>);

#[pymethods]
impl WorkspaceLimiter {
    /// `pieces` is a list of `(A, b, open)`: walls `A @ p <= b` with unit
    /// normals, as `runtime.workspace.ConvexPiece` holds them.
    #[new]
    #[pyo3(signature = (fk, pieces, *, margin_m, inset_m, breach_tol_m, verify_iters=8))]
    fn new(
        fk: &PyArmFk,
        pieces: Vec<(PyArrayLike2<f64, AllowTypeChange>, Vector, Vec<bool>)>,
        margin_m: f64,
        inset_m: f64,
        breach_tol_m: f64,
        verify_iters: usize,
    ) -> PyResult<Self> {
        let pieces = pieces
            .iter()
            .map(|(a, b, open)| {
                let (a, b) = (a.as_array(), b.as_array());
                if a.ncols() != 3 || a.nrows() != b.len() || b.len() != open.len() {
                    return Err(PyValueError::new_err(
                        "a piece needs A (n, 3), b (n,) and open (n,)",
                    ));
                }
                let walls = a
                    .rows()
                    .into_iter()
                    .zip(b.iter().zip(open))
                    .map(|(n, (&offset, &open))| Wall {
                        normal: Vector3::new(n[0], n[1], n[2]),
                        offset,
                        open,
                    })
                    .collect();
                ConvexPiece::new(walls).map_err(value_error)
            })
            .collect::<PyResult<_>>()?;
        let cfg = LimiterConfig {
            margin_m,
            inset_m,
            breach_tol_m,
            verify_iters,
        };
        workspace::WorkspaceLimiter::new(fk.0.clone(), pieces, cfg)
            .map(Self)
            .map_err(value_error)
    }

    fn limit<'py>(&self, py: Python<'py>, q_meas: Vector, q_cmd: Vector) -> PyResult<PyLimit<'py>> {
        let (q, l) = self
            .0
            .limit(&to_vec(&q_meas), &to_vec(&q_cmd))
            .map_err(value_error)?;
        Ok((
            q.into_pyarray(py),
            l.scale,
            l.breach_m,
            l.breached,
            tip_to_py(py, l.ee_pos),
        ))
    }
}
