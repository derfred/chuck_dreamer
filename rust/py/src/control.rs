//! The control loop, and the adapter that lets it drive a Python backend.

use std::sync::Arc;

use chuck_rt_core::control::{self, Backend, BackendError, Breach, LoopConfig};
use chuck_rt_core::mode::ControlMode;
use chuck_rt_core::safety::SafetyLimiter;
use chuck_rt_core::state::ControlState;
use chuck_rt_core::trajectory::TrajectoryConfig;
use numpy::PyArray1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::exchange::{Channel, Telemetry, state_from_py};
use crate::feetech::FeetechDriver;
use crate::geometry::{PyArmFk, WorkspaceLimiter};
use crate::{Vector, duration, to_vec, value_error};

/// A Python `RobotBackend`. Every call waits for the GIL, so a tick is only as
/// punctual as the Python threads around it.
struct PyBackend(Py<PyAny>);

impl PyBackend {
    fn call<T>(&self, f: impl FnOnce(&Bound<'_, PyAny>) -> PyResult<T>) -> Result<T, BackendError> {
        Python::try_attach(|py| f(self.0.bind(py)).map_err(|e| describe(py, &e).into()))
            .unwrap_or_else(|| Err("the Python interpreter is shutting down".into()))
    }
}

/// `Type: message`, after logging the traceback the message leaves out.
fn describe(py: Python<'_>, e: &PyErr) -> String {
    let log = || -> PyResult<()> {
        let kwargs = PyDict::new(py);
        kwargs.set_item("exc_info", e.value(py))?;
        py.import("logging")?
            .call_method1("getLogger", ("chuck_dreamer.runtime.control_loop",))?
            .call_method("error", ("backend call failed",), Some(&kwargs))?;
        Ok(())
    };
    // The error itself is still reported if logging it fails.
    let _ = log();
    e.to_string()
}

impl Backend for PyBackend {
    fn read_state(&mut self, budget_s: f64) -> Result<ControlState, BackendError> {
        self.call(|b| state_from_py(&b.call_method1("read_state", (budget_s,))?))
    }

    fn write_positions(&mut self, q: &[f64]) -> Result<(), BackendError> {
        self.call(|b| {
            b.call_method1("write_positions", (PyArray1::from_slice(b.py(), q),))?;
            Ok(())
        })
    }
}

/// `(ee_pos, outside_by_m, tick, t_wall)`, as `control_loop.BreachRecord`.
type PyBreach = ((f64, f64, f64), f64, i64, f64);

fn breach_to_py(b: Breach) -> PyBreach {
    (b.ee_pos.into(), b.outside_by_m, b.tick, b.t_wall)
}

/// The control thread. Modes are their lower-case names.
#[pyclass(frozen)]
pub struct ControlLoop(control::ControlLoop);

#[pymethods]
impl ControlLoop {
    #[new]
    #[pyo3(signature = (channel, telemetry, *, period_s, budget_s, stale_hold_s, lower, upper,
                        v_max, a_max, p_nominal, t_brake=None, fk=None, workspace=None))]
    #[expect(clippy::too_many_arguments, reason = "keyword-only on the Python side")]
    fn new(
        channel: &Channel,
        telemetry: &Telemetry,
        period_s: f64,
        budget_s: f64,
        stale_hold_s: f64,
        lower: Vector,
        upper: Vector,
        v_max: Vector,
        a_max: Vector,
        p_nominal: f64,
        t_brake: Option<f64>,
        fk: Option<&PyArmFk>,
        workspace: Option<&WorkspaceLimiter>,
    ) -> PyResult<Self> {
        let period = duration(period_s)?;
        if period.is_zero() || budget_s.is_nan() {
            return Err(PyValueError::new_err(
                "period_s must be positive and budget_s a number",
            ));
        }
        let v_max = to_vec(&v_max);
        let mut trajectory = TrajectoryConfig::new(v_max.clone(), to_vec(&a_max), p_nominal);
        if let Some(t) = t_brake {
            trajectory.t_brake = t;
        }
        trajectory.validate().map_err(value_error)?;
        let safety = SafetyLimiter::new(
            to_vec(&lower),
            to_vec(&upper),
            v_max,
            stale_hold_s,
            workspace.map(|w| w.0.clone()),
        )
        .map_err(value_error)?;
        let cfg = LoopConfig {
            period,
            budget_s,
            trajectory,
            safety,
            fk: fk.map(|fk| fk.0.clone()),
        };
        Ok(Self(control::ControlLoop::new(
            cfg,
            Arc::clone(&channel.0),
            Arc::clone(&telemetry.0) as _,
        )))
    }

    /// Start the thread on a `FeetechDriver`, which it drives without the GIL,
    /// or on any Python object with `read_state` and `write_positions`.
    fn start(&self, py: Python<'_>, backend: Bound<'_, PyAny>) -> PyResult<()> {
        let backend: Box<dyn Backend> = match backend.cast::<FeetechDriver>() {
            Ok(driver) => Box::new(driver.get().shared()),
            Err(_) => Box::new(PyBackend(backend.unbind())),
        };
        py.detach(|| self.0.start(backend))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Whether the thread ended within `timeout` seconds.
    fn stop(&self, py: Python<'_>, timeout: f64) -> PyResult<bool> {
        let timeout = duration(timeout)?;
        Ok(py.detach(|| self.0.stop(timeout)))
    }

    #[getter]
    fn running(&self) -> bool {
        self.0.running()
    }

    /// Why the thread ended on its own, or `None`.
    #[getter]
    fn failure(&self) -> Option<String> {
        self.0.failure()
    }

    #[getter]
    fn ticks(&self) -> i64 {
        self.0.ticks()
    }

    #[getter]
    fn mode(&self) -> &'static str {
        self.0.modes().mode().as_str()
    }

    /// `(mode, breach)`, consistently.
    fn snapshot(&self) -> (&'static str, Option<PyBreach>) {
        let (mode, latch) = self.0.modes().snapshot();
        let breach = latch.and_then(|l| l.payload).map(breach_to_py);
        (mode.as_str(), breach)
    }

    /// Whether this call latched the e-stop, rather than an earlier one.
    fn latch_estop(&self, reason: &str) -> bool {
        self.0.modes().latch_estop(reason, None)
    }

    fn request_brake(&self) {
        self.0.modes().request_brake();
    }

    /// Clear a stop; `RuntimeError` while the arm is still coasting.
    fn release(&self) -> PyResult<()> {
        self.0
            .modes()
            .release()
            .map(|_| ())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Wait up to `timeout` seconds (`None`: forever) for the mode `mode`.
    #[pyo3(signature = (mode, timeout=None))]
    fn wait_for(&self, py: Python<'_>, mode: &str, timeout: Option<f64>) -> PyResult<bool> {
        let mode = [
            ControlMode::Normal,
            ControlMode::Braking,
            ControlMode::Braked,
            ControlMode::Estop,
        ]
        .into_iter()
        .find(|m| m.as_str() == mode)
        .ok_or_else(|| PyValueError::new_err(format!("unknown mode {mode:?}")))?;
        let timeout = timeout.map(duration).transpose()?;
        Ok(py.detach(|| self.0.modes().wait_for(mode, timeout)))
    }
}
