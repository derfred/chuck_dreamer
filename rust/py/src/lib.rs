//! Python binding of `chuck-rt-core`: conversions only, no behaviour.
//!
//! Joint vectors cross as float64 numpy arrays, copied both ways.
//!
//! Locking: the control thread takes the GIL while it calls a Python backend
//! or bus, sometimes with a driver lock held. Everything here therefore
//! releases the GIL before it waits for that thread or for such a lock.

use std::time::Duration;

use numpy::{AllowTypeChange, PyArray1, PyArrayLike1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod control;
mod exchange;
mod feetech;
mod geometry;

type Vector<'py> = PyArrayLike1<'py, f64, AllowTypeChange>;
type Array1<'py> = Bound<'py, PyArray1<f64>>;

fn to_vec(v: &Vector) -> Vec<f64> {
    v.as_array().to_vec()
}

fn value_error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// A timeout in seconds; negative counts as zero.
fn duration(seconds: f64) -> PyResult<Duration> {
    Duration::try_from_secs_f64(seconds.max(0.0)).map_err(value_error)
}

#[pymodule]
fn chuck_rt(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let now = py.import("time")?.call_method0("monotonic")?.extract()?;
    chuck_rt_core::clock::anchor(now);

    m.add_class::<geometry::PyArmFk>()?;
    m.add_class::<geometry::WorkspaceLimiter>()?;
    m.add_class::<exchange::Channel>()?;
    m.add_class::<exchange::Telemetry>()?;
    m.add_class::<control::ControlLoop>()?;
    m.add_class::<feetech::FeetechDriver>()?;
    m.add(
        "BlockUnsupported",
        py.get_type::<feetech::BlockUnsupported>(),
    )?;
    m.add("FEETECH_REGISTERS", feetech::registers())?;
    Ok(())
}
