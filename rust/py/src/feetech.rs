//! The servo driver, over lerobot's bus (Python) or its own serial port.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use chuck_rt_core::control::{Backend, BackendError};
use chuck_rt_core::feetech::{
    BusError, FAST, Feetech, FeetechConfig, LastPositions, N_SERVOS, SLOW, ServoBus,
};
use chuck_rt_core::serial::{Calibration, SerialBus, ServoCalibration};
use chuck_rt_core::state::ControlState;
use numpy::PyArray1;
use pyo3::create_exception;
use pyo3::exceptions::{PyConnectionError, PyException, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::exchange::state_to_py;
use crate::{Array1, Vector, duration, to_vec, value_error};

create_exception!(
    chuck_rt,
    BlockUnsupported,
    PyException,
    "Raised by a Python bus that can never serve a block read."
);

/// `(block address, name, address, size, sign bit)` of every register read.
pub fn registers() -> Vec<(u8, &'static str, u8, u8, Option<u8>)> {
    [FAST, SLOW]
        .iter()
        .flat_map(|block| {
            block
                .iter()
                .map(|r| (block[0].addr, r.name, r.addr, r.size, r.sign_bit))
        })
        .collect()
}

/// A bus whose transactions are Python calls. See `feetech_backend._LerobotBus`.
struct PyBus(Py<PyAny>);

impl PyBus {
    fn call<T>(&self, f: impl FnOnce(&Bound<'_, PyAny>) -> PyResult<T>) -> Result<T, BusError> {
        Python::try_attach(|py| {
            f(self.0.bind(py)).map_err(|e| {
                if e.is_instance_of::<BlockUnsupported>(py) {
                    BusError::Unsupported(e.value(py).to_string())
                } else {
                    BusError::Failed(e.to_string())
                }
            })
        })
        .unwrap_or_else(|| Err(BusError::Failed("the interpreter is shutting down".into())))
    }
}

fn vector(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    Ok(to_vec(&obj.extract::<Vector>()?))
}

impl ServoBus for PyBus {
    fn read_block(&mut self, addr: u8, len: u8) -> Result<Vec<Vec<u8>>, BusError> {
        self.call(|b| {
            b.call_method1("read_block", (addr, len))?
                .try_iter()?
                .map(|bytes| bytes?.extract())
                .collect()
        })
    }
    fn to_radians(&mut self, counts: &[i32]) -> Result<Vec<f64>, BusError> {
        self.call(|b| vector(&b.call_method1("to_radians", (counts.to_vec(),))?))
    }
    fn read_positions(&mut self) -> Result<Vec<f64>, BusError> {
        self.call(|b| vector(&b.call_method0("read_positions")?))
    }
    fn write_positions(&mut self, q: &[f64]) -> Result<(), BusError> {
        self.call(|b| {
            b.call_method1("write_positions", (PyArray1::from_slice(b.py(), q),))?;
            Ok(())
        })
    }
    fn disable_torque(&mut self) -> Result<(), BusError> {
        self.call(|b| b.call_method0("disable_torque").map(|_| ()))
    }
}

type Driver = Feetech<Box<dyn ServoBus>>;

/// The driver, held across whole transactions so that two callers can never
/// interleave packets on the half-duplex bus. `None` once closed.
#[derive(Clone)]
pub struct Shared(Arc<Mutex<Option<Driver>>>);

impl Shared {
    /// Only without the GIL: the holder may be waiting for it.
    fn with<T>(&self, f: impl FnOnce(&mut Driver) -> Result<T, BusError>) -> Result<T, BusError> {
        let mut guard: MutexGuard<_> = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let driver = guard
            .as_mut()
            .ok_or_else(|| BusError::Failed("the servo driver is closed".into()))?;
        f(driver)
    }
}

impl Backend for Shared {
    fn read_state(&mut self, budget_s: f64) -> Result<ControlState, BackendError> {
        Ok(self.with(|d| d.read_state(budget_s))?)
    }
    fn write_positions(&mut self, q: &[f64]) -> Result<(), BackendError> {
        Ok(self.with(|d| d.write_positions(q))?)
    }
}

fn bus_error(e: BusError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// Budgeted reads and goal writes for the six servos.
#[pyclass(frozen)]
pub struct FeetechDriver {
    shared: Shared,
    last: LastPositions,
}

impl FeetechDriver {
    fn over(bus: Box<dyn ServoBus>, cfg: FeetechConfig) -> Self {
        let driver = Feetech::new(bus, cfg);
        Self {
            last: driver.last_positions(),
            shared: Shared(Arc::new(Mutex::new(Some(driver)))),
        }
    }

    pub fn shared(&self) -> Shared {
        self.shared.clone()
    }
}

/// The scheduling arguments both constructors take.
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct Schedule {
    slow_decimation: u32,
    slow_max_skips: u32,
    stale_after_s: f64,
    temp_limit_c: f64,
    load_limit: f64,
    volt_min: f64,
}

impl From<Schedule> for FeetechConfig {
    fn from(s: Schedule) -> Self {
        Self {
            slow_decimation: s.slow_decimation,
            slow_max_skips: s.slow_max_skips,
            stale_after_s: s.stale_after_s,
            temp_limit_c: s.temp_limit_c,
            load_limit: s.load_limit,
            volt_min: s.volt_min,
        }
    }
}

#[pymethods]
impl FeetechDriver {
    /// Drive the servos through a Python bus object, one call per transaction.
    #[staticmethod]
    fn over_python(bus: Py<PyAny>, schedule: Schedule) -> Self {
        Self::over(Box::new(PyBus(bus)), schedule.into())
    }

    /// Take over the serial port `port`, which must be free. `servos` lists
    /// `(id, range_min, range_max, inverted)` in follower order.
    #[staticmethod]
    fn open_serial(
        py: Python<'_>,
        port: &str,
        baudrate: u32,
        timeout_s: f64,
        servos: [(u8, i32, i32, bool); N_SERVOS],
        jaw: (f64, f64),
        schedule: Schedule,
    ) -> PyResult<Self> {
        let servos = servos.map(|(id, range_min, range_max, inverted)| ServoCalibration {
            id,
            range_min,
            range_max,
            inverted,
        });
        let calibration = Calibration::new(servos, jaw).map_err(value_error)?;
        let timeout = duration(timeout_s)?;
        let bus = py
            .detach(|| SerialBus::open(port, baudrate, timeout, calibration))
            .map_err(|e| PyConnectionError::new_err(e.to_string()))?;
        Ok(Self::over(Box::new(bus), schedule.into()))
    }

    /// `(ControlState keyword arguments, bus error text or "")`.
    fn read_state<'py>(
        &self,
        py: Python<'py>,
        budget_s: f64,
    ) -> PyResult<(Bound<'py, PyDict>, String)> {
        let state = py
            .detach(|| self.shared.with(|d| d.read_state(budget_s)))
            .map_err(bus_error)?;
        Ok((state_to_py(py, &state)?, state.note))
    }

    /// The latest measurement, without touching or waiting for the bus.
    fn last_positions<'py>(&self, py: Python<'py>) -> Option<Array1<'py>> {
        let last = self.last.lock().unwrap_or_else(PoisonError::into_inner);
        last.as_deref().map(|q| PyArray1::from_slice(py, q))
    }

    fn write_positions(&self, py: Python<'_>, q: Vector) -> PyResult<()> {
        let q = to_vec(&q);
        py.detach(|| self.shared.with(|d| d.write_positions(&q)))
            .map_err(bus_error)
    }

    fn disable_torque(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.shared.with(|d| d.bus().disable_torque()))
            .map_err(bus_error)
    }

    /// `(fast cost, slow cost, fast supported, slow supported)`.
    fn status(&self, py: Python<'_>) -> PyResult<(f64, f64, bool, bool)> {
        let s = py
            .detach(|| self.shared.with(|d| Ok(d.status())))
            .map_err(bus_error)?;
        Ok((
            s.fast_cost_s,
            s.slow_cost_s,
            s.fast_supported,
            s.slow_supported,
        ))
    }

    /// Release the bus. Later calls raise.
    fn close(&self, py: Python<'_>) {
        py.detach(|| {
            let driver = self
                .shared
                .0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            drop(driver);
        });
    }
}
