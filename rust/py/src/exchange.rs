//! The channel and the telemetry queue, shared with the control thread.
//!
//! Their locks are never held while Python code runs, so they may be taken
//! with the GIL held.

use std::sync::Arc;

use chuck_rt_core::channel::{self, Setpoint};
use chuck_rt_core::state::ControlState;
use chuck_rt_core::telemetry::{ControlRow, Event, Queue, Sink};
use numpy::PyArray1;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::{Vector, duration, to_vec};

fn array<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_slice(py, v)
}

fn optional<'py>(py: Python<'py>, v: &Option<Vec<f64>>) -> Option<Bound<'py, PyArray1<f64>>> {
    v.as_deref().map(|v| array(py, v))
}

/// A `control_state.ControlState`, by attribute.
pub fn state_from_py(obj: &Bound<'_, PyAny>) -> PyResult<ControlState> {
    let py = obj.py();
    let vector = |name: &Bound<'_, pyo3::types::PyString>| -> PyResult<Option<Vec<f64>>> {
        let v: Option<Vector> = obj.getattr(name)?.extract()?;
        Ok(v.as_ref().map(to_vec))
    };
    let q: Vector = obj.getattr(intern!(py, "q"))?.extract()?;
    Ok(ControlState {
        now: obj.getattr(intern!(py, "now"))?.extract()?,
        q: to_vec(&q),
        q_age: obj.getattr(intern!(py, "q_age"))?.extract()?,
        qd: vector(intern!(py, "qd"))?,
        load: vector(intern!(py, "load"))?,
        volt: vector(intern!(py, "volt"))?,
        temp: vector(intern!(py, "temp"))?,
        curr: vector(intern!(py, "curr"))?,
        slow_age: obj.getattr(intern!(py, "slow_age"))?.extract()?,
        read_s: obj.getattr(intern!(py, "read_s"))?.extract()?,
        faults: obj.getattr(intern!(py, "faults"))?.extract()?,
        tick: obj.getattr(intern!(py, "tick"))?.extract()?,
        note: String::new(),
    })
}

/// The keyword arguments of `control_state.ControlState`.
pub fn state_to_py<'py>(py: Python<'py>, s: &ControlState) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item(intern!(py, "now"), s.now)?;
    d.set_item(intern!(py, "q"), array(py, &s.q))?;
    d.set_item(intern!(py, "q_age"), s.q_age)?;
    d.set_item(intern!(py, "qd"), optional(py, &s.qd))?;
    d.set_item(intern!(py, "load"), optional(py, &s.load))?;
    d.set_item(intern!(py, "volt"), optional(py, &s.volt))?;
    d.set_item(intern!(py, "temp"), optional(py, &s.temp))?;
    d.set_item(intern!(py, "curr"), optional(py, &s.curr))?;
    d.set_item(intern!(py, "slow_age"), s.slow_age)?;
    d.set_item(intern!(py, "read_s"), s.read_s)?;
    d.set_item(intern!(py, "faults"), s.faults)?;
    d.set_item(intern!(py, "tick"), s.tick)?;
    Ok(d)
}

/// Latest-wins slots: setpoints down, control states up.
#[pyclass(frozen)]
#[derive(Default)]
pub struct Channel(pub Arc<channel::Channel>);

#[pymethods]
impl Channel {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn publish(&self, q: Vector, seq: i64, t_obs: f64, t_created: f64) {
        self.0.publish(Setpoint {
            q: to_vec(&q),
            seq,
            t_obs,
            t_created,
        });
    }

    fn publish_state(&self, state: &Bound<'_, PyAny>) -> PyResult<()> {
        self.0.publish_state(Arc::new(state_from_py(state)?));
        Ok(())
    }

    /// The latest state as `ControlState` keyword arguments.
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.0.state().map(|s| state_to_py(py, &s)).transpose()
    }
}

/// Rows of the control thread and records made in Python, in one order.
enum Item {
    Row(Box<ControlRow>),
    Event(Event),
    Record(Py<PyAny>),
}

pub struct TelemetryQueue(Queue<Item>);

impl Sink for TelemetryQueue {
    fn row(&self, row: ControlRow) {
        self.0.push(Item::Row(Box::new(row)), false);
    }
    fn event(&self, event: Event) {
        let critical = event.critical();
        self.0.push(Item::Event(event), critical);
    }
}

fn item_to_py<'py>(py: Python<'py>, item: Item) -> PyResult<Bound<'py, PyAny>> {
    let d = PyDict::new(py);
    match item {
        Item::Record(record) => return Ok(record.into_bound(py)),
        Item::Event(e) => {
            d.set_item(intern!(py, "t_wall"), e.t_wall)?;
            d.set_item(intern!(py, "t_mono"), e.t_mono)?;
            d.set_item(intern!(py, "tick"), e.tick)?;
            d.set_item(intern!(py, "event"), e.name)?;
            d.set_item(intern!(py, "detail"), e.detail)?;
        }
        Item::Row(r) => {
            d.set_item(intern!(py, "t_wall"), r.t_wall)?;
            d.set_item(intern!(py, "t_mono"), r.t_mono)?;
            d.set_item(intern!(py, "tick"), r.tick)?;
            d.set_item(intern!(py, "mode"), r.mode)?;
            d.set_item(intern!(py, "clamped"), r.clamped)?;
            d.set_item(intern!(py, "stale"), r.stale)?;
            d.set_item(intern!(py, "dt"), r.dt)?;
            d.set_item(intern!(py, "q_meas"), array(py, &r.q_meas))?;
            d.set_item(intern!(py, "q_cmd"), optional(py, &r.q_cmd))?;
            d.set_item(intern!(py, "target"), optional(py, &r.target))?;
            d.set_item(intern!(py, "read_state_s"), r.read_state_s)?;
            d.set_item(intern!(py, "write_positions_s"), r.write_positions_s)?;
            d.set_item(intern!(py, "action_age_s"), r.action_age_s)?;
            d.set_item(intern!(py, "q_age"), r.q_age)?;
            d.set_item(intern!(py, "read_s"), r.read_s)?;
            d.set_item(intern!(py, "faults"), r.faults)?;
            d.set_item(intern!(py, "ws_scale"), r.ws_scale)?;
            d.set_item(intern!(py, "ws_breach_m"), r.ws_breach_m)?;
            d.set_item(intern!(py, "ee_pos"), r.ee_pos.map(|p| array(py, &p)))?;
            d.set_item(intern!(py, "load"), optional(py, &r.load))?;
            d.set_item(intern!(py, "volt_min"), r.volt_min)?;
        }
    }
    Ok(d.into_any())
}

/// Bounded queue that drops instead of blocking.
///
/// What the control thread put in comes out as a dict of `TelemetryRecord`
/// keyword arguments, what Python put in as the same object.
#[pyclass(frozen)]
pub struct Telemetry(pub Arc<TelemetryQueue>);

#[pymethods]
impl Telemetry {
    #[new]
    fn new(maxsize: usize) -> Self {
        Self(Arc::new(TelemetryQueue(Queue::new(maxsize))))
    }

    fn emit(&self, record: Py<PyAny>) {
        self.0.0.push(Item::Record(record), false);
    }

    /// The oldest item, or `None` after `timeout` seconds without one.
    fn get<'py>(&self, py: Python<'py>, timeout: f64) -> PyResult<Option<Bound<'py, PyAny>>> {
        let timeout = duration(timeout)?;
        let item = py.detach(|| self.0.0.pop(timeout));
        item.map(|i| item_to_py(py, i)).transpose()
    }

    fn drain<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let items = self.0.0.drain();
        items.into_iter().map(|i| item_to_py(py, i)).collect()
    }

    #[getter]
    fn dropped(&self) -> u64 {
        self.0.0.dropped()
    }
}
