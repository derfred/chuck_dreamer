//! Latest-wins exchange between the policy and the control thread.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::state::ControlState;

/// A joint-space command, as the policy published it.
#[derive(Debug, Clone, PartialEq)]
pub struct Setpoint {
    pub q: Vec<f64>,
    /// Never repeats, so an identical `q` is still a new command.
    pub seq: i64,
    /// The producing loop's time of the observation this answers. Only ever
    /// compared with another `t_obs`.
    pub t_obs: f64,
    /// When it was created, on the shared monotonic clock.
    pub t_created: f64,
}

/// Setpoints one way, measurements the other. Neither side ever waits for
/// more than a pointer swap.
#[derive(Debug, Default)]
pub struct Channel {
    setpoint: Mutex<Option<Arc<Setpoint>>>,
    state: Mutex<Option<Arc<ControlState>>>,
}

/// Slots hold whole values, so a poisoned lock is still consistent.
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Channel {
    pub fn publish(&self, setpoint: Setpoint) {
        *lock(&self.setpoint) = Some(Arc::new(setpoint));
    }

    pub fn setpoint(&self) -> Option<Arc<Setpoint>> {
        lock(&self.setpoint).clone()
    }

    /// Forget the pending setpoint, so that nothing resumes on an old one.
    pub fn clear_setpoint(&self) {
        *lock(&self.setpoint) = None;
    }

    pub fn publish_state(&self, state: Arc<ControlState>) {
        *lock(&self.state) = Some(state);
    }

    pub fn state(&self) -> Option<Arc<ControlState>> {
        lock(&self.state).clone()
    }
}
