//! The control loop's mode state machine.
//!
//! ```text
//! NORMAL   --latch_estop----> ESTOP    --release--> NORMAL
//! NORMAL   --request_brake--> BRAKING  --braked---> BRAKED --release--> NORMAL
//! BRAKING  --latch_estop----> ESTOP          (escalation always wins)
//! BRAKED   --latch_estop----> ESTOP
//! ```
//!
//! Requests come from any thread and stay latched until released, so a
//! producer that has not noticed one cannot drive the arm out of a stop.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlMode {
    /// Consuming actions, tracking the trajectory.
    Normal,
    /// Coast-to-stop segment in flight.
    Braking,
    /// Coast-down finished; holding position.
    Braked,
    /// Latched freeze; no motion commanded.
    Estop,
}

impl ControlMode {
    /// Whether a stop has been requested, so that no setpoint may be consumed.
    pub fn stopping(self) -> bool {
        self != Self::Normal
    }

    /// The name used in telemetry and on the status endpoint.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Braking => "braking",
            Self::Braked => "braked",
            Self::Estop => "estop",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("cannot release while braking; wait for the coast-down to finish")]
pub struct ReleaseWhileBraking;

/// Why the machine is in ESTOP, plus whatever the owner wants observers to see.
#[derive(Debug, Clone, PartialEq)]
pub struct EstopLatch<P> {
    pub reason: String,
    pub payload: P,
}

#[derive(Debug)]
struct State<P> {
    mode: ControlMode,
    /// Whether `mode` changed since the last `take`.
    entered: bool,
    /// Set exactly while `mode` is `Estop`.
    latch: Option<EstopLatch<P>>,
}

/// Thread-safe mode state. Every method decides and acts under one lock.
#[derive(Debug)]
pub struct ModeMachine<P> {
    state: Mutex<State<P>>,
    changed: Condvar,
}

impl<P> Default for ModeMachine<P> {
    fn default() -> Self {
        Self {
            state: Mutex::new(State {
                mode: ControlMode::Normal,
                entered: false,
                latch: None,
            }),
            changed: Condvar::new(),
        }
    }
}

impl<P: Clone> ModeMachine<P> {
    /// A poisoned lock is still usable: every write below leaves the state
    /// consistent, and an e-stop must work even after another thread panicked.
    fn lock(&self) -> MutexGuard<'_, State<P>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn enter(&self, st: &mut State<P>, mode: ControlMode, latch: Option<EstopLatch<P>>) {
        st.mode = mode;
        st.latch = latch;
        st.entered = true;
        self.changed.notify_all();
    }

    pub fn mode(&self) -> ControlMode {
        self.lock().mode
    }

    /// Latch an immediate freeze; legal from every mode.
    ///
    /// Returns whether this call performed the latch. An existing latch is
    /// left untouched, so a stop is announced once however many request it.
    pub fn latch_estop(&self, reason: &str, payload: P) -> bool {
        let mut st = self.lock();
        if st.mode == ControlMode::Estop {
            return false;
        }
        let latch = EstopLatch {
            reason: reason.to_owned(),
            payload,
        };
        self.enter(&mut st, ControlMode::Estop, Some(latch));
        true
    }

    /// Update the latch's payload in place; does nothing when not latched.
    ///
    /// `f` runs under the lock: it must not block or call into Python.
    pub fn update_latch(&self, f: impl FnOnce(&mut P)) {
        if let Some(latch) = self.lock().latch.as_mut() {
            f(&mut latch.payload);
        }
    }

    /// Ask for a coast-to-stop; does nothing when already stopping or stopped.
    pub fn request_brake(&self) -> ControlMode {
        let mut st = self.lock();
        if st.mode == ControlMode::Normal {
            self.enter(&mut st, ControlMode::Braking, None);
        }
        st.mode
    }

    /// Control thread: the coast-down has finished. Ignored unless BRAKING, so
    /// a late call cannot pull the arm out of an e-stop.
    pub fn braked(&self) -> ControlMode {
        let mut st = self.lock();
        if st.mode == ControlMode::Braking {
            self.enter(&mut st, ControlMode::Braked, None);
        }
        st.mode
    }

    /// Clear a latched stop. Refused while BRAKING: the arm is still moving.
    pub fn release(&self) -> Result<ControlMode, ReleaseWhileBraking> {
        let mut st = self.lock();
        match st.mode {
            ControlMode::Normal => {}
            ControlMode::Braking => return Err(ReleaseWhileBraking),
            ControlMode::Braked | ControlMode::Estop => {
                self.enter(&mut st, ControlMode::Normal, None);
            }
        }
        Ok(st.mode)
    }

    /// The mode and its latch, consistently; leaves the edge for `take`.
    pub fn snapshot(&self) -> (ControlMode, Option<EstopLatch<P>>) {
        let st = self.lock();
        (st.mode, st.latch.clone())
    }

    /// Control thread: the mode, and whether this is the first read since it
    /// changed.
    pub fn take(&self) -> (ControlMode, bool) {
        let mut st = self.lock();
        (st.mode, std::mem::take(&mut st.entered))
    }

    /// Block until the machine is in `mode`; `false` if `timeout` came first.
    pub fn wait_for(&self, mode: ControlMode, timeout: Option<Duration>) -> bool {
        let st = self.lock();
        let pending = |st: &mut State<P>| st.mode != mode;
        match timeout {
            None => {
                drop(
                    self.changed
                        .wait_while(st, pending)
                        .unwrap_or_else(PoisonError::into_inner),
                );
                true
            }
            Some(t) => {
                let (st, _) = self
                    .changed
                    .wait_timeout_while(st, t, pending)
                    .unwrap_or_else(PoisonError::into_inner);
                st.mode == mode
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_latch_lives_exactly_as_long_as_the_estop() {
        let m = ModeMachine::default();
        m.update_latch(|p: &mut i32| *p = 9);
        assert!(m.latch_estop("first", 1));
        assert!(!m.latch_estop("second", 2));
        m.update_latch(|p| *p += 10);
        let (mode, latch) = m.snapshot();
        assert_eq!(mode, ControlMode::Estop);
        let latch = latch.unwrap();
        assert_eq!((latch.reason.as_str(), latch.payload), ("first", 11));
        m.release().unwrap();
        assert_eq!(m.snapshot(), (ControlMode::Normal, None));
    }

    #[test]
    fn a_late_braked_or_brake_cannot_leave_estop() {
        let m = ModeMachine::default();
        m.request_brake();
        assert!(m.release().is_err());
        m.latch_estop("stop", ());
        assert_eq!(m.braked(), ControlMode::Estop);
        assert_eq!(m.request_brake(), ControlMode::Estop);
    }

    #[test]
    fn a_brake_runs_to_braked_once_and_can_be_released() {
        let m = ModeMachine::<()>::default();
        assert_eq!(m.braked(), ControlMode::Normal, "nothing was braking");
        assert_eq!(m.request_brake(), ControlMode::Braking);
        assert_eq!(m.take(), (ControlMode::Braking, true));
        // Asking again must not restart the coast-down.
        assert_eq!(m.request_brake(), ControlMode::Braking);
        assert_eq!(m.take(), (ControlMode::Braking, false));
        assert_eq!(m.braked(), ControlMode::Braked);
        assert_eq!(m.request_brake(), ControlMode::Braked);
        assert_eq!(m.release(), Ok(ControlMode::Normal));
        assert_eq!(m.release(), Ok(ControlMode::Normal));
    }

    #[test]
    fn estop_latches_from_every_mode() {
        let prepare: [fn(&ModeMachine<()>); 3] = [
            |_| {},
            |m| {
                m.request_brake();
            },
            |m| {
                m.request_brake();
                m.braked();
            },
        ];
        for prepare in prepare {
            let m = ModeMachine::default();
            prepare(&m);
            assert!(m.latch_estop("stop", ()));
            assert_eq!(m.mode(), ControlMode::Estop);
        }
    }

    #[test]
    fn only_take_consumes_the_edge() {
        let m = ModeMachine::<()>::default();
        assert_eq!(m.take(), (ControlMode::Normal, false));
        m.request_brake();
        m.mode();
        m.snapshot();
        assert_eq!(m.take(), (ControlMode::Braking, true));
        assert_eq!(m.take(), (ControlMode::Braking, false));
    }

    #[test]
    fn wait_for_sees_a_transition_from_another_thread() {
        let m = ModeMachine::<()>::default();
        assert!(!m.wait_for(ControlMode::Braked, Some(Duration::from_millis(5))));
        std::thread::scope(|s| {
            let waiter = s.spawn(|| m.wait_for(ControlMode::Braked, Some(Duration::from_secs(5))));
            m.request_brake();
            m.braked();
            assert!(waiter.join().unwrap());
        });
    }

    #[test]
    fn estop_works_after_another_thread_panicked_holding_the_lock() {
        let m = ModeMachine::default();
        m.latch_estop("x", ());
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            m.update_latch(|()| panic!("boom"));
        }));
        assert!(r.is_err());
        m.release().unwrap();
        assert!(m.latch_estop("again", ()));
    }
}
