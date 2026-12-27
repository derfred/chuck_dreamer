"""The control loop's mode state machine.

The trajectory-era replacement for the old ``ControlKernel`` mode enum: a
small, self-contained machine the control loop advances once per tick. It
owns *what mode the loop is in* and, while latched in ESTOP, *why* — no
trajectory, no backend, no clock — so the transition table is testable
without threads.

Two request paths lead out of NORMAL:

* ``latch_estop(reason, payload)`` — an immediate latched freeze, recording
  why. The loop stops commanding motion at once; nothing leaves ESTOP until
  ``release()``. Returns whether this call performed the latch, so the owner
  can announce the transition exactly once.
* ``request_brake()`` — a graceful stop. The loop plans a coast-to-stop
  segment (BRAKING) and reports BRAKED once that segment has played out.

Both are latched: they persist until explicitly released, so a producer that
has not noticed the request cannot drive the arm out of a stopped state.

Each stop has a ``stop_id``, and ``release`` takes the one its caller saw, so it
cannot clear a newer stop that landed in the meantime.

``formal/ControlMode.lean`` proves these properties of a model of this class,
and ``tests/runtime/test_runtime_control_mode_model.py`` holds the two together.

::

    NORMAL   --latch_estop--> ESTOP    --release--> NORMAL
    NORMAL   --request_brake--> BRAKING  --braked---> BRAKED --release--> NORMAL
    BRAKING  --latch_estop--> ESTOP           (escalation always wins)
    BRAKED   --latch_estop--> ESTOP

Three observation paths come out of it, for the kinds of caller:

* ``wait_for`` blocks until the loop reaches a mode — it is how the loop's
  owner observes that a requested stop actually landed, rather than sleeping
  for a guessed duration.
* ``take`` returns the mode *and* whether it just changed, for the control
  thread, which plans on the edge (entering BRAKING plans one coast-to-stop)
  but executes on every tick after it.
* ``snapshot`` returns the mode, its latch and the stop id under one lock, for
  observers (the status endpoint) that want them consistent.

``mode`` is the passive peek: unlike ``take`` it leaves the edge unconsumed,
so an observer can never swallow the transition the control thread plans on.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable


class ControlMode(Enum):
  """What the control loop is currently doing."""
  NORMAL  = "normal"    # consuming actions, tracking the trajectory
  BRAKING = "braking"   # coast-to-stop segment in flight
  BRAKED  = "braked"    # coast-down finished; holding position
  ESTOP   = "estop"     # latched freeze; no motion commanded

  @property
  def stopping(self) -> bool:
    """Whether a stop has been requested, and so no setpoint may be consumed."""
    return self is not ControlMode.NORMAL


# Requests are latched, so the machine only ever moves along these edges.
_TRANSITIONS: dict[ControlMode, frozenset[ControlMode]] = {
  ControlMode.NORMAL:  frozenset({ControlMode.BRAKING, ControlMode.ESTOP}),
  ControlMode.BRAKING: frozenset({ControlMode.BRAKED, ControlMode.ESTOP}),
  ControlMode.BRAKED:  frozenset({ControlMode.NORMAL, ControlMode.ESTOP}),
  ControlMode.ESTOP:   frozenset({ControlMode.NORMAL}),
}


class InvalidTransition(RuntimeError):
  """An illegal mode change was attempted (e.g. NORMAL straight to BRAKED)."""


@dataclass(frozen=True, slots=True)
class EstopLatch:
  """Why the machine is latched in ESTOP: a reason, plus an opaque payload.

  The payload is whatever the owner wants observers to see about the stop —
  the control loop puts its ``BreachRecord`` there. The machine clears the
  latch on the edge out of ESTOP, so it exists only while the machine is
  latched; a machine that starts in ESTOP has no latch.
  """
  reason:  str
  payload: Any = None


class ControlModeMachine:
  """Thread-safe mode state for the control loop.

  Requests come from any thread; the transitions that *advance* the machine
  (``braked``) are driven by the control thread as its trajectory progresses.
  Every call holds one lock from its first check to its last write, so another
  thread's e-stop cannot land between the two. Mutations notify waiters, so
  ``wait_for`` never misses an edge between the check and the wait. The ESTOP
  latch lives under the same lock as the mode, so ``snapshot`` readers never
  see a mode and a latch from different sides of a transition.
  """

  def __init__(self, mode: ControlMode = ControlMode.NORMAL) -> None:
    self._mode = mode
    # Whether _mode changed since the last take(); see that method.
    self._entered = False
    # The ESTOP latch: why the machine is frozen, None when not latched.
    self._latch: EstopLatch | None = None
    # Counts stops requested or escalated; names the one in effect.
    self._stop_id = 0
    # An RLock so callers can check-and-transition inside one hold.
    self._cond = threading.Condition(threading.RLock())

  @property
  def mode(self) -> ControlMode:
    with self._cond:
      return self._mode

  # -- transitions ----------------------------------------------------------

  def _to(self, target: ControlMode) -> ControlMode:
    """Move to ``target``; a no-op if already there. Returns the new mode."""
    with self._cond:
      if self._mode is target:
        return self._mode
      if target not in _TRANSITIONS[self._mode]:
        raise InvalidTransition(f"cannot go from {self._mode.value} to {target.value}")
      self._mode    = target
      if target is not ControlMode.ESTOP:
        self._latch = None        # the latch dies on the edge out of ESTOP
      if target in (ControlMode.BRAKING, ControlMode.ESTOP):
        self._stop_id += 1
      self._entered = True
      self._cond.notify_all()
      return self._mode

  def latch_estop(self, reason: str, payload: Any = None) -> bool:
    """Latch an immediate freeze, recording why.

    Legal from every mode; never refused — escalating to a hard stop must not
    depend on what the loop was doing. Returns True when this call performed
    the latch; False when the machine was already in ESTOP, in which case the
    existing latch — its reason and payload — is left untouched, so a latched
    stop is announced exactly once no matter how many threads request it.
    """
    with self._cond:
      if self._mode is ControlMode.ESTOP:
        return False
      self._to(ControlMode.ESTOP)
      self._latch = EstopLatch(reason, payload)
      return True

  def update_latch(self, fn: Callable[[Any], Any]) -> None:
    """Refresh the latch's payload: replace it with ``fn(old)``, under the lock.

    No-op when the machine is not latched. Lets the owner update measurement
    fields of the payload — the loop refreshes the breach's latest tip
    position while the stop holds — without a read-modify-write race against
    ``snapshot`` readers.
    """
    with self._cond:
      if self._latch is not None:
        self._latch = EstopLatch(self._latch.reason, fn(self._latch.payload))

  def request_brake(self) -> ControlMode:
    """Ask for a graceful coast-to-stop.

    Ignored once the arm is already stopping or stopped (BRAKING/BRAKED are
    idempotent) and refused under ESTOP: a latched freeze outranks a graceful
    stop, and silently downgrading it would command motion on an e-stopped arm.
    """
    with self._cond:
      if self._mode.stopping:
        return self._mode
      return self._to(ControlMode.BRAKING)

  def braked(self) -> ControlMode:
    """Control thread: the coast-to-stop segment has finished.

    Only meaningful while BRAKING; ignored otherwise so a late call cannot
    pull an e-stopped arm back into a merely-braked state.
    """
    with self._cond:
      if self._mode is not ControlMode.BRAKING:
        return self._mode
      return self._to(ControlMode.BRAKED)

  def release(self, stop_id: int) -> ControlMode:
    """Clear a latched stop and resume normal operation.

    ``stop_id`` (from ``snapshot``) names the stop the caller means to clear;
    the release is refused if a newer one has replaced it.

    Refused while BRAKING — the arm is still moving, and resuming mid-coast
    would hand a partly-stopped trajectory back to the policy. Wait for BRAKED.
    """
    with self._cond:
      if self._mode is ControlMode.NORMAL:
        return self._mode
      if stop_id != self._stop_id:
        raise InvalidTransition(
          f"cannot release stale stop {stop_id}: the arm is now in {self._mode.value} under stop {self._stop_id}")
      if self._mode is ControlMode.BRAKING:
        raise InvalidTransition("cannot release while braking; wait for the coast-down to finish")
      return self._to(ControlMode.NORMAL)

  # -- observation ----------------------------------------------------------

  def snapshot(self) -> tuple[ControlMode, EstopLatch | None, int]:
    """The mode, its latch and the stop id, read under one lock.

    The stop id is what ``release`` takes; it only means something in a
    stopping mode.
    """
    with self._cond:
      return self._mode, self._latch, self._stop_id

  def take(self) -> tuple[ControlMode, bool]:
    """The current mode, plus whether this is the first read since it changed."""
    with self._cond:
      entered, self._entered = self._entered, False
      if entered:
        self._cond.notify_all()        # for wait_taken
      return self._mode, entered

  def wait_for(self, mode: ControlMode, timeout: float | None = None) -> bool:
    """Block until the machine is in ``mode``; return whether it got there.

    Returns immediately when already in ``mode``. A ``False`` return means the
    timeout elapsed first — the caller decides whether that is fatal.
    """
    with self._cond:
      return bool(self._cond.wait_for(lambda: self._mode is mode, timeout))

  def wait_taken(self, mode: ControlMode, timeout: float | None = None) -> bool:
    """Like ``wait_for``, but until the control thread has seen ``mode`` too."""
    with self._cond:
      return bool(self._cond.wait_for(lambda: self._mode is mode and not self._entered, timeout))
