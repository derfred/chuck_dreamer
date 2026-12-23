from __future__ import annotations

import threading

import chuck_rt
import numpy as np

from ..policy import Action
from .control_state import ControlState, state_from_native


class ControlChannel:
  """Thread-safe latest-wins exchange: actions up, control state down.

  The slots the control thread uses live in Rust (``native``), so exchanging
  with it never waits for Python. This side keeps the :class:`Action` object
  for :meth:`get` and checks it before the control thread sees it: a policy
  that publishes nonsense fails in its own thread.
  """

  def __init__(self) -> None:
    self.native                 = chuck_rt.Channel()
    self.n_joints: int | None   = None   # set by the control loop; None: not checked
    self._lock                  = threading.Lock()
    self._action: Action | None = None

  # -- policy -> control -----------------------------------------------------

  def publish(self, action: Action) -> None:
    """Overwrite the action slot with ``action`` (policy thread).

    Raises :class:`~chuck_dreamer.policy.ActionSpaceError` for a Cartesian
    action nobody resolved, ``ValueError`` for joints that are not finite or
    not as many as the arm has.
    """
    q = action.q
    if self.n_joints is not None and q.size != self.n_joints:
      raise ValueError(f"the action has {q.size} joints, the arm {self.n_joints}")
    if not np.all(np.isfinite(q)):
      raise ValueError(f"the action is not finite: q={q.tolist()}")
    with self._lock:       # both slots change together
      self.native.publish(q, action.seq, float(action.obs.t), action.t_created)
      self._action = action

  def get(self) -> Action | None:
    """Most recent action, or ``None`` before any publish."""
    with self._lock:
      return self._action

  @property
  def seq(self) -> int:
    """``seq`` of the pending action; ``0`` before any publish."""
    action = self.get()
    return 0 if action is None else action.seq

  # -- control -> policy -----------------------------------------------------

  def publish_state(self, state: ControlState) -> None:
    self.native.publish_state(state)

  def state(self) -> ControlState | None:
    native = self.native.state()
    return None if native is None else state_from_native(native)
