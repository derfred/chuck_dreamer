"""The remote-policy seam: policy in its own process, plant in the server.

Two halves of one protocol:

* :class:`RemotePolicy` (server side) is a :class:`~chuck_dreamer.policy.Policy`
  that forwards every observation to the connected client and blocks — bounded by
  ``action_timeout_s`` — for the :class:`~chuck_dreamer.policy.Action` the
  client sends back. The :class:`~chuck_dreamer.runtime.harness.PolicyLoop`
  cannot tell it apart from a local policy: pacing, recording and overrun
  telemetry all stay server-side, and the safety-critical control loop is
  untouched. On timeout or disconnect ``act`` returns ``None`` (the loop keeps
  the last setpoint and the trajectory coasts to a stop) and the disconnect
  callback lets the server end the session (brake + hold, torque stays on).

* :func:`run_policy_client` (client side, ``main.py run --remote``) builds the
  policy from the local config, connects, starts a session and then just
  answers: ``reset`` -> ``policy.reset``, ``obs`` -> ``policy.act`` -> ``action``.

Wire messages (see :mod:`~chuck_dreamer.runtime.transport`):
server -> client ``{"kind": "reset", "start": qpos}``,
``{"kind": "obs", "step": n, "obs": RuntimeObservation}``,
``{"kind": "session_end", "reason": ...}``, plus ``rpc_result`` frames;
client -> server ``{"kind": "action", "step": n, "action": Action}`` and
``rpc`` frames.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Any, Callable

from ..policy import Action

if TYPE_CHECKING:
  from omegaconf import DictConfig

logger = logging.getLogger(__name__)


class RemotePolicy:
  """Server-side adapter: a :class:`Policy` whose brain runs in another process.

  ``send`` is the server->client stream of the session's connection. Actions
  arrive on the connection's reader thread via :meth:`deliver_action`; ``act``
  (policy-loop thread) waits for the one matching its step.
  """

  def __init__(
    self,
    send: Callable[[dict], None],
    *,
    action_timeout_s: float,
    on_event: Callable[[str, str], None] | None = None,
    on_disconnect: Callable[[], None] | None = None,
  ) -> None:
    if action_timeout_s <= 0:
      raise ValueError("action_timeout_s must be positive")
    self._send         = send
    self._timeout_s    = float(action_timeout_s)
    self._on_event     = on_event
    self._on_disconnect = on_disconnect
    self._cond         = threading.Condition()
    self._actions: dict[int, Action] = {}
    self._step         = 0
    self._closed       = False

  # -- Policy protocol --------------------------------------------------------

  def reset(self, start: Any) -> None:
    """Forward the loop's reset anchor (the backend's home pose) to the client."""
    try:
      self._send({"kind": "reset", "start": start})
    except (ConnectionError, OSError):
      self.close()

  def act(self, obs: Any) -> Action | None:
    """Ship the observation out and wait, bounded, for the client's action."""
    with self._cond:
      if self._closed:
        return None
      step = self._step
      self._step += 1
    try:
      self._send({"kind": "obs", "step": step, "obs": obs})
    except (ConnectionError, OSError):
      self.close()
      return None

    deadline = time.monotonic() + self._timeout_s
    with self._cond:
      while step not in self._actions and not self._closed:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
          break
        self._cond.wait(remaining)
      action = self._actions.pop(step, None)
      closed = self._closed
    if action is not None:
      return action
    if not closed and self._on_event is not None:
      self._on_event("remote_action_timeout", f"step={step} waited {self._timeout_s:.3f}s")
    return None

  # -- called by the connection reader thread ---------------------------------

  def deliver_action(self, step: int, action: Action) -> None:
    """Hand a client-sent action to the waiting ``act`` (any step)."""
    with self._cond:
      self._actions[step] = action
      self._cond.notify_all()

  def close(self) -> None:
    """Mark the policy dead: pending and future ``act`` calls return ``None``."""
    with self._cond:
      if self._closed:
        return
      self._closed = True
      self._cond.notify_all()
    if self._on_disconnect is not None:
      try:
        self._on_disconnect()
      except Exception:                                     # noqa: BLE001
        logger.exception("on_disconnect callback failed")


def run_policy_client(
  socket_path: str,
  cfg: "DictConfig",
  *,
  session_params: dict[str, Any] | None = None,
  echo: Callable[[str], None] = print,
) -> dict[str, Any]:
  """Run one session as a remote policy client; returns the session summary.

  Connects to the server at ``socket_path``, builds the policy from
  ``cfg.runtime.policy`` *in this process* (this is where the heavy model load
  lives — the server never imports it), starts a session with
  ``session_params`` and then answers the observation stream until the server
  ends the session (duration, stop RPC, or shutdown) or the connection dies.
  """
  from .harness import build_policy
  from .transport import PROTOCOL_VERSION, connect

  policy = build_policy(cfg.runtime)
  conn   = connect(socket_path)
  try:
    conn.send({"kind": "hello", "protocol": PROTOCOL_VERSION})
    ack = conn.recv()
    if not isinstance(ack, dict) or ack.get("kind") != "hello_ack":
      raise ConnectionError(f"server did not greet: {ack!r}")
    if ack.get("protocol") != PROTOCOL_VERSION:
      raise ConnectionError(
        f"protocol mismatch: client {PROTOCOL_VERSION}, server {ack.get('protocol')}")
    echo(f"connected to {socket_path}: backend={ack.get('backend')} "
         f"n_joints={ack.get('n_joints')} modalities={sorted(ack.get('modalities') or [])}")

    conn.send({"kind": "rpc", "id": 1, "method": "session.start",
               "params": dict(session_params or {})})

    summary: dict[str, Any] = {}
    while True:
      msg = conn.recv()
      if msg is None:
        break                                     # server went away
      kind = msg.get("kind")
      if kind == "reset":
        policy.reset(msg["start"])
      elif kind == "obs":
        action = policy.act(msg["obs"])
        if action is not None:
          conn.send({"kind": "action", "step": msg["step"], "action": action})
      elif kind == "rpc_result" and msg.get("id") == 1:
        if not msg.get("ok"):
          raise RuntimeError(f"session.start rejected: {msg.get('error')}")
        summary = msg.get("result") or {}
        echo(f"session started: {summary}")
      elif kind == "session_end":
        summary["end_reason"] = msg.get("reason", "")
        break
      elif kind == "error":
        echo(f"server error: {msg.get('detail')}")
    return summary
  finally:
    conn.close()
