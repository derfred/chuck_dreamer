"""Client-server mode: a persistent plant, remote policies over a unix socket.

``main.py serve`` runs :class:`RuntimeServer`: it boots the :class:`~chuck_dreamer.runtime.harness.Plant`
once (backend + control loop + sensors + leader + telemetry — the expensive and
hardware-owning part), then accepts policy clients on a unix socket. A client
(``main.py run --remote <socket>``, see :func:`chuck_dreamer.runtime.remote.run_policy_client`)
starts a *session*: the server wraps the connection in a
:class:`~chuck_dreamer.runtime.remote.RemotePolicy`, runs a
:class:`~chuck_dreamer.runtime.harness.PolicyLoop` on it, and records one
episode. When the session ends — duration elapsed, ``session.stop``, client
disconnect, or server shutdown — the policy loop stops and the control loop
**brakes and holds** (torque stays on); only server shutdown disconnects the
backend and drops torque.

RPCs (any connection): ``session.start`` / ``session.stop``, ``status``,
``estop`` / ``brake`` / ``release`` (mapped onto the control loop's existing
thread-safe mode API), ``set`` (live config, whitelisted — see
:data:`chuck_dreamer.runtime.control_loop.LIVE_CONFIG_KEYS`), ``config``.

One session at a time: two policies publishing setpoints to one arm must be
impossible by construction, and the latest-wins channel alone cannot guarantee
that across processes.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import signal
import socket
import threading
import time
from pathlib import Path
from typing import Any, cast

from omegaconf import DictConfig, OmegaConf

from ..policy import Action
from .control_mode import ControlMode
from .harness import Plant, PolicyLoop, build_output, run_viewer_loop, _install_sigint
from .recording import EpisodeAware, EpisodeOutput, RecordingSink, component_name
from .registry import BACKEND_SHORTHANDS
from .remote import RemotePolicy
from .rerun_sink import RerunSink
from .telemetry import DiscardSink
from . import transport

logger = logging.getLogger(__name__)


class _Session:
  """One client's run: a RemotePolicy loop + one episode recording."""

  def __init__(
    self,
    *,
    conn: transport.Connection,
    policy_name: str,
    params: dict[str, Any],
    output: EpisodeOutput,
    sink: RecordingSink,
    policy: RemotePolicy,
    loop: PolicyLoop,
    duration_s: float | None,
  ) -> None:
    self.conn        = conn
    self.policy_name = policy_name
    self.params      = params
    self.output      = output
    self.sink        = sink
    self.policy      = policy
    self.loop        = loop
    self.duration_s  = duration_s
    self.end_event   = threading.Event()
    self.started_at  = time.time()


class RuntimeServer:
  """Persistent runtime: plant once, sessions many."""

  def __init__(self, cfg: DictConfig) -> None:
    self.cfg    = cfg
    self.plant  = Plant(cfg)
    rt          = cfg.runtime
    self._socket_path      = Path(str(rt.server.socket_path))
    self._action_timeout_s = float(rt.server.action_timeout_s)
    self._viewer_enabled   = bool(rt.viewer.enabled)

    self._shutdown       = threading.Event()
    self._started        = False
    self._listener: socket.socket | None = None
    self._accept_thread: threading.Thread | None = None
    self._conns: set[transport.Connection] = set()
    self._conns_lock     = threading.Lock()
    self._session_lock   = threading.Lock()
    self._session: _Session | None = None
    self._idle_sink: DiscardSink | None = None
    self._session_seq    = 0

  # -- lifecycle ---------------------------------------------------------------

  def start(self) -> None:
    """Boot the plant and start listening; does not block."""
    if self._started:
      return
    self._started = True
    self.plant.start()
    # Between sessions something must drain the telemetry queue (the control
    # loop emits every tick), so an idle DiscardSink runs until the first
    # session's real sink takes over.
    self._idle_sink = DiscardSink(self.plant.telemetry)
    self._idle_sink.start()
    self._listener = transport.listen(self._socket_path)
    self._accept_thread = threading.Thread(
      target=self._accept_loop, name="runtime-accept", daemon=True)
    self._accept_thread.start()
    logger.info("runtime server listening on %s", self._socket_path)

  def serve(self) -> None:
    """Start, then block on the main thread until SIGINT / shutdown()."""
    installed = _install_sigint(self.request_shutdown)
    self.start()
    try:
      if self._viewer_enabled:
        run_viewer_loop(self.plant.backend, self._shutdown, None)
      else:
        self._shutdown.wait()
    finally:
      if installed is not None:
        signal.signal(signal.SIGINT, installed)
      self.shutdown()

  def request_shutdown(self) -> None:
    self._shutdown.set()

  def shutdown(self) -> None:
    """End any session, stop accepting, tear the plant down (drops torque)."""
    self._shutdown.set()
    with self._session_lock:
      session = self._session
    if session is not None:
      self._end_session(session, "server_shutdown")
    if self._listener is not None:
      try:
        self._listener.close()
      except OSError:
        pass
      self._listener = None
    if self._accept_thread is not None:
      self._accept_thread.join(timeout=2.0)
      self._accept_thread = None
    # Unblock the per-client readers so their threads can exit.
    with self._conns_lock:
      conns = list(self._conns)
    for c in conns:
      c.close()
    self.plant.stop()
    if self._idle_sink is not None:
      self._idle_sink.stop()
      self._idle_sink = None
    try:
      self._socket_path.unlink(missing_ok=True)
    except OSError:
      pass
    if self.plant.telemetry.dropped:
      logger.warning("dropped %d telemetry records (queue full)", self.plant.telemetry.dropped)

  # -- accept + client reader ---------------------------------------------------

  def _accept_loop(self) -> None:
    assert self._listener is not None
    while not self._shutdown.is_set():
      try:
        sock, _ = self._listener.accept()
      except socket.timeout:
        continue
      except OSError:
        break
      threading.Thread(
        target=self._handle_client, args=(sock,),
        name="runtime-client", daemon=True).start()

  def _handle_client(self, sock: socket.socket) -> None:
    conn = transport.Connection(sock)
    with self._conns_lock:
      self._conns.add(conn)
    try:
      msg = conn.recv()
      if not isinstance(msg, dict) or msg.get("kind") != "hello":
        _safe_send(conn, {"kind": "error", "detail": "first message must be hello"})
        return
      if msg.get("protocol") != transport.PROTOCOL_VERSION:
        _safe_send(conn, {"kind": "error", "detail": (
          f"protocol mismatch: client {msg.get('protocol')}, "
          f"server {transport.PROTOCOL_VERSION}")})
        return
      _safe_send(conn, {
        "kind": "hello_ack", "protocol": transport.PROTOCOL_VERSION,
        "backend": component_name(str(self.cfg.runtime.backend.target), BACKEND_SHORTHANDS),
        "n_joints": self.plant.backend.n_joints,
        "modalities": sorted(self.plant.available),
      })
      while not self._shutdown.is_set():
        try:
          msg = conn.recv()
        except Exception as exc:                                # noqa: BLE001
          logger.info("client connection ended: %s", exc)
          break
        if msg is None:
          break
        if not isinstance(msg, dict):
          continue
        kind = msg.get("kind")
        if kind == "rpc":
          result = self._dispatch_rpc(conn, msg)
          if not _safe_send(conn, {"kind": "rpc_result", "id": msg.get("id"), **result}):
            break
        elif kind == "action":
          with self._session_lock:
            session = self._session
          if session is not None and session.conn is conn and isinstance(msg.get("action"), Action):
            session.policy.deliver_action(int(msg.get("step", -1)), msg["action"])
        else:
          logger.warning("ignoring unknown message kind %r", kind)
    finally:
      with self._session_lock:
        session = self._session
      if session is not None and session.conn is conn:
        self._end_session(session, "client_disconnected")
      with self._conns_lock:
        self._conns.discard(conn)
      conn.close()

  # -- RPC dispatch ---------------------------------------------------------------

  def _dispatch_rpc(self, conn: transport.Connection, msg: dict) -> dict[str, Any]:
    method = str(msg.get("method", ""))
    params = msg.get("params") or {}
    try:
      if method == "session.start":
        result = self._start_session(conn, dict(params))
      elif method == "session.stop":
        result = self._stop_session(dict(params))
      elif method == "status":
        result = self._status()
      elif method == "estop":
        ok = self.plant.control_loop.request_estop(float(params.get("timeout", 2.0)))
        result = {"acknowledged": ok, "mode": self.plant.control_loop.mode.value}
      elif method == "brake":
        ok = self.plant.control_loop.stop_for_shutdown(float(params.get("timeout", 2.0)))
        result = {"acknowledged": ok, "mode": self.plant.control_loop.mode.value}
      elif method == "release":
        ok = self.plant.control_loop.release(float(params.get("timeout", 2.0)))
        result = {"acknowledged": ok, "mode": self.plant.control_loop.mode.value}
      elif method == "set":
        result = self._set_live(dict(params))
      elif method == "config":
        result = {"runtime_yaml": OmegaConf.to_yaml(self.cfg.runtime, resolve=True)}
      else:
        return {"ok": False, "error": f"unknown method {method!r}"}
      return {"ok": True, "result": result}
    except Exception as exc:                                 # noqa: BLE001
      logger.exception("rpc %s failed", method)
      return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

  # -- sessions -------------------------------------------------------------------

  def _start_session(self, conn: transport.Connection, params: dict[str, Any]) -> dict[str, Any]:
    with self._session_lock:
      if self._session is not None:
        raise RuntimeError(
          f"a session is already active (policy={self._session.policy_name!r}); "
          "session.stop it first")
      if not self.plant.control_loop.running:
        raise RuntimeError("control loop is not running; server not started?")

      unknown = params.keys() - {"policy", "duration_s", "policy_rate_hz", "logging", "live_config"}
      if unknown:
        raise ValueError(f"unsupported session parameters: {sorted(unknown)}")

      policy_name = str(params.get("policy") or "remote")
      duration_s  = params.get("duration_s")
      duration_s  = None if duration_s is None else float(duration_s)
      rate_hz     = float(params.get("policy_rate_hz") or self.cfg.runtime.policy_rate_hz)
      logging_ov  = dict(params.get("logging") or {})
      live_config = dict(params.get("live_config") or {})

      session_cfg = cast(DictConfig, OmegaConf.merge(
        self.cfg, OmegaConf.create({"runtime": {"logging": logging_ov}})))
      output = build_output(session_cfg, policy_name=policy_name)
      meta   = {**output.metadata,
                "session_params": json.dumps(params, default=str, sort_keys=True)}
      output = dataclasses.replace(output, metadata=meta)

      rerun_cfg = session_cfg.runtime.logging.get("rerun") or {}
      sink: RecordingSink
      if output.enabled:
        sink = RerunSink(
          output.dir, self.plant.telemetry, n_joints=self.plant.backend.n_joints,
          obs_queue_maxsize=int(rerun_cfg.get("obs_queue_maxsize", 256)),
          metadata=output.metadata,
        )
      else:
        sink = DiscardSink(self.plant.telemetry)

      policy = RemotePolicy(
        conn.send,
        action_timeout_s=self._action_timeout_s,
        on_event=lambda name, detail: self.plant.telemetry.emit_event(name, detail=detail),
      )
      loop = PolicyLoop(
        policy, self.plant.channel, self.plant.backend,
        rate_hz=rate_hz, leader=self.plant.leader,
        sensors=self.plant.sensors, perception=self.plant.perception,
        sink=sink, telemetry=self.plant.telemetry,
      )
      session = _Session(
        conn=conn, policy_name=policy_name, params=params, output=output, sink=sink,
        policy=policy, loop=loop, duration_s=duration_s,
      )
      # Apply all settings together before the policy can issue its first action.
      if live_config:
        ok, detail = self.plant.control_loop.request_config(live_config, timeout=5.0)
        if not ok:
          raise ValueError(f"live_config rejected: {detail}")
      self._session_seq += 1
      self._session = session

      # A concurrent stop must wait until the policy thread has started.
      # Swap the idle drain sink for the session's recording sink.
      if self._idle_sink is not None:
        self._idle_sink.stop()
        self._idle_sink = None
      for c in self._episode_aware():
        c.on_episode_start(output)
      sink.start(output.recording_id)

      # A session always starts from a released (or already normal) control loop;
      # a latched ESTOP is only cleared by an explicit release RPC.
      if self.plant.control_loop.mode is ControlMode.BRAKED:
        if not self.plant.control_loop.release(timeout=2.0):
          raise RuntimeError("control loop did not leave BRAKED; release it explicitly")

      session.loop.start()   # sends the reset frame to the client
      self.plant.telemetry.emit_event(
        "session_start", detail=f"policy={policy_name} recording={output.path}")

      if duration_s is not None:
        threading.Thread(
          target=self._duration_timer, args=(session, duration_s),
          name="runtime-session-timer", daemon=True).start()

      return {
        "session_id": self._session_seq,
        "policy":     policy_name,
        "recording":  str(output.path) if output.enabled else None,
        "duration_s": duration_s,
        "policy_rate_hz": rate_hz,
      }

  def _stop_session(self, params: dict[str, Any]) -> dict[str, Any]:
    with self._session_lock:
      session = self._session
    if session is None:
      raise RuntimeError("no active session")
    self._end_session(session, "session.stop")
    return {"ended": True}

  def _duration_timer(self, session: _Session, duration_s: float) -> None:
    if not session.end_event.wait(duration_s):
      self._end_session(session, "duration")

  def _end_session(self, session: _Session, reason: str) -> None:
    """End a session: stop the policy loop, brake and hold (torque stays on)."""
    with self._session_lock:
      if self._session is not session:
        return
      self._session = None
      session.end_event.set()
      session.policy.close()          # unblocks a pending act() immediately
      session.loop.stop()
      self.plant.control_loop.stop_for_shutdown(timeout=2.0)
      for c in self._episode_aware():
        try:
          c.on_episode_end(session.output.with_t0(session.sink.t0))
        except Exception:                                   # noqa: BLE001
          logger.exception("%s failed to finish its episode output", type(c).__name__)
      session.sink.stop()              # drains + flushes the episode's .rrd
      if self._idle_sink is None:
        self._idle_sink = DiscardSink(self.plant.telemetry)
        self._idle_sink.start()
      self.plant.telemetry.emit_event("session_end", detail=f"reason={reason}")
    _safe_send(session.conn, {"kind": "session_end", "reason": reason})
    logger.info("session ended (%s); control mode=%s (arm holds, torque on)",
                reason, self.plant.control_loop.mode.value)

  def _episode_aware(self) -> list[EpisodeAware]:
    return [c for c in (self.plant.backend,) if isinstance(c, EpisodeAware)]

  # -- status / live config ---------------------------------------------------------

  def _status(self) -> dict[str, Any]:
    cl = self.plant.control_loop
    try:
      q = self.plant.backend.last_positions().tolist()
    except Exception:                                       # noqa: BLE001
      q = None
    with self._session_lock:
      session = self._session
    return {
      "mode": cl.mode.value,
      "ticks": cl.ticks,
      "control_running": cl.running,
      "n_joints": self.plant.backend.n_joints,
      "q": q,
      "channel_seq": self.plant.channel.seq,
      "socket": str(self._socket_path),
      "session": None if session is None else {
        "policy":       session.policy_name,
        "recording":    str(session.output.path) if session.output.enabled else None,
        "started_at":   session.started_at,
        "duration_s":   session.duration_s,
        "policy_steps": session.loop.steps,
      },
    }

  def _set_live(self, params: dict[str, Any]) -> dict[str, Any]:
    """``set`` RPC: change a whitelisted live-config key; validated server-side."""
    key = str(params.get("key", ""))
    if key.startswith("control_loop."):
      key = key[len("control_loop."):]
    if key == "policy_rate_hz":
      with self._session_lock:
        session = self._session
      if session is None:
        raise ValueError("no active session; policy_rate_hz is session-scoped")
      session.loop.set_rate_hz(float(params["value"]))
      return {"key": key, "rate_hz": session.loop.rate_hz}
    if "value" not in params:
      raise ValueError("set needs {key, value}")
    ok, detail = self.plant.control_loop.request_config(
      {key: params["value"]}, timeout=float(params.get("timeout", 5.0)))
    if not ok:
      raise ValueError(detail or "rejected")
    return {"key": key, "applied": True}


def _safe_send(conn: transport.Connection, msg: dict) -> bool:
  try:
    conn.send(msg)
    return True
  except (ConnectionError, OSError):
    return False
