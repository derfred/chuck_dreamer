"""A connection to ``chuckd``, and the session a policy drives the arm in."""

from __future__ import annotations

import os
import socket
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Iterator, Mapping, Sequence
from urllib.parse import urlsplit

import numpy as np

from . import protocol
from .protocol import SessionEnded
from .robot import Robot


@dataclass(frozen=True)
class Observation:
  """The latest sample of each modality, as of one moment."""

  id:      int | None             # names it in `act` and `log`; None for an onlooker
  t:       float | None           # session time, s; stands still while paused
  session: int | None             # the running session, whoever holds it
  paused:  bool
  mode:    str
  faults:  tuple[str, ...]
  data:    dict[str, np.ndarray]
  age_s:   dict[str, float]       # of each sample
  missing: tuple[str, ...]        # modalities without a sample at present

  def __getitem__(self, modality: str) -> np.ndarray:
    return self.data[modality]


@dataclass(frozen=True)
class ActResult:
  accepted:   bool
  reason:     str | None     # "paused" or "stale_observation"
  ik_error_m: float | None   # from a Cartesian target to the point the arm goes to
  ik_error_rad: float | None = None    # from the orientation asked for, if one was


class Daemon:
  """One connection. It may hold one session; watching and stopping need none.

  Methods may be called from any thread, but each waits for the one before. To
  stop an arm that something else is driving, use a connection of its own.

  ``address`` is the daemon's socket, or ``tcp://host:port`` for one on another
  computer. That needs its token: ``token``, or ``$CHUCKD_TOKEN``. The connection
  is not encrypted. ``images`` is ``raw`` or ``jpeg``, how they are sent; by
  default ``jpeg`` over the network, which is smaller and not quite the same.
  """

  def __init__(
    self,
    address: str | Path,
    *,
    token: str | None = None,
    images: str | None = None,
    timeout_s: float = 10.0,
  ) -> None:
    remote = _host_and_port(str(address))
    hello: dict[str, Any] = {"protocol": protocol.VERSION}
    if remote is not None:
      hello["token"] = token or os.environ.get("CHUCKD_TOKEN")
    self._hello   = hello
    self._images  = images or ("raw" if remote is None else "jpeg")
    self._lock    = threading.Lock()
    self._last_id = 0
    self._broken  = False
    self._sock    = _connect(str(address), remote, timeout_s)
    try:
      #: What the daemon offers, as it says it; `robot` is the same with types.
      self.info = self.request("hello", **self._hello)
    except BaseException:
      self._sock.close()
      raise

  @property
  def robot(self) -> Robot:
    """What the daemon offers: arm, modalities, action spaces, safety profiles."""
    return Robot.from_info(self.info)

  def request(self, op: str, **fields: Any) -> dict[str, Any]:
    """Send one request and return the fields of its reply."""
    with self._lock:
      if self._broken:
        raise ConnectionError("the connection to the daemon is broken")
      self._last_id += 1
      # Until the reply is here in full, the next one could be mistaken for it.
      self._broken = True
      try:
        protocol.send(self._sock, {"id": self._last_id, "op": op, **fields})
        reply = protocol.receive(self._sock)
      except ConnectionError:
        raise
      except OSError as e:           # too long without an answer, or no way there
        raise ConnectionError(f"the daemon does not answer: {e}") from e
      if reply.pop("id", None) != self._last_id:
        raise ConnectionError("the daemon answered a different request")
      self._broken = False
    if "error" in reply:
      raise protocol.error(reply["error"])
    return reply

  def session(
    self,
    client: str,
    *,
    rate_hz: float,
    modalities: Sequence[str] = ("joints",),
    action_space: str = "joints",
    profile: str | None = None,
    recording: bool | Mapping[str, Any] = False,
  ) -> Arm:
    """Take control of the arm.

    ``modalities`` are those of ``info["modalities"]`` that observations should
    have. An image, ``camera/...``, is ``(height, width, 3)``, uint8, RGB. If its
    camera is lost later on, observations have it in ``missing`` instead.

    ``action_space`` is one of ``info["action_spaces"]`` and says what
    :meth:`Arm.act` takes: ``joints``, or the tip in the coordinates of the arm,
    ``cartesian/arm``, or of the table, ``cartesian/table``.

    ``client`` is a name for operators to see. ``profile`` is one of
    ``info["safety_profiles"]``, or ``None`` for the daemon's default.
    ``recording`` is whether the daemon records the session, or a map with a
    ``prefix`` for its name and ``metadata``, a map of strings to keep with it.
    """
    record = {"enabled": True, **recording} if isinstance(recording, Mapping) else {"enabled": bool(recording)}
    started = self.request(
      "session.start", client=client, profile=profile, action_space=action_space,
      policy_rate_hz=rate_hz, modalities=list(modalities),
      recording=record)
    return Arm(self, started, rate_hz, action_space)

  def observe(self, modalities: Sequence[str] | None = None) -> Observation:
    r = self.request("observe", images=self._images,
                     modalities=None if modalities is None else list(modalities))
    return Observation(
      id=r["obs"], t=r["t"], session=r["session"], paused=r["paused"], mode=r["mode"],
      faults=tuple(r["faults"]), missing=tuple(r["missing"]),
      data={name: protocol.decode_array(s["value"]) for name, s in r["data"].items()},
      age_s={name: s["age_s"] for name, s in r["data"].items()})

  def status(self) -> dict[str, Any]:
    return self.request("status")

  def pause(self) -> dict[str, Any]:
    """Brake and hold; the session stays."""
    return self.request("pause")

  def resume(self) -> dict[str, Any]:
    return self.request("resume")

  def estop(self, reason: str = "requested") -> dict[str, Any]:
    """Freeze the arm at once, and end the session."""
    return self.request("estop", reason=reason)

  def release(self, estop: int) -> dict[str, Any]:
    """Clear e-stop number ``estop``, as named by :meth:`status`."""
    return self.request("release", estop=estop)

  def limp(self, estop: int | None = None) -> dict[str, Any]:
    """Take the torque off the arm, to move it by hand. IT DROPS: support it.

    Not during a session. If the arm is e-stopped, name the e-stop, which this
    clears; that is also the way to bring back an arm that is outside its box.
    """
    return self.request("limp", estop=estop)

  def return_to(self, pose: str, estop: int | None = None) -> dict[str, Any]:
    """Have the arm go to its ``home`` or ``rest`` pose by itself, slowly.

    IT MOVES WHATEVER ITS STATE: this ends a session, clears the e-stop if it is
    named, has a limp arm hold, and does not mind the box. Returns at once;
    :meth:`status` has the mode ``returning`` until it is there.
    :meth:`estop` and :meth:`hold` stop it on the way.
    """
    return self.request("return", to=pose, estop=estop)

  def hold(self) -> dict[str, Any]:
    """Have an arm that is limp, or returning, hold the pose it is in."""
    return self.request("hold")

  def reload(self) -> list[str]:
    """Have the daemon read its config file again, and say what has changed.

    It takes over safety profiles, timeouts and the recording directory. If
    anything else has changed, or the file has a mistake, it takes over nothing
    and this raises. The arm must not be moving: a policy has to be paused, and
    goes on with the new limits.
    """
    changed   = self.request("reload")["changed"]
    self.info = self.request("hello", **self._hello)
    return list(changed)

  def end_session(self, *, force: bool = False) -> None:
    """End the session; ``force``, also one that another connection holds."""
    self.request("session.end", force=force)

  def close(self) -> None:
    """Hang up. A session that is still running ends, and the arm holds."""
    self._broken = True
    self._sock.close()

  def __enter__(self) -> Daemon:
    return self

  def __exit__(self, *exc: object) -> None:
    self.close()


class Arm:
  """A running session, and with it control of the arm."""

  def __init__(self, daemon: Daemon, started: dict[str, Any], rate_hz: float,
               action_space: str = "joints") -> None:
    self.daemon    = daemon
    self.id        = int(started["session"])
    self.profile   = str(started["profile"])
    self.start_q   = np.asarray(started["q"], dtype=np.float64)     # rad, where the arm is
    self.home_q    = np.asarray(started["home"], dtype=np.float64)  # rad, where experiments start
    self.recording = started["recording"]                           # its name, or None
    self.action_space = action_space
    self._period   = 1.0 / rate_hz

  def steps(self) -> Iterator[Observation]:
    """New observations at the policy rate, none while paused.

    A step that takes too long delays the next ones rather than having them
    follow in a burst. Raises :class:`SessionEnded` once the session is over.
    """
    due = time.monotonic()
    while True:
      obs = self.observe()
      if not obs.paused:
        yield obs
      due = max(due + self._period, time.monotonic())
      time.sleep(max(0.0, due - time.monotonic()))

  def observe(self) -> Observation:
    obs = self.daemon.observe()
    if obs.session != self.id:
      last = self.daemon.status()["last_session"]
      reason = last["reason"] if last and last["id"] == self.id else "it ended some time ago"
      raise SessionEnded("session_ended", reason)
    return obs

  def act(
    self,
    obs: Observation,
    q: Any = None,
    *,
    pos: Any = None,
    quat: Any = None,
    jaw: float | None = None,
  ) -> ActResult:
    """Head for a target computed from ``obs``.

    ``q``, rad, in the action space ``joints``. In a Cartesian one ``pos``, m,
    and ``jaw``, rad, and optionally ``quat``, ``[w, x, y, z]``, as in the
    modality ``tip_quat/...``. The arm has five joints to place the tip: it goes
    to ``pos`` and turns towards ``quat`` as far as it then can. A target out of
    reach has it go to the nearest point it finds; ``ik_error_m`` says how far
    off that is.

    An action that comes too late, or while paused, is not accepted, and the
    policy can go on with the next observation. An invalid one raises.
    """
    r = self.daemon.request(
      "act", obs=obs.id, q=_floats(q), pos=_floats(pos), quat=_floats(quat),
      jaw=None if jaw is None else float(jaw))
    return ActResult(accepted=r["accepted"], reason=r["reason"], ik_error_m=r["ik_error_m"],
                     ik_error_rad=r["ik_error_rad"])

  def log(self, obs: Observation, values: Mapping[str, Any] | None = None, /, **metrics: Any) -> None:
    """Add numbers, strings and arrays about ``obs`` to the recording.

    They appear there as ``metrics/<name>``, at the time of ``obs``: vectors as
    curves, ``(height, width, 3)`` of ``uint8`` as an image, other arrays as
    tensors. ``values`` is for names such as ``plan/cost``.
    """
    self.record(obs, {**(values or {}), **metrics})

  def record(self, obs: Observation, metrics: Mapping[str, Any], lines: Sequence[Mapping[str, Any]] = ()) -> None:
    """The same, together with ``lines`` of text: ``level`` (info, warn or error),
    ``text``, and ``age_s``, how long ago that was. Those appear as ``policy/log``."""
    self.daemon.request("log", obs=obs.id, lines=list(lines), **encode_metrics(metrics))

  def end(self) -> None:
    """Brake, hold, and give up control. Fine if the session is already over."""
    try:
      self.daemon.end_session()
    except SessionEnded:
      pass

  def __enter__(self) -> Arm:
    return self

  def __exit__(
    self,
    kind: type[BaseException] | None,
    exc: BaseException | None,
    traceback: TracebackType | None,
  ) -> None:
    try:
      self.end()
    except OSError:
      # Losing the connection has ended the session too. Do not hide what
      # brought us here, if anything did.
      if exc is None:
        raise


def encode_metrics(metrics: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
  """By their kind, as in the request ``log``. Raises for what cannot be sent."""
  scalars: dict[str, float] = {}
  text:    dict[str, str]   = {}
  arrays:  dict[str, Any]   = {}
  for name, value in metrics.items():
    if isinstance(value, str):
      text[name] = value
    elif np.ndim(value) == 0:
      scalars[name] = float(value)
    else:
      arrays[name] = protocol.encode_array(value)
  return {"scalars": scalars, "text": text, "arrays": arrays}


def _host_and_port(address: str) -> tuple[str, int] | None:
  """Of ``tcp://host:port``; ``None`` for the path of a socket."""
  if "://" not in address:
    return None
  url = urlsplit(address)
  if url.scheme != "tcp" or not url.hostname or not url.port or url.username or url.path:
    raise ValueError(f"a daemon is at the path of a socket or at tcp://host:port, not {address!r}")
  return url.hostname, url.port


def _connect(path: str, remote: tuple[str, int] | None, timeout_s: float) -> socket.socket:
  if remote is not None:
    sock = socket.create_connection(remote, timeout_s)
    # An observation and its action are small, and each waits for the other.
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock
  sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
  try:
    sock.settimeout(timeout_s)
    sock.connect(path)
  except BaseException:
    sock.close()
    raise
  return sock


def _floats(value: Any) -> list[float] | None:
  if value is None:
    return None
  array = np.asarray(value, dtype=np.float64)
  if array.ndim != 1:
    raise ValueError(f"a target is a vector, not of shape {array.shape}")
  return [float(x) for x in array]
