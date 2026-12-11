"""WiZ plug control over the local LAN, send-and-verify (S3.1).

This is the most safety-critical code in Slice 3. WiZ plugs are driven over
**UDP** (port 38899, JSON requests; see WizBulb) — an unacknowledged,
best-effort transport. A lost power-off command leaves the actuator in the wrong state
with no indication. For a safety actuator, "sent" is not "done".

Every state change is therefore **send-and-verify**:

  1. Issue the command (turn_off / turn_on).
  2. Read the state back (getPilot).
  3. If the read-back matches the intent -> success.
  4. Otherwise retry, up to a small bounded number of attempts with a short
     delay between them.
  5. If all attempts fail -> raise PlugError. We do NOT pretend success;
     the operator and any future safety logic must see the failure.

The device I/O is async; the sync FastAPI handlers call `set_state` which
drives the async work to completion in its own event loop. The real device
is hidden behind the `Bulb` protocol so tests can substitute
a fake (including one that drops commands, the failure mode we must surface).
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, replace
from typing import Protocol

log = logging.getLogger(__name__)


class Bulb(Protocol):
  """What the controller needs from a device: switch it, read it back.

  Kept minimal so a fake bulb (tests) and the real device (WizBulb) are
  interchangeable. All methods are async.
  """

  async def turn_on(self) -> None: ...

  async def turn_off(self) -> None: ...

  async def is_on(self) -> bool:
    """Read the plug's current power state back from the device (getPilot)."""
    ...


class PlugError(RuntimeError):
  """Raised when a state change could not be verified after all retries.

  `name` identifies the plug; `observed` is the last state read back (None if
  the read itself failed / the device was unreachable).
  """

  def __init__(self, name: str, intent: bool, observed: bool | None, detail: str) -> None:
    super().__init__(detail)
    self.name = name
    self.intent = intent
    self.observed = observed
    self.detail = detail


@dataclass(frozen=True)
class PlugConfig:
  name: str
  address: str
  retries: int = 3
  retry_delay_s: float = 0.2
  # Display name for the dashboard; build_control_plane defaults it to `name`.
  label: str = ""
  # Switch the plug off this long after it is turned on (None = never).
  auto_off_after_s: float | None = None
  # Which bulb backs the plug (see build_controller). With `address` this is
  # the plug's binding to a physical device: a reload that changes it gets a
  # new controller, anything else is applied to the running one.
  driver: str = "wiz"
  mode: str = "ok"

  @property
  def binding(self) -> tuple[str, str, str]:
    return (self.address, self.driver, self.mode)


class PlugController:
  """Send-and-verify controller for a single WiZ plug.

  The bulb factory is injected so production talks to the device and tests use a
  fake. `set_state(on)` is the only mutating entry point; it returns the
  verified boolean state on success and raises PlugError on failure.
  """

  def __init__(self, cfg: PlugConfig, bulb: Bulb) -> None:
    self._cfg = cfg
    self._bulb = bulb

  @property
  def name(self) -> str:
    return self._cfg.name

  @property
  def label(self) -> str:
    return self._cfg.label or self._cfg.name

  @property
  def auto_off_after_s(self) -> float | None:
    return self._cfg.auto_off_after_s

  @property
  def binding(self) -> tuple[str, str, str]:
    return self._cfg.binding

  def reconfigure(self, cfg: PlugConfig) -> None:
    """Apply a reloaded config (SIGHUP, §2.13): label, auto-off and retry
    policy. The binding (address, driver, mode) must be unchanged: the bulb
    keeps talking to the same device, so a new binding needs a new controller
    (ControlPlane.apply_config builds one)."""
    if cfg.binding != self._cfg.binding:
      raise ValueError(f"plug {cfg.name!r}: binding changed, build a new controller")
    self._cfg = cfg

  async def _apply(self, on: bool) -> None:
    if on:
      await self._bulb.turn_on()
    else:
      await self._bulb.turn_off()

  async def set_state_async(self, on: bool) -> bool:
    """Issue + verify the state change. Returns the verified state or raises.

    The command is re-issued on each attempt (not just re-read): a lost UDP
    command needs another send, not just another read.
    """
    intent = on
    observed: bool | None = None
    last_detail = ""
    attempts = max(1, self._cfg.retries)
    for attempt in range(1, attempts + 1):
      try:
        await self._apply(on)
        observed = await self._bulb.is_on()
      except Exception as e:  # noqa: BLE001 — network errors, timeouts, protocol errors
        observed = None
        last_detail = f"{type(e).__name__}: {e}"
        log.warning(
          '{"event":"plug_attempt","plug":"%s","intent":%s,"attempt":%d,'
          '"observed":null,"outcome":"error","detail":"%s"}',
          self._cfg.name,
          str(intent).lower(),
          attempt,
          last_detail,
        )
      else:
        ok = observed == intent
        log.info(
          '{"event":"plug_attempt","plug":"%s","intent":%s,"attempt":%d,'
          '"observed":%s,"outcome":"%s"}',
          self._cfg.name,
          str(intent).lower(),
          attempt,
          str(observed).lower(),
          "ok" if ok else "mismatch",
        )
        if ok:
          return observed
        last_detail = (
          f"plug reported {'on' if observed else 'off'} after issuing {'on' if on else 'off'}"
        )
      if attempt < attempts:
        await asyncio.sleep(self._cfg.retry_delay_s)
    raise PlugError(self._cfg.name, intent, observed, last_detail or "verify failed")

  async def read_state_async(self) -> bool:
    """Read the current verified state without issuing a command (refresh)."""
    return await self._bulb.is_on()

  def set_state(self, on: bool) -> bool:
    """Sync wrapper for the FastAPI handlers (drives the async work to done)."""
    return asyncio.run(self.set_state_async(on))

  def read_state(self) -> bool:
    return asyncio.run(self.read_state_async())


# --- native WiZ UDP bulb ------------------------------------------------------

# WiZ devices listen for JSON-RPC-style requests on this UDP port and reply to
# the sender's address/port.
WIZ_PORT = 38899


class WizProtocolError(RuntimeError):
  """The device answered, but with an error or a reply we can't interpret."""


async def wiz_request(
  address: str,
  method: str,
  params: dict | None = None,
  *,
  port: int = WIZ_PORT,
  timeout_s: float = 0.5,
  sends: int = 3,
) -> dict:
  """Send one WiZ request over UDP and return the reply's `result` object.

  The wire format is a single JSON datagram each way:
    -> {"method": "getPilot", "params": {}}
    <- {"method": "getPilot", "env": "pro", "result": {"state": true, ...}}
  An error reply carries `error` ({"code", "message"}) instead of `result`.

  UDP is lossy, so the datagram is re-sent up to `sends` times, waiting
  `timeout_s` for a reply after each. Every request we issue is idempotent
  (setPilot to an absolute state, getPilot), so a duplicate is harmless.
  Raises TimeoutError when nothing answers, WizProtocolError on an error or
  malformed reply, OSError on a network error (e.g. ICMP unreachable).
  """
  loop = asyncio.get_running_loop()
  payload = json.dumps({"method": method, "params": params or {}}).encode()
  reply: asyncio.Future[dict] = loop.create_future()

  class _Protocol(asyncio.DatagramProtocol):
    def datagram_received(self, data: bytes, addr: tuple) -> None:
      if reply.done():
        return
      try:
        msg = json.loads(data)
      except ValueError:
        return  # not a WiZ reply; keep waiting
      # Match on method so a late reply to some other request can't be
      # mistaken for ours.
      if isinstance(msg, dict) and msg.get("method") == method:
        reply.set_result(msg)

    def error_received(self, exc: Exception) -> None:
      if not reply.done():
        reply.set_exception(exc)

  # A fresh connected socket per request: the remote_addr filter drops
  # datagrams from other hosts, and no stale reply from an earlier request
  # (or an earlier event loop — the sync wrappers use asyncio.run) can leak in.
  transport, _ = await loop.create_datagram_endpoint(_Protocol, remote_addr=(address, port))
  try:
    for _ in range(max(1, sends)):
      transport.sendto(payload)
      try:
        msg = await asyncio.wait_for(asyncio.shield(reply), timeout_s)
        break
      except TimeoutError:
        continue
    else:
      raise TimeoutError(f"no reply from {address}:{port} to {method} after {sends} sends")
  finally:
    transport.close()
    if not reply.done():
      reply.cancel()

  if "error" in msg:
    raise WizProtocolError(f"{method} error from {address}: {msg['error']}")
  result = msg.get("result")
  if not isinstance(result, dict):
    raise WizProtocolError(f"{method} reply from {address} has no result object")
  return result


class WizBulb:
  """A real WiZ device, spoken to directly over UDP (no third-party library:
  the three requests we need are one JSON datagram each way)."""

  def __init__(
    self, address: str, *, port: int = WIZ_PORT, timeout_s: float = 0.5, sends: int = 3
  ) -> None:
    self._address = address
    self._kw = {"port": port, "timeout_s": timeout_s, "sends": sends}

  async def _set(self, on: bool) -> None:
    result = await wiz_request(self._address, "setPilot", {"state": on}, **self._kw)
    if result.get("success") is False:
      raise WizProtocolError(f"setPilot state={on} rejected by {self._address}")

  async def turn_on(self) -> None:
    await self._set(True)

  async def turn_off(self) -> None:
    await self._set(False)

  async def is_on(self) -> bool:
    # getPilot is a fresh read from the device every call (nothing cached).
    result = await wiz_request(self._address, "getPilot", **self._kw)
    state = result.get("state")
    if not isinstance(state, bool):
      raise WizProtocolError(f"getPilot reply from {self._address} has no boolean state")
    return state


# --- in-memory fake bulb (integration test only) -----------------------------


class FakeBulb:
  """In-memory bulb for the in-cluster integration harness — NOT for production.

  It exists so the per-PR test can exercise the full send-and-verify loop, the
  cached-state update, the retained MQTT publish, and the /state reporting
  without a real WiZ plug or any UDP. Only the UDP exchange
  (WizBulb) is bypassed.

  `mode` is the load-bearing knob:
    - "ok"   : commands take effect (the happy path).
    - "drop" : every turn_* command is silently ignored, exactly like a lost
               UDP packet — so send-and-verify can never confirm the change and
               must surface a PlugError -> 503. This is how the harness proves
               the safety property deterministically (a dedicated always-drop
               plug), with no runtime back channel and no race.
  """

  def __init__(self, *, initial_on: bool = True, mode: str = "ok") -> None:
    self._on = initial_on
    self._mode = mode

  async def turn_on(self) -> None:
    if self._mode != "drop":
      self._on = True

  async def turn_off(self) -> None:
    if self._mode != "drop":
      self._on = False

  async def is_on(self) -> bool:
    return self._on


def build_controller(
  cfg: PlugConfig, *, driver: str = "wiz", mode: str = "ok"
) -> PlugController:
  """Factory for a PlugController.

  `driver` selects the backing bulb:
    - "wiz" (default, production): a real WizBulb dialing cfg.address over
      UDP. Any value other than "fake" selects it, so configs still saying
      the old "pywizlight" keep working.
    - "fake" (integration test only): an in-memory FakeBulb; `mode` ("ok" |
      "drop") sets whether it honours or silently drops commands.

  The production path is unchanged — `fake` is opt-in via config and never
  reached unless a plug's `driver` (its `supervisor.control.plugs` entry)
  explicitly asks for it.
  """
  cfg = replace(cfg, driver=driver, mode=mode)
  if driver == "fake":
    return PlugController(cfg, FakeBulb(mode=mode))
  return PlugController(cfg, WizBulb(cfg.address))
