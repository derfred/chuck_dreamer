"""WizBulb over real UDP sockets, against a fake WiZ device on localhost.

Covers the wire format (setPilot / getPilot JSON datagrams), re-sending a
lost datagram, ignoring stray datagrams, and surfacing timeouts and error
replies — then the full send-and-verify loop through PlugController.
"""

import asyncio
import json

import pytest

from supervisor.wiz import PlugConfig, PlugController, PlugError, WizBulb, WizProtocolError


class FakeWizDevice(asyncio.DatagramProtocol):
  """Answers like a WiZ plug. `drop_first` ignores that many datagrams (lost
  on the wire); `error` answers every request with an error object;
  `silent` never answers; `noise_first` sends a garbage datagram and a reply
  to an unrelated method before the real reply."""

  def __init__(
    self,
    *,
    on: bool = False,
    drop_first: int = 0,
    error: bool = False,
    silent: bool = False,
    noise_first: bool = False,
  ) -> None:
    self.on = on
    self.drop_first = drop_first
    self.error = error
    self.silent = silent
    self.noise_first = noise_first
    self.received: list[dict] = []

  def connection_made(self, transport) -> None:
    self.transport = transport

  def datagram_received(self, data: bytes, addr) -> None:
    msg = json.loads(data)
    self.received.append(msg)
    if self.silent:
      return
    if self.drop_first > 0:
      self.drop_first -= 1
      return
    method = msg["method"]
    if self.noise_first:
      self.noise_first = False
      self.transport.sendto(b"not json", addr)
      self.transport.sendto(b'{"method":"other","result":{"state":true}}', addr)
    if self.error:
      reply = {"method": method, "env": "pro", "error": {"code": -32601, "message": "nope"}}
    elif method == "setPilot":
      self.on = msg["params"]["state"]
      reply = {"method": method, "env": "pro", "result": {"success": True}}
    elif method == "getPilot":
      reply = {"method": method, "env": "pro", "result": {"mac": "a8bb50000000", "state": self.on}}
    else:
      reply = {"method": method, "env": "pro", "error": {"code": -32601, "message": "Method not found"}}
    self.transport.sendto(json.dumps(reply).encode(), addr)


async def _with_device(device: FakeWizDevice, fn):
  loop = asyncio.get_running_loop()
  transport, _ = await loop.create_datagram_endpoint(lambda: device, local_addr=("127.0.0.1", 0))
  port = transport.get_extra_info("sockname")[1]
  try:
    return await fn(WizBulb("127.0.0.1", port=port, timeout_s=0.1, sends=3))
  finally:
    transport.close()


def run(device: FakeWizDevice, fn):
  return asyncio.run(_with_device(device, fn))


def test_switch_and_read_back():
  device = FakeWizDevice(on=False)

  async def go(bulb: WizBulb):
    await bulb.turn_on()
    first = await bulb.is_on()
    await bulb.turn_off()
    return first, await bulb.is_on()

  assert run(device, go) == (True, False)
  assert device.received == [
    {"method": "setPilot", "params": {"state": True}},
    {"method": "getPilot", "params": {}},
    {"method": "setPilot", "params": {"state": False}},
    {"method": "getPilot", "params": {}},
  ]


def test_lost_datagram_is_resent():
  device = FakeWizDevice(on=False, drop_first=2)

  async def go(bulb: WizBulb):
    await bulb.turn_on()
    return await bulb.is_on()

  assert run(device, go) is True
  assert [m["method"] for m in device.received] == ["setPilot"] * 3 + ["getPilot"]


def test_stray_datagrams_are_ignored():
  device = FakeWizDevice(on=True, noise_first=True)
  assert run(device, lambda bulb: bulb.is_on()) is True


def test_no_reply_times_out():
  device = FakeWizDevice(silent=True)
  with pytest.raises(TimeoutError):
    run(device, lambda bulb: bulb.is_on())
  assert len(device.received) == 3  # every send was attempted


def test_error_reply_raises():
  with pytest.raises(WizProtocolError, match="nope"):
    run(FakeWizDevice(error=True), lambda bulb: bulb.turn_on())


def test_controller_verifies_over_udp():
  device = FakeWizDevice(on=True, drop_first=1)

  async def go(bulb: WizBulb):
    ctl = PlugController(PlugConfig(name="light", address="127.0.0.1", retry_delay_s=0.0), bulb)
    return await ctl.set_state_async(False)

  assert run(device, go) is False
  assert device.on is False


def test_controller_raises_when_device_silent():
  async def go(bulb: WizBulb):
    cfg = PlugConfig(name="light", address="127.0.0.1", retries=2, retry_delay_s=0.0)
    return await PlugController(cfg, bulb).set_state_async(False)

  with pytest.raises(PlugError) as ei:
    run(FakeWizDevice(silent=True), go)
  assert ei.value.observed is None
