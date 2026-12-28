"""supervisor control-plane tests with a fake MQTT relay."""

from fastapi.testclient import TestClient

from supervisor.control import ControlPlane
from supervisor.jetson import JetsonError
from supervisor.wiz import PlugConfig, PlugController


def make_client(monkeypatch, control=None):
  # Avoid touching a real broker but keep the REAL subscribe/subscribe_model
  # logic (so the validating-dispatch path is exercised, not re-stubbed): a
  # FakeMqtt subclasses MqttClient, skips paho, and routes deliver() through
  # the registered handlers exactly as the real on_message would.
  from fessel_shared import MqttClient

  import supervisor.app as appmod

  published: list = []

  class FakeMqtt(MqttClient):
    def __init__(self, *a, **k):
      self._handlers = {}
      self._client = None  # no paho client; subscribe() doesn't need a live one

    def connect(self):
      pass

    def subscribe(self, topic, handler, qos=0):
      # Real subscribe touches self._client.subscribe; here we only record the
      # handler so deliver()/subscribe_model behave like the real dispatch.
      self._handlers[topic] = (handler, qos)

    def loop_start(self):
      pass

    def loop_stop(self):
      pass

    def disconnect(self):
      pass

    def publish(self, topic, payload, qos=0, retain=False):
      published.append((topic, payload, qos, retain))

    def deliver(self, topic, payload):
      """Simulate a broker message: dispatch to the registered handler (which,
      for subscribe_model topics, is the validating wrapper)."""
      handler, _ = self._handlers[topic]
      handler(topic, payload)

  monkeypatch.setattr(appmod, "MqttClient", FakeMqtt)
  app = appmod.create_app({"mqtt": {"host": "127.0.0.1"}}, control=control)
  return TestClient(app), published


# --- Slice 3 fakes -----------------------------------------------------------


class FakeBulb:
  """In-memory bulb (mirrors test_wiz). `fail` drops every command so verify
  never succeeds — the actuator-failure path."""

  def __init__(self, on=True, fail=False):
    self._on = on
    self._fail = fail
    self.commands = []

  async def turn_on(self):
    self.commands.append(True)
    if not self._fail:
      self._on = True

  async def turn_off(self):
    self.commands.append(False)
    if not self._fail:
      self._on = False

  async def is_on(self):
    return self._on


class FakeJetson:
  """Records relayed actions; `state()` returns a placeholder Jetson view."""

  def __init__(self, fail=False):
    self.fail = fail
    self.calls = []
    self._state = {"state": "active"}

  def _act(self, action, new_state):
    self.calls.append(action)
    if self.fail:
      raise JetsonError(action, "jetson unreachable")
    self._state = {"state": new_state}
    return self._state

  def pause(self):
    return self._act("pause", "paused")

  def stop(self):
    return self._act("stop", "stopped")

  def resume(self):
    return self._act("resume", "active")

  def state(self):
    if self.fail:
      raise JetsonError("state", "jetson unreachable")
    return self._state

  def close(self):
    pass


AUTO_OFF_S = 3600.0


def make_control(*, light_fail=False, jetson_fail=False, published=None, now=None):
  """Build a ControlPlane wired to fake actuators. The publish callback
  records (topic, payload, qos, retain) into `published` if provided. `now`
  overrides the clock used for heartbeat-freshness checks and auto-off
  deadlines (defaults to the real time.monotonic).

  Two plugs: `room-light` (auto-off after AUTO_OFF_S; `light_fail` makes its
  bulb drop every command) and `desk-lamp` (no auto-off)."""
  pub_sink = published if published is not None else []

  def publish(topic, payload, qos, retain):
    pub_sink.append((topic, payload, qos, retain))

  plugs = {
    "room-light": PlugController(
      PlugConfig(
        name="room-light",
        address="x",
        retries=2,
        retry_delay_s=0.0,
        label="Room light",
        auto_off_after_s=AUTO_OFF_S,
      ),
      FakeBulb(on=True, fail=light_fail),
    ),
    "desk-lamp": PlugController(
      PlugConfig(name="desk-lamp", address="y", retries=2, retry_delay_s=0.0, label="Desk lamp"),
      FakeBulb(on=False),
    ),
  }
  jetson = FakeJetson(fail=jetson_fail)
  # Long refresh intervals so the background thread does not race the test.
  kwargs = {}
  if now is not None:
    kwargs["now"] = now
  ctl = ControlPlane(
    plugs=plugs,
    jetson=jetson,
    publish=publish,
    jetson_refresh_s=3600,
    plug_refresh_s=3600,
    **kwargs,
  )
  return ctl, jetson, pub_sink


def test_healthz(monkeypatch):
  client, _ = make_client(monkeypatch)
  with client:
    body = client.get("/healthz").json()
    assert body["status"] == "ok"
    # Release-version stamp (env/file or "unknown" in a source checkout).
    assert "version" in body


def test_diag_payload_returns_requested_size(monkeypatch):
  client, _ = make_client(monkeypatch)
  with client:
    r = client.get("/diag/payload", params={"size": 1000})
    assert r.status_code == 200
    assert len(r.content) == 1000


def test_diag_payload_clamps_oversized_request(monkeypatch):
  client, _ = make_client(monkeypatch)
  with client:
    r = client.get("/diag/payload", params={"size": 999_000_000})
    assert r.status_code == 200
    assert len(r.content) == 8 * 1024 * 1024


def test_diag_payload_default_size(monkeypatch):
  client, _ = make_client(monkeypatch)
  with client:
    r = client.get("/diag/payload")
    assert r.status_code == 200
    assert len(r.content) == 1_000_000


def test_activate_relays_to_mqtt_parameterless(monkeypatch):
  # Parameterless activation (§2.2/§2.9): no body needed, no mode anywhere.
  client, published = make_client(monkeypatch)
  with client:
    r = client.post("/control/live/activate")
    assert r.status_code == 200
    assert r.json()["relayed"] == "activate"
  topics = [p[0] for p in published]
  assert "arm/video/cmd/live/activate" in topics
  activate = next(p for p in published if p[0] == "arm/video/cmd/live/activate")
  # The slimmed LiveActivate carries no mode.
  assert "mode" not in activate[1]
  assert activate[3] is False  # commands not retained


def test_activate_ignores_legacy_bodies(monkeypatch):
  # Legacy callers must still get a 200 — the JSON body is accepted and
  # IGNORED (the Go relay currently sends {"path": "pi"}; older callers sent
  # mode / raw-query forms, including garbage).
  client, published = make_client(monkeypatch)
  with client:
    for body in (
      {"path": "pi"},
      {"path": "pi", "mode": "1280x720@30@2500000"},
      {"path": "pi", "query": "mode=640x480%4030%401000000&jwt=abc"},
      {"path": "pi", "mode": "garbage"},
    ):
      r = client.post("/control/live/activate", json=body)
      assert r.status_code == 200, (body, r.json())
  activates = [p for p in published if p[0] == "arm/video/cmd/live/activate"]
  assert len(activates) == 4
  for a in activates:
    assert "mode" not in a[1]


def test_deactivate_relays(monkeypatch):
  client, published = make_client(monkeypatch)
  with client:
    # Parameterless; a legacy {"path": ...} body is tolerated too.
    r = client.post("/control/live/deactivate")
    assert r.status_code == 200
    r = client.post("/control/live/deactivate", json={"path": "pi"})
    assert r.status_code == 200
  assert sum(p[0] == "arm/video/cmd/live/deactivate" for p in published) == 2


def test_state_live_tracks_history(monkeypatch):
  from fessel_schemas import LiveState

  client, _ = make_client(monkeypatch)
  with client:
    relay = client.app.state.relay
    # Simulate retained live-state messages arriving from video. The handler
    # now receives a validated LiveState (subscribe_model), so feed it one.
    for st in ["off", "starting", "running", "starting", "off"]:
      relay._on_live_state("arm/video/state/live", LiveState(state=st, path="pi"))
    r = client.get("/state/live")
    assert r.status_code == 200
    body = r.json()
    assert body["current"]["state"] == "off"
    # Consecutive duplicates collapse; transitions preserved in order.
    assert body["history"] == ["off", "starting", "running", "starting", "off"]


def test_state_live_drops_invalid_payload(monkeypatch):
  # A malformed STATE_LIVE payload is validated-and-dropped at the transport
  # (subscribe_model) before it reaches the handler — so a bad message can't
  # poison the cached history. Deliver one through the real dispatch path.
  client, _ = make_client(monkeypatch)
  with client:
    relay = client.app.state.relay
    relay._mqtt.deliver("arm/video/state/live", {"state": "bogus-state"})
    assert relay.live_state()["history"] == []
    # A valid one still lands, proving the topic is wired (not just inert).
    relay._mqtt.deliver("arm/video/state/live", {"state": "running", "path": "pi"})
    assert relay.live_state()["history"] == ["running"]


# --- Slice 3: /state aggregation (S3.3) --------------------------------------


def test_state_default_placeholder(monkeypatch):
  ctl, _, _ = make_control()
  client, _ = make_client(monkeypatch, control=ctl)
  with client:
    body = client.get("/state").json()
  assert body["safety_state"] == "IDLE"  # placeholder default
  assert body["jetson"] is None  # not reached yet
  assert body["camera"]["up"] is None
  # Plugs exist but are unverified until an action or refresh confirms them.
  # /state is how the dashboard discovers them: config order + label.
  assert list(body["plugs"]) == ["room-light", "desk-lamp"]
  light = body["plugs"]["room-light"]
  assert light["verified"] is False
  assert light["label"] == "Room light"
  assert light["auto_off_at"] is None


def test_state_reflects_camera_from_mqtt(monkeypatch):
  ctl, _, _ = make_control()
  client, _ = make_client(monkeypatch, control=ctl)
  with client:
    relay = client.app.state.relay
    # video publishes retained arm/video/state/camera = {"up": false}.
    relay._on_camera_state("arm/video/state/camera", {"up": False})
    body = client.get("/state").json()
  assert body["camera"]["up"] is False


# --- Slice 5.5: uploader liveness heartbeat ----------------------------------
# healthy is None (never reported) until the first heartbeat arrives, then
# tracks freshness live at read time — the same pattern as vision/audio
# heartbeats in AnomalyTracker (see test_anomalies.py).


class _Clock:
  def __init__(self):
    self.t = 100.0

  def __call__(self):
    return self.t


def test_uploader_healthy_none_before_first_heartbeat():
  ctl, _, _ = make_control()
  assert ctl.state().upload_backlog.healthy is None


def test_uploader_healthy_true_then_stale_after_timeout():
  clock = _Clock()
  ctl, _, _ = make_control(now=clock)
  ctl.note_uploader_heartbeat()
  assert ctl.state().upload_backlog.healthy is True
  clock.t += 200.0  # past UPLOADER_HEARTBEAT_STALENESS_S (90s)
  assert ctl.state().upload_backlog.healthy is False


def test_uploader_healthy_reflected_via_mqtt_relay(monkeypatch):
  ctl, _, _ = make_control()
  client, _ = make_client(monkeypatch, control=ctl)
  with client:
    relay = client.app.state.relay
    body = client.get("/state").json()
    assert body["upload_backlog"]["healthy"] is None
    relay._on_uploader_heartbeat("arm/video/upload/heartbeat", {})
    body = client.get("/state").json()
    assert body["upload_backlog"]["healthy"] is True


# --- Slice 3: Jetson control relay (S3.2/S3.4) -------------------------------


def test_pause_relays_to_jetson_and_updates_state(monkeypatch):
  ctl, jetson, _ = make_control()
  client, _ = make_client(monkeypatch, control=ctl)
  with client:
    r = client.post("/control/pause")
    assert r.status_code == 200
    assert jetson.calls == ["pause"]
    assert client.get("/state").json()["safety_state"] == "PAUSED"


def test_resume_sets_running(monkeypatch):
  ctl, _jetson, _ = make_control()
  client, _ = make_client(monkeypatch, control=ctl)
  with client:
    client.post("/control/pause")
    r = client.post("/control/resume")
    assert r.status_code == 200
    assert client.get("/state").json()["safety_state"] == "RUNNING"


def test_jetson_failure_is_5xx_not_swallowed(monkeypatch):
  ctl, _, _ = make_control(jetson_fail=True)
  client, _ = make_client(monkeypatch, control=ctl)
  with client:
    r = client.post("/control/stop")
    assert r.status_code == 503
    detail = r.json()["detail"]
    assert detail["error"] == "jetson_call_failed"
    # Safety state must NOT advance on a failed relay.
    assert client.get("/state").json()["safety_state"] == "IDLE"


# --- Slice 3: WiZ plug control, send-and-verify (S3.1/S3.4) ------------------


def test_plug_on_verifies_publishes_and_starts_auto_off(monkeypatch):
  published = []
  ctl, _, pub = make_control(published=published)
  client, _ = make_client(monkeypatch, control=ctl)
  with client:
    r = client.post("/control/plugs/room-light/on")
    assert r.status_code == 200
    body = r.json()
    assert body["plug"] == "room-light"
    assert body["state"]["on"] is True
    assert body["state"]["verified"] is True
    assert body["state"]["verified_at"]
    assert body["state"]["label"] == "Room light"
    assert body["state"]["auto_off_at"]  # timer running
    st = client.get("/state").json()
    assert st["plugs"]["room-light"]["on"] is True
    assert st["plugs"]["room-light"]["auto_off_at"] == body["state"]["auto_off_at"]
    # Plugs are utility switches: the safety state is untouched.
    assert st["safety_state"] == "IDLE"
  # Verified plug state was published retained on the plug topic.
  plug_pub = [p for p in pub if p[0] == "arm/supervisor/plug/room-light"]
  assert plug_pub, "expected a retained plug-state publish"
  _topic, payload, qos, retain = plug_pub[-1]
  assert payload["on"] is True and payload["verified"] is True
  assert retain is True and qos == 1


def test_plug_off_clears_auto_off(monkeypatch):
  ctl, _, _ = make_control()
  client, _ = make_client(monkeypatch, control=ctl)
  with client:
    client.post("/control/plugs/room-light/on")
    r = client.post("/control/plugs/room-light/off")
    assert r.status_code == 200
    assert r.json()["state"]["on"] is False
    assert r.json()["state"]["auto_off_at"] is None
    st = client.get("/state").json()
    assert st["plugs"]["room-light"]["auto_off_at"] is None
    assert st["safety_state"] == "IDLE"


def test_plug_without_auto_off_has_no_timer(monkeypatch):
  ctl, _, _ = make_control()
  client, _ = make_client(monkeypatch, control=ctl)
  with client:
    r = client.post("/control/plugs/desk-lamp/on")
    assert r.status_code == 200
    assert r.json()["state"]["on"] is True
    assert r.json()["state"]["auto_off_at"] is None


def test_plug_verify_failure_is_5xx_and_visible_in_state(monkeypatch):
  # The light's bulb drops every command: send-and-verify never confirms off.
  ctl, _, _ = make_control(light_fail=True)
  client, _ = make_client(monkeypatch, control=ctl)
  with client:
    r = client.post("/control/plugs/room-light/off")
    assert r.status_code == 503
    detail = r.json()["detail"]
    assert detail["error"] == "plug_verify_failed"
    assert detail["plug"] == "room-light"
    assert detail["intended_on"] is False
    assert detail["observed_on"] is True  # never went off
    # The failed verify is visible in /state (verified=False), not hidden.
    light = client.get("/state").json()["plugs"]["room-light"]
    assert light["verified"] is False


def test_unknown_plug_is_404(monkeypatch):
  ctl, _, _ = make_control()
  client, _ = make_client(monkeypatch, control=ctl)
  with client:
    assert client.post("/control/plugs/toaster/on").status_code == 404
    assert client.post("/control/plugs/toaster/off").status_code == 404


# --- auto-off ----------------------------------------------------------------


def test_auto_off_switches_plug_off_after_duration():
  clock = _Clock()
  ctl, _, _ = make_control(now=clock)
  ctl.plug_on("room-light")
  clock.t += AUTO_OFF_S - 1
  ctl.check_auto_off()
  assert ctl.state().plugs["room-light"].on is True  # not yet due
  clock.t += 1
  ctl.check_auto_off()
  light = ctl.state().plugs["room-light"]
  assert light.on is False and light.verified is True
  assert light.auto_off_at is None


def test_turning_on_again_restarts_the_countdown():
  clock = _Clock()
  ctl, _, _ = make_control(now=clock)
  ctl.plug_on("room-light")
  clock.t += AUTO_OFF_S - 10
  ctl.plug_on("room-light")
  clock.t += 20  # past the first deadline, well before the second
  ctl.check_auto_off()
  assert ctl.state().plugs["room-light"].on is True


def test_failed_auto_off_keeps_timer_and_retries():
  clock = _Clock()
  ctl, _, _ = make_control(now=clock, light_fail=True)
  # The bulb starts on and drops commands, so "on" still verifies.
  ctl.plug_on("room-light")
  clock.t += AUTO_OFF_S
  ctl.check_auto_off()
  light = ctl.state().plugs["room-light"]
  assert light.on is True and light.verified is False
  assert light.auto_off_at is not None  # timer kept for a retry
  ctl._plugs["room-light"]._bulb._fail = False  # the plug recovers
  ctl.check_auto_off()
  light = ctl.state().plugs["room-light"]
  assert light.on is False and light.verified is True
  assert light.auto_off_at is None


def test_refresh_starts_timer_for_plug_found_on_without_one():
  # Supervisor restarted while the light was on: the in-memory timer is gone.
  # The first refresh that sees it on starts a fresh countdown.
  clock = _Clock()
  ctl, _, _ = make_control(now=clock)
  assert ctl.state().plugs["room-light"].auto_off_at is None
  ctl._refresh_plugs()
  assert ctl.state().plugs["room-light"].auto_off_at is not None
  # desk-lamp has no auto-off configured (and is off): no timer.
  assert ctl.state().plugs["desk-lamp"].auto_off_at is None
  clock.t += AUTO_OFF_S
  ctl.check_auto_off()
  assert ctl.state().plugs["room-light"].on is False


def test_refresh_does_not_restart_a_running_timer():
  clock = _Clock()
  ctl, _, _ = make_control(now=clock)
  ctl.plug_on("room-light")
  at = ctl.state().plugs["room-light"].auto_off_at
  clock.t += 100
  ctl._refresh_plugs()
  assert ctl.state().plugs["room-light"].auto_off_at == at


# --- plug config parsing -------------------------------------------------------


def _build(plugs, driver="fake"):
  from supervisor.control import build_control_plane

  if isinstance(plugs, list):
    plugs = [{"driver": driver, **p} for p in plugs]
  return build_control_plane({"control": {"plugs": plugs}}, lambda *a: None)


def test_build_control_plane_reads_plug_list_in_order():
  ctl = _build(
    [
      {"name": "room-light", "label": "Room light", "auto_off_after_s": 7200},
      {"name": "desk-lamp"},
    ]
  )
  assert list(ctl._plugs) == ["room-light", "desk-lamp"]
  assert ctl._plugs["room-light"].label == "Room light"
  assert ctl._plugs["room-light"].auto_off_after_s == 7200
  # label defaults to the name; auto-off is optional.
  assert ctl._plugs["desk-lamp"].label == "desk-lamp"
  assert ctl._plugs["desk-lamp"].auto_off_after_s is None


def test_build_control_plane_without_plugs():
  assert _build(None)._plugs == {}


def test_build_control_plane_rejects_bad_plug_config():
  import pytest

  # The old name->settings mapping fails loud rather than being misread.
  with pytest.raises(ValueError, match="must be a list"):
    _build({"arm": {"address": "192.168.1.50"}})
  with pytest.raises(ValueError, match="name"):
    _build([{"name": "Room Light"}])
  with pytest.raises(ValueError, match="name"):
    _build([{"address": "x"}])
  with pytest.raises(ValueError, match="duplicate"):
    _build([{"name": "a"}, {"name": "a"}])
  with pytest.raises(ValueError, match="auto_off_after_s"):
    _build([{"name": "a", "auto_off_after_s": 0}])
  with pytest.raises(ValueError, match="auto_off_after_s"):
    _build([{"name": "a", "auto_off_after_s": "2h"}])
  # The real driver needs an address.
  with pytest.raises(ValueError, match="address"):
    _build([{"name": "a"}], driver="wiz")
  with pytest.raises(ValueError, match="retries"):
    _build([{"name": "a", "retries": 0}])
  with pytest.raises(ValueError, match="retry_delay_s"):
    _build([{"name": "a", "retry_delay_s": -1}])


def test_build_control_plane_reads_per_plug_driver_and_retry_policy():
  from supervisor.wiz import FakeBulb, WizBulb

  ctl = _build(
    [
      {"name": "a", "retries": 5, "retry_delay_s": 0.5},
      {"name": "b", "driver": "wiz", "address": "192.168.1.61"},
    ]
  )
  assert isinstance(ctl._plugs["a"]._bulb, FakeBulb)
  assert (ctl._plugs["a"]._cfg.retries, ctl._plugs["a"]._cfg.retry_delay_s) == (5, 0.5)
  assert isinstance(ctl._plugs["b"]._bulb, WizBulb)
  # Defaults when a plug sets no retry policy.
  assert (ctl._plugs["b"]._cfg.retries, ctl._plugs["b"]._cfg.retry_delay_s) == (3, 0.2)


def test_build_control_plane_rejects_legacy_wiz_block():
  import pytest
  from supervisor.control import build_control_plane

  with pytest.raises(ValueError, match="control.wiz"):
    build_control_plane(
      {"control": {"plugs": [{"name": "a", "driver": "fake"}], "wiz": {"retries": 3}}},
      lambda *a: None,
    )


# --- §2.13 SIGHUP reload: hot-reloadable control tunables --------------------


# The config make_control's plugs were built from: applying it unchanged must
# keep both controllers.
BASE_PLUGS = [
  {
    "name": "room-light",
    "address": "x",
    "label": "Room light",
    "auto_off_after_s": AUTO_OFF_S,
    "retries": 2,
    "retry_delay_s": 0.0,
  },
  {"name": "desk-lamp", "address": "y", "label": "Desk lamp", "retries": 2, "retry_delay_s": 0.0},
]


def _plugs(**changes):
  """BASE_PLUGS with per-plug overrides: _plugs(room_light={"label": "L"})."""
  return [{**p, **changes.get(p["name"].replace("-", "_"), {})} for p in BASE_PLUGS]


def test_apply_config_updates_refresh_and_plug_settings_in_place():
  ctl, _, _ = make_control()
  before = dict(ctl._plugs)
  ctl.apply_config(
    {
      "control": {
        "refresh": {"jetson_s": 11.0, "plug_s": 22.0},
        "plugs": _plugs(
          room_light={"retries": 5, "retry_delay_s": 0.5, "label": "Ceiling"},
          desk_lamp={"retries": None, "retry_delay_s": None},
        ),
      }
    }
  )
  assert ctl._jetson_refresh_s == 11.0
  assert ctl._plug_refresh_s == 22.0
  # Same binding: the running controllers are kept and reconfigured.
  assert ctl._plugs["room-light"] is before["room-light"]
  assert ctl._plugs["desk-lamp"] is before["desk-lamp"]
  room, desk = ctl._plugs["room-light"]._cfg, ctl._plugs["desk-lamp"]._cfg
  assert (room.retries, room.retry_delay_s) == (5, 0.5)
  # An entry without a retry policy falls back to the defaults.
  assert (desk.retries, desk.retry_delay_s) == (3, 0.2)
  assert ctl.state().plugs["room-light"].label == "Ceiling"


def test_reloaded_auto_off_counts_from_turn_on():
  clock = _Clock()
  ctl, _, _ = make_control(now=clock)
  ctl.plug_on("room-light")
  clock.t += 600
  # Shortened to 15 min: 5 min left, not a fresh 15.
  ctl.apply_config({"control": {"plugs": _plugs(room_light={"auto_off_after_s": 900})}})
  clock.t += 299
  ctl.check_auto_off()
  assert ctl.state().plugs["room-light"].on is True
  clock.t += 1
  ctl.check_auto_off()
  assert ctl.state().plugs["room-light"].on is False


def test_reload_adding_auto_off_to_a_plug_long_on_switches_it_off():
  clock = _Clock()
  ctl, _, _ = make_control(now=clock)
  ctl.plug_on("desk-lamp")  # no auto-off configured
  assert ctl.state().plugs["desk-lamp"].auto_off_at is None
  clock.t += 2 * 86400
  ctl.apply_config({"control": {"plugs": _plugs(desk_lamp={"auto_off_after_s": 3600})}})
  assert ctl.state().plugs["desk-lamp"].auto_off_at is not None
  ctl.check_auto_off()
  assert ctl.state().plugs["desk-lamp"].on is False


def test_reload_removing_auto_off_stops_the_timer():
  clock = _Clock()
  ctl, _, _ = make_control(now=clock)
  ctl.plug_on("room-light")
  ctl.apply_config({"control": {"plugs": _plugs(room_light={"auto_off_after_s": None})}})
  assert ctl.state().plugs["room-light"].auto_off_at is None
  clock.t += AUTO_OFF_S * 2
  ctl.check_auto_off()
  assert ctl.state().plugs["room-light"].on is True


def test_reload_adds_a_plug_and_reads_its_state(monkeypatch):
  published = []
  ctl, _, pub = make_control(published=published)
  ctl.apply_config(
    {
      "control": {
        "plugs": [*BASE_PLUGS, {"name": "fan", "driver": "fake", "auto_off_after_s": 60}],
      }
    }
  )
  assert list(ctl._plugs) == ["room-light", "desk-lamp", "fan"]
  fan = ctl.state().plugs["fan"]
  # The fake bulb starts on; read straight away, so the timer is running.
  assert fan.on is True and fan.verified is True and fan.auto_off_at is not None
  assert any(t == "arm/supervisor/plug/fan" for t, *_ in pub)
  client, _ = make_client(monkeypatch, control=ctl)
  with client:
    assert client.post("/control/plugs/fan/off").status_code == 200


def test_reload_removes_a_plug(monkeypatch):
  clock = _Clock()
  ctl, _, _ = make_control(now=clock)
  ctl.plug_on("room-light")
  ctl.apply_config({"control": {"plugs": BASE_PLUGS[1:]}})
  assert list(ctl.state().plugs) == ["desk-lamp"]
  clock.t += AUTO_OFF_S
  ctl.check_auto_off()  # its timer went with it: no KeyError
  client, _ = make_client(monkeypatch, control=ctl)
  with client:
    assert client.post("/control/plugs/room-light/on").status_code == 404


def test_reload_follows_config_order():
  ctl, _, _ = make_control()
  ctl.apply_config({"control": {"plugs": list(reversed(BASE_PLUGS))}})
  assert list(ctl.state().plugs) == ["desk-lamp", "room-light"]


def test_reload_rebinding_a_plug_builds_a_new_controller():
  from supervisor.wiz import WizBulb

  clock = _Clock()
  ctl, _, _ = make_control(now=clock)
  old = ctl._plugs["room-light"]
  ctl.plug_on("room-light")
  clock.t += 1000
  ctl.apply_config({"control": {"plugs": _plugs(room_light={"driver": "fake"})}})
  new = ctl._plugs["room-light"]
  assert new is not old and new.binding == ("x", "fake", "ok")
  # The state was re-read from the new device and its countdown starts now.
  light = ctl.state().plugs["room-light"]
  assert light.on is True and light.verified is True
  clock.t += AUTO_OFF_S - 1
  ctl.check_auto_off()
  assert ctl.state().plugs["room-light"].on is True
  # And a changed address with the real driver gets a real bulb for it.
  ctl.apply_config(
    {"control": {"plugs": _plugs(room_light={"driver": "wiz", "address": "192.0.2.1"})}}
  )
  assert isinstance(ctl._plugs["room-light"]._bulb, WizBulb)
  assert ctl._plugs["room-light"]._bulb is not new._bulb


def test_command_finishing_after_its_plug_was_removed_is_not_cached():
  ctl, _, pub = make_control()
  bulb = ctl._plugs["desk-lamp"]._bulb
  real_turn_on = bulb.turn_on

  async def turn_on_racing_a_reload():
    ctl.apply_config({"control": {"plugs": BASE_PLUGS[:1]}})
    await real_turn_on()

  bulb.turn_on = turn_on_racing_a_reload
  ps = ctl.plug_on("desk-lamp")
  assert ps.on is True  # the old device did switch
  assert "desk-lamp" not in ctl.state().plugs
  assert "desk-lamp" not in ctl._on_since
  assert not any(t == "arm/supervisor/plug/desk-lamp" for t, *_ in pub)


def test_refresh_result_for_a_replaced_plug_is_dropped():
  ctl, _, _ = make_control()
  old = ctl._plugs["room-light"]
  ctl.apply_config({"control": {"plugs": _plugs(room_light={"driver": "fake", "mode": "drop"})}})
  before = ctl.state().plugs["room-light"]
  old._bulb._on = False
  ctl._refresh_plug("room-light", old)  # a refresh that started before the swap
  assert ctl.state().plugs["room-light"] == before


def test_reload_rebuilds_jetson_client_only_when_its_config_changes():
  import supervisor.control as control_mod

  built = []

  class RecordingClient:
    def __init__(self, cfg):
      self.cfg = cfg
      self.closed = False
      built.append(self)

    def close(self):
      self.closed = True

  ctl, fake, _ = make_control()
  ctl._jetson_state = {"state": "active"}
  orig = control_mod.JetsonClient
  control_mod.JetsonClient = RecordingClient
  try:
    # No jetson block, as at startup in make_control: the client is untouched.
    ctl.apply_config({"control": {}})
    assert ctl._jetson is fake

    jetson = {"base_url": "http://192.0.2.40:8080", "timeout_s": 0.01}
    ctl.apply_config({"control": {"jetson": jetson}})
    first = ctl._jetson
    assert first is built[0] and first.cfg.base_url == "http://192.0.2.40:8080"
    assert ctl.state().jetson is None  # cached view of the old Jetson dropped

    ctl.apply_config({"control": {"jetson": dict(jetson)}})
    assert ctl._jetson is first and len(built) == 1

    ctl.apply_config({"control": {"jetson": {**jetson, "auth_token": "t"}}})
    assert ctl._jetson is built[1]
    ctl.apply_config({"control": {}})
    assert ctl._jetson is None
  finally:
    control_mod.JetsonClient = orig
  import pytest

  with pytest.raises(JetsonError):
    ctl.pause()
  # Old clients are closed after the grace period (timeout_s + 1s).
  import time

  time.sleep(1.2)
  assert first.closed and built[1].closed


def test_reload_applies_anomaly_limits():
  from fessel_schemas import AnomalyType

  ctl, _, _ = make_control()
  for i in range(5):
    ctl.anomalies.note_event(AnomalyType.safe_box_violation, {"ts": str(i)})
  ctl.apply_config({"anomalies": {"log_cap": 3, "recent_cap": 2, "heartbeat_staleness_s": 1.5}})
  # Newest first; shrinking keeps the newest.
  assert [e.ts for e in ctl.anomalies.recent()] == ["4", "3"]
  assert [e.ts for e in ctl.anomalies._log] == ["4", "3", "2"]
  assert ctl.anomalies._staleness_s == 1.5


def test_reload_logs_restart_only_changes(caplog):
  import logging

  from supervisor.app import _log_restart_only_changes

  running = {"mqtt": {"host": "a"}, "http": {"port": 8443}, "control": {}}
  with caplog.at_level(logging.WARNING, logger="supervisor.app"):
    _log_restart_only_changes(running, {**running, "control": {"refresh": {"plug_s": 1}}})
    assert not caplog.records
    _log_restart_only_changes(running, {**running, "http": {"port": 9000}, "storage": {}})
  (rec,) = caplog.records
  assert "restart_required" in rec.getMessage() and "http,storage" in rec.getMessage()


def test_validate_config_rejects_bad_tunables():
  import pytest

  with pytest.raises(ValueError):
    ControlPlane.validate_config({"control": {"refresh": {"jetson_s": 0}}})
  with pytest.raises(ValueError, match="retries"):
    ControlPlane.validate_config(
      {"control": {"plugs": [{"name": "a", "address": "x", "retries": 0}]}}
    )
  with pytest.raises(ValueError, match="retry_delay_s"):
    ControlPlane.validate_config(
      {"control": {"plugs": [{"name": "a", "address": "x", "retry_delay_s": -1}]}}
    )
  # A real plug without an address is refused on reload as at startup.
  with pytest.raises(ValueError, match="address"):
    ControlPlane.validate_config({"control": {"plugs": [{"name": "a"}]}})
  with pytest.raises(ValueError, match="jetson.timeout_s"):
    ControlPlane.validate_config({"control": {"jetson": {"base_url": "http://j", "timeout_s": 0}}})
  with pytest.raises(ValueError, match="jetson.base_url"):
    ControlPlane.validate_config({"control": {"jetson": {"base_url": 5}}})
  with pytest.raises(ValueError, match="jetson.base_url"):
    ControlPlane.validate_config({"control": {"jetson": {"base_url": "192.168.1.40:8080"}}})
  with pytest.raises(ValueError, match="log_cap"):
    ControlPlane.validate_config({"anomalies": {"log_cap": 0}})
  with pytest.raises(ValueError, match="heartbeat_staleness_s"):
    ControlPlane.validate_config({"anomalies": {"heartbeat_staleness_s": "6s"}})
  # The removed shared block is refused on reload too.
  with pytest.raises(ValueError, match="control.wiz"):
    ControlPlane.validate_config({"control": {"wiz": {"retries": 3}}})
  # A good config validates clean.
  ControlPlane.validate_config(
    {
      "control": {
        "refresh": {"jetson_s": 5, "plug_s": 10},
        "plugs": [{"name": "a", "address": "x", "retries": 3, "retry_delay_s": 0.2}],
        "jetson": {"base_url": "http://j", "timeout_s": 3.0},
      },
      "anomalies": {"log_cap": 50, "recent_cap": 5, "heartbeat_staleness_s": 6.0},
    }
  )


# --- several live streams: the Pi's camera and the arm's ----------------------

CAPS = {
  "recording_mode": {"resolution": "1280x720", "fps": 30, "bitrate_bps": 2_000_000},
  "max_lookback_seconds": 120,
  "live_streams": {"pi": {"label": "Pi camera"}, "arm-front": {"label": "Arm: front"}},
}


def test_a_stream_is_activated_once_video_has_announced_it(monkeypatch):
  client, published = make_client(monkeypatch)
  with client:
    relay = client.app.state.relay
    # Before video's capabilities, there is only the Pi's own camera.
    assert client.post("/control/live/activate?stream=arm-front").status_code == 404
    assert client.post("/control/live/activate").status_code == 200
    relay._mqtt.deliver("arm/video/capabilities", CAPS)
    r = client.post("/control/live/activate?stream=arm-front")
    assert r.status_code == 200 and r.json() == {"relayed": "activate", "stream": "arm-front"}
    assert client.post("/control/live/deactivate?stream=arm-front").status_code == 200
    assert client.post("/control/live/activate?stream=arm-back").status_code == 404
    assert client.post("/control/live/activate?stream=Arm%2Ffront").status_code == 400
  commands = [(p[0].rsplit("/", 1)[-1], p[1]) for p in published if "/cmd/live/" in p[0]]
  assert commands == [
    ("activate", {"stream": "pi"}),
    ("activate", {"stream": "arm-front"}),
    ("deactivate", {"stream": "arm-front"}),
  ]


def test_state_tells_the_streams_and_their_state(monkeypatch):
  from fessel_schemas import LiveState

  client, _ = make_client(monkeypatch)
  with client:
    relay = client.app.state.relay
    assert client.get("/state").json()["live_streams"] == {}
    relay._mqtt.deliver("arm/video/capabilities", CAPS)
    relay._on_live_state(
      "arm/video/state/live/arm-front", LiveState(state="running", stream="arm-front")
    )
    relay._on_live_state("arm/video/state/live", LiveState(state="off"))
    assert client.get("/state").json()["live_streams"] == {
      "pi": {"label": "Pi camera", "state": "off"},
      "arm-front": {"label": "Arm: front", "state": "running"},
    }
    live = client.get("/state/live").json()
    # The Pi's own at the top, as before; every stream below.
    assert (live["current"]["state"], live["history"]) == ("off", ["off"])
    assert live["streams"]["arm-front"]["history"] == ["running"]
    assert live["streams"]["arm-front"]["current"]["stream"] == "arm-front"


def test_any_running_stream_is_a_live_viewer(monkeypatch):
  from fessel_schemas import LiveState

  client, _ = make_client(monkeypatch)
  with client:
    relay = client.app.state.relay
    seen: list[bool] = []
    relay.on_live_running = seen.append
    relay._on_live_state(
      "arm/video/state/live/arm-front", LiveState(state="running", stream="arm-front")
    )
    relay._on_live_state("arm/video/state/live", LiveState(state="running"))
    relay._on_live_state(
      "arm/video/state/live/arm-front", LiveState(state="off", stream="arm-front")
    )
    relay._on_live_state("arm/video/state/live", LiveState(state="off"))
  # Uploads may resume only once neither stream is watched.
  assert seen == [True, True, True, False]
