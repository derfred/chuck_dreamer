"""supervisor control plane: cached state + actuator dispatch (S3.3, S3.4).

This is the *action surface* of the interventions the architecture assigns to
supervisor (§2.4) — pause/stop/resume the Jetson, switch the WiZ plugs on/off
— plus the read-only `/state` aggregation that drives the dashboard.

The full safety **state machine** (transitions, anomaly fusion, tier timers)
is Slice 6. Slice 3 ships a **placeholder** safety state that holds whatever
the operator's last Jetson command implies: pause -> PAUSED, stop -> STOPPED,
resume -> RUNNING. It is enough to drive the dashboard and explicitly not a
real safety machine.

The plugs are defined entirely in the Pi config (`control.plugs`, a list) and
are utility switches (room lighting), not safety actuators: switching one
never changes the safety state. A plug may carry `auto_off_after_s`: the
background loop switches it off that long after it was turned on (a forgotten
light after a session). The turn-on time lives in memory; a plug found on
with none recorded (e.g. after a supervisor restart) counts from then.

SIGHUP reload (§2.13) applies the whole control config except the MQTT,
HTTP and storage settings (see apply_config): the plug list, each plug's
settings, the Jetson client, the anomaly limits and the refresh intervals.

`/state` is read-only and idempotent: it returns supervisor's locally cached
view, NOT a fresh re-query of the Jetson and plugs on every call (that would
amplify load and add latency). The cache is updated on every action and on a
slow background refresh (Jetson /state, plug getPilot), both configurable.

Plug state in the cache is the last *verified* read from send-and-verify
(S3.1), not "the last command we issued". A failed verify is visible.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from fessel_schemas import (
  CameraState,
  PlugState,
  RecordingState,
  SafetyState,
  StateResponse,
  UploadBacklog,
  VersionState,
  fessel_version,
)
from fessel_shared import topics

from .anomalies import AnomalyTracker
from .jetson import CameraImage, JetsonClient, JetsonConfig, JetsonError
from .wiz import PlugConfig, PlugController, PlugError

log = logging.getLogger(__name__)

# Plug names are stable ids used in URLs (/control/plugs/<name>/on), the cache
# keys, and the MQTT plug-state topic — so they are restricted to a URL- and
# topic-safe slug. The webui backend enforces the same pattern.
PLUG_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")

UPLOADER_HEARTBEAT_STALENESS_S = 90.0

# A publish callback: (topic, payload-dict, qos, retain) -> None. The control
# plane uses it to publish verified plug state; injecting it keeps this module
# free of an MQTT-client dependency and trivially testable.
PublishFn = Callable[[str, dict, int, bool], None]


def _now_iso() -> str:
  return datetime.now(UTC).isoformat()


class ControlPlane:
  """Owns the actuator clients and the cached control-plane state.

  Thread-safe: actions and the background refresh both mutate the cache under
  a lock. Action methods raise (PlugError / JetsonError) on failure so the
  HTTP layer can map them to a 5xx; on success they update the placeholder
  safety state and the cached plug/Jetson view.
  """

  def __init__(
    self,
    *,
    plugs: dict[str, PlugController],
    jetson: JetsonClient | None,
    publish: PublishFn,
    jetson_refresh_s: float = 5.0,
    plug_refresh_s: float = 10.0,
    anomalies: AnomalyTracker | None = None,
    now: Callable[[], float] = time.monotonic,
    jetson_config: JetsonConfig | None = None,
  ) -> None:
    # Replaced (never mutated) on reload, under self._lock. Readers outside the
    # lock take one reference and re-check it before writing back to the cache.
    self._plugs = plugs
    self._jetson = jetson
    # The config `jetson` was built from; a reload rebuilds the client when the
    # config differs. None for an injected client (tests) or no Jetson.
    self._jetson_cfg = jetson_config
    self._publish = publish
    self._jetson_refresh_s = jetson_refresh_s
    self._plug_refresh_s = plug_refresh_s
    self._now = now
    # Slice 5: live vision/audio values + the in-memory anomaly log, fed from
    # the new MQTT topics via the relay (S5.1). Surfaced in /state + /anomalies.
    self._anomalies = anomalies if anomalies is not None else AnomalyTracker()
    # Uploader liveness (distinct from _upload_backlog): last heartbeat time,
    self._uploader_hb_at: float | None = None

    self._lock = threading.Lock()
    self._safety = SafetyState.IDLE
    self._plug_state: dict[str, PlugState] = {name: PlugState() for name in plugs}
    # When each plug that is on was turned on: name -> (self._now clock, wall
    # clock). The auto-off deadline is this plus the plug's current
    # auto_off_after_s, so a reloaded duration applies to a plug already on.
    # Absent = off (or not known to be on).
    self._on_since: dict[str, tuple[float, datetime]] = {}
    self._jetson_state: dict | None = None
    self._camera_up: bool | None = None
    # Slice 4: recording state + upload backlog, fed from the retained MQTT
    # topics via the relay (S4.2). Cached so /state does not re-query per call.
    self._recording = RecordingState()
    self._upload_backlog = UploadBacklog()

    self._stop = threading.Event()
    self._refresh_thread = threading.Thread(
      target=self._refresh_loop, name="control-refresh", daemon=True
    )

  # --- lifecycle -------------------------------------------------------------

  def start(self) -> None:
    # Publish the initial (IDLE) safety state retained so video's rest detection
    # (V5.4) has a value immediately. Done here, not in __init__, so it runs
    # after the relay has connected MQTT (create_app builds the control plane
    # before relay.start()).
    self._publish_safety_state(self._safety)
    self._refresh_thread.start()

  def close(self) -> None:
    # Lifecycle teardown — deliberately NOT named `stop` to avoid colliding
    # with the Jetson `stop` action method below.
    self._stop.set()
    if self._jetson is not None:
      self._jetson.close()

  # --- inputs from the MQTT relay -------------------------------------------

  def set_camera_up(self, up: bool | None) -> None:
    with self._lock:
      self._camera_up = up

  def set_recording(self, recording: RecordingState) -> None:
    with self._lock:
      self._recording = recording

  def set_upload_backlog(self, backlog: UploadBacklog) -> None:
    with self._lock:
      self._upload_backlog = backlog

  def note_uploader_heartbeat(self) -> None:
    with self._lock:
      self._uploader_hb_at = self._now()

  @property
  def anomalies(self) -> AnomalyTracker:
    """The Slice-5 sensing tracker; the relay feeds it from MQTT, the app reads
    it for /anomalies."""
    return self._anomalies

  def _publish_safety_state(self, state: SafetyState) -> None:
    """Publish the safety state retained on arm/supervisor/state so video's
    rest detection (V5.4) can learn the operator-driven state. Publishing the
    full StateResponse-shaped {safety_state} keeps the topic forward-compatible
    with the Slice-6 machine."""
    self._publish(
      topics.STATE_SUPERVISOR,
      {"safety_state": state.value},
      topics.QOS_STATE,
      topics.RETAIN_STATE,
    )

  # --- SIGHUP reload (§2.13): hot-reloadable control tunables ---------------

  @staticmethod
  def validate_config(cfg: dict) -> None:
    """Reject a config that apply_config could not apply in full. Raises so
    the reloader keeps the running config; it runs the same checks as
    startup, so a reload never accepts a config the next restart would
    refuse."""
    control = cfg.get("control", {})
    refresh = control.get("refresh", {})
    for key in ("jetson_s", "plug_s"):
      if key in refresh and not _positive(refresh[key]):
        raise ValueError(f"control.refresh.{key} must be a positive number")
    _reject_legacy_wiz(control)
    _plug_entries(control.get("plugs"))
    _jetson_config(control.get("jetson"))
    _anomaly_settings(cfg.get("anomalies"))

  def apply_config(self, cfg: dict) -> None:
    """Apply a reloaded config (§2.13). Everything under `control` and
    `anomalies` takes effect:

      - refresh intervals;
      - the Jetson client: rebuilt when `control.jetson` changed (dropped when
        its base_url is removed). A call already running finishes on the old
        client;
      - the anomaly log size, recent count and heartbeat staleness;
      - the plug list, matched by name. A plug whose address, driver and mode
        are unchanged keeps its controller and turn-on time and takes the new
        label, auto-off and retry policy: a new auto-off duration counts from
        when the plug was turned on, so one already past it goes off on the
        next tick. A new plug, or one now bound to a different device, gets a
        new controller and a fresh state read. A removed plug is dropped.

    MQTT, HTTP and storage settings are restart-only (app.py logs a change)."""
    control = cfg.get("control", {})
    refresh = control.get("refresh", {})
    with self._lock:
      if "jetson_s" in refresh:
        self._jetson_refresh_s = float(refresh["jetson_s"])
      if "plug_s" in refresh:
        self._plug_refresh_s = float(refresh["plug_s"])
    self._apply_jetson(_jetson_config(control.get("jetson")))
    self._anomalies.configure(**_anomaly_settings(cfg.get("anomalies")))
    self._apply_plugs([_plug_config(e) for e in _plug_entries(control.get("plugs"))])

  def _apply_jetson(self, jcfg: JetsonConfig | None) -> None:
    with self._lock:
      if jcfg == self._jetson_cfg:
        return
      old, old_cfg = self._jetson, self._jetson_cfg
      self._jetson = JetsonClient(jcfg) if jcfg is not None else None
      self._jetson_cfg = jcfg
      # The cached view came from the old endpoint.
      self._jetson_state = None
    log.info(
      '{"event":"config_reload","jetson":"%s"}',
      jcfg.base_url if jcfg is not None else "removed",
    )
    if old is not None:
      # Let a call in flight on the old client finish (bounded by its timeout)
      # before closing it.
      grace = (old_cfg.timeout_s if old_cfg is not None else 3.0) + 1.0
      t = threading.Timer(grace, old.close)
      t.daemon = True
      t.start()

  def _apply_plugs(self, cfgs: list[PlugConfig]) -> None:
    from .wiz import build_controller

    rebound: list[tuple[str, PlugController]] = []
    with self._lock:
      old = self._plugs
      new: dict[str, PlugController] = {}
      for pcfg in cfgs:
        cur = old.get(pcfg.name)
        if cur is not None and cur.binding == pcfg.binding:
          cur.reconfigure(pcfg)
          new[pcfg.name] = cur
          continue
        plug = build_controller(pcfg, driver=pcfg.driver, mode=pcfg.mode)
        new[pcfg.name] = plug
        # The old state and turn-on time describe a different device (or none).
        self._plug_state[pcfg.name] = PlugState()
        self._on_since.pop(pcfg.name, None)
        rebound.append((pcfg.name, plug))
        log.info(
          '{"event":"config_reload","plug":"%s","change":"%s"}',
          pcfg.name,
          "added" if cur is None else "rebound",
        )
      for name in old.keys() - new.keys():
        self._plug_state.pop(name, None)
        self._on_since.pop(name, None)
        log.info('{"event":"config_reload","plug":"%s","change":"removed"}', name)
      self._plugs = new
    # Read the new devices now rather than at the next refresh, so /state and
    # the auto-off clock catch up straight away.
    for name, plug in rebound:
      self._refresh_plug(name, plug)

  # --- read path -------------------------------------------------------------

  def state(self) -> StateResponse:
    # The Slice-5 sensing fields come from the tracker (its own lock); read them
    # outside self._lock to avoid nesting the two locks.
    vision = self._anomalies.vision_state()
    audio = self._anomalies.audio_state()
    recent = self._anomalies.recent()
    with self._lock:
      hb_at = self._uploader_hb_at
      healthy = None if hb_at is None else (self._now() - hb_at) < UPLOADER_HEARTBEAT_STALENESS_S
      backlog = self._upload_backlog.model_copy(update={"healthy": healthy})
      return StateResponse(
        safety_state=self._safety,
        jetson=self._jetson_state,
        plugs={name: self._plug_view_locked(name) for name in self._plugs},
        camera=CameraState(up=self._camera_up),
        recording=self._recording.model_copy(),
        upload_backlog=backlog,
        vision=vision,
        audio=audio,
        recent_anomalies=recent,
        version=VersionState(component=fessel_version()),
      )

  # --- Jetson actions --------------------------------------------------------

  def pause(self) -> dict:
    return self._jetson_action("pause", SafetyState.PAUSED)

  def stop(self) -> dict:
    return self._jetson_action("stop", SafetyState.STOPPED)

  def resume(self) -> dict:
    return self._jetson_action("resume", SafetyState.RUNNING)

  def _jetson_action(self, action: str, new_state: SafetyState) -> dict:
    jetson = self._jetson_or_raise(action)
    result = getattr(jetson, action)()
    changed = False
    with self._lock:
      changed = self._safety != new_state
      self._safety = new_state
      if isinstance(result, dict) and result and self._jetson is jetson:
        self._jetson_state = result
    if changed:
      self._publish_safety_state(new_state)
    return result

  # --- the arm's cameras -----------------------------------------------------

  def arm_cameras(self) -> list[str]:
    return self._jetson_or_raise("cameras").cameras()

  def arm_camera_image(self, name: str) -> CameraImage:
    return self._jetson_or_raise("cameras").camera_image(name)

  def _jetson_or_raise(self, action: str) -> JetsonClient:
    jetson = self._jetson
    if jetson is None:
      raise JetsonError(action, "jetson client not configured")
    return jetson

  # --- plug actions ----------------------------------------------------------

  def plug_on(self, name: str) -> PlugState:
    return self._set_plug(name, on=True)

  def plug_off(self, name: str) -> PlugState:
    return self._set_plug(name, on=False)

  def _set_plug(self, name: str, *, on: bool) -> PlugState:
    plug = self._plugs.get(name)
    if plug is None:
      raise KeyError(name)
    try:
      verified_on = plug.set_state(on)
    except PlugError as e:
      # Record the failed verify in the cache so /state reflects it, then
      # re-raise so the HTTP layer returns a 5xx. `verified=False` is the
      # signal that the cached `on` is NOT trustworthy. The turn-on time is
      # kept, so a failed auto-off is retried next tick.
      with self._lock:
        if self._plugs.get(name) is plug:
          self._plug_state[name] = PlugState(
            on=e.observed, verified=False, verified_at=_now_iso()
          )
      raise
    ps = PlugState(on=verified_on, verified=True, verified_at=_now_iso())
    with self._lock:
      if self._plugs.get(name) is not plug:
        # A reload replaced or removed the plug while the command ran: the
        # result describes the old device, so it does not go in the cache.
        return ps
      self._plug_state[name] = ps
      if verified_on:
        # Turning on (again) starts the countdown from now.
        self._on_since[name] = (self._now(), datetime.now(UTC))
      else:
        self._on_since.pop(name, None)
      ps = self._plug_view_locked(name)
    self._publish_plug(name, ps)
    return ps

  def _auto_off_deadline_locked(self, name: str) -> tuple[float, datetime] | None:
    """(deadline on the self._now clock, wall-clock deadline), or None when
    the plug is off or has no auto-off."""
    after_s = self._plugs[name].auto_off_after_s
    since = self._on_since.get(name)
    if after_s is None or since is None:
      return None
    return since[0] + after_s, since[1] + timedelta(seconds=after_s)

  def _plug_view_locked(self, name: str) -> PlugState:
    """The cached verified state plus the plug's label and auto-off deadline."""
    deadline = self._auto_off_deadline_locked(name)
    return self._plug_state[name].model_copy(
      update={
        "label": self._plugs[name].label,
        "auto_off_at": deadline[1].isoformat() if deadline else None,
      }
    )

  def check_auto_off(self) -> None:
    """Switch off every plug whose auto-off deadline has passed. Called from
    the background loop; a failed switch-off keeps the turn-on time, so it is
    retried on the next call and stays visible as `verified: false` in
    /state."""
    with self._lock:
      now = self._now()
      due = [
        name
        for name in self._on_since
        if (d := self._auto_off_deadline_locked(name)) is not None and d[0] <= now
      ]
    for name in due:
      try:
        self._set_plug(name, on=False)
      except KeyError:
        continue  # removed by a reload in the meantime
      except PlugError as e:
        log.warning(
          '{"event":"plug_auto_off","plug":"%s","outcome":"error","detail":"%s"}',
          name,
          e.detail,
        )
        continue
      log.info('{"event":"plug_auto_off","plug":"%s","outcome":"ok"}', name)

  def _publish_plug(self, name: str, ps: PlugState) -> None:
    self._publish(topics.plug_state(name), ps.model_dump(), topics.QOS_PLUG, topics.RETAIN_PLUG)

  # --- background refresh ----------------------------------------------------

  def _refresh_loop(self) -> None:
    # Wait one interval before the first refresh: the cache already starts
    # empty/known and an immediate startup refresh would (a) race operator
    # actions issued right after boot and (b) make tests nondeterministic.
    next_jetson = self._jetson_refresh_s
    next_plugs = self._plug_refresh_s
    start = time.monotonic()
    while not self._stop.is_set():
      # Re-read the intervals each iteration so a SIGHUP reload (§2.13) that
      # changes them is honoured promptly, including a shortened tick.
      tick = min(self._jetson_refresh_s, self._plug_refresh_s)
      self._stop.wait(tick)
      if self._stop.is_set():
        return
      elapsed = time.monotonic() - start
      if elapsed >= next_jetson:
        self._refresh_jetson()
        next_jetson = elapsed + self._jetson_refresh_s
      if elapsed >= next_plugs:
        self._refresh_plugs()
        next_plugs = elapsed + self._plug_refresh_s
      # Every tick: auto-off deadlines are hours long, so tick granularity
      # (a few seconds) is precise enough.
      self.check_auto_off()

  def _refresh_jetson(self) -> None:
    jetson = self._jetson
    if jetson is None:
      return
    try:
      st = jetson.state()
    except JetsonError as e:
      log.warning('{"event":"jetson_refresh","outcome":"error","detail":"%s"}', e.detail)
      return
    with self._lock:
      if self._jetson is jetson:
        self._jetson_state = st

  def _refresh_plugs(self) -> None:
    for name, plug in list(self._plugs.items()):
      self._refresh_plug(name, plug)

  def _refresh_plug(self, name: str, plug: PlugController) -> None:
    try:
      on = plug.read_state()
    except Exception as e:  # noqa: BLE001 — refresh is best-effort
      log.warning(
        '{"event":"plug_refresh","plug":"%s","outcome":"error","detail":"%s"}',
        name,
        f"{type(e).__name__}: {e}",
      )
      with self._lock:
        if self._plugs.get(name) is not plug:
          return
        # Mark the cached state unverified so a refresh failure is visible,
        # but keep the last-known `on` (more useful than nulling it).
        prev = self._plug_state.get(name, PlugState())
        self._plug_state[name] = PlugState(on=prev.on, verified=False, verified_at=_now_iso())
      return
    with self._lock:
      if self._plugs.get(name) is not plug:
        return  # replaced or removed by a reload while we read it
      self._plug_state[name] = PlugState(on=on, verified=True, verified_at=_now_iso())
      if not on:
        self._on_since.pop(name, None)
      elif name not in self._on_since:
        # On with no turn-on time (supervisor restart, or a new plug from a
        # reload): count from now rather than leave the plug on indefinitely.
        self._on_since[name] = (self._now(), datetime.now(UTC))
      ps = self._plug_view_locked(name)
    self._publish_plug(name, ps)


def build_control_plane(config: dict, publish: PublishFn) -> ControlPlane:
  """Construct a ControlPlane from the supervisor component's `control` config
  (the `supervisor.control` subtree of fessel.yaml, flattened to `control:` at
  the top of the dict this receives).

  Expected shape (all under `control:`):

    control:
      plugs:                        # a list; rendered in this order
        - name: room-light          # stable slug id (URL, MQTT topic, /state key)
          label: Room light         # dashboard display name (default: name)
          address: 192.168.1.60
          auto_off_after_s: 7200    # optional; omit for no auto-off
          driver: wiz               # optional; 'wiz' (prod, the default) | 'fake' (integration)
          retries: 3                # optional send-and-verify attempts (default 3)
          retry_delay_s: 0.2        # optional pause between attempts (default 0.2)
      jetson:
        base_url: http://192.168.1.40:8080
        timeout_s: 3.0
        auth_token: null            # optional pre-shared token
      refresh:
        jetson_s: 5.0
        plug_s: 10.0

  Every plug setting lives on its own entry; there is no shared block (the
  old `control.wiz` is rejected). Each plug is built with the wiz driver
  (real device, UDP) by default. The integration harness sets `driver: fake`
  for an in-memory bulb, and a fake plug may carry `mode: drop` to make it
  always fail verify (the failure-path assertion); the fake driver needs no
  address. A malformed plug entry raises ValueError: failing loud at startup
  beats silently dropping a plug (a reload rejects it the same way).
  """
  from .wiz import build_controller

  cc = config.get("control", {})
  _reject_legacy_wiz(cc)

  plugs: dict[str, PlugController] = {}
  for pcfg in map(_plug_config, _plug_entries(cc.get("plugs"))):
    plugs[pcfg.name] = build_controller(pcfg, driver=pcfg.driver, mode=pcfg.mode)

  jetson_cfg = _jetson_config(cc.get("jetson"))
  jetson_client = JetsonClient(jetson_cfg) if jetson_cfg is not None else None

  refresh = cc.get("refresh", {})
  # Slice 5: the sensing tracker. `anomalies.{log_cap, recent_cap, staleness_s}`
  # live under the supervisor subtree (X5.2); defaults match the plan.
  anomalies = AnomalyTracker(**_anomaly_settings(config.get("anomalies")))
  return ControlPlane(
    plugs=plugs,
    jetson=jetson_client,
    publish=publish,
    jetson_refresh_s=float(refresh.get("jetson_s", 5.0)),
    plug_refresh_s=float(refresh.get("plug_s", 10.0)),
    anomalies=anomalies,
    jetson_config=jetson_cfg,
  )


def _plug_entries(raw: object) -> list[dict]:
  """Validate the `control.plugs` list and return its entries (config order).

  Rejects the pre-list mapping form (`plugs: {arm: {address: ...}}`) with an
  explicit message, so a stale /etc/fessel/fessel.yaml fails loud instead of
  being misread."""
  if raw is None:
    return []
  if isinstance(raw, dict):
    raise ValueError(
      "control.plugs must be a list of {name, address, label?, auto_off_after_s?} "
      "entries; the old name->settings mapping is no longer supported"
    )
  if not isinstance(raw, list):
    raise ValueError("control.plugs must be a list")
  seen: set[str] = set()
  for i, entry in enumerate(raw):
    if not isinstance(entry, dict):
      raise ValueError(f"control.plugs[{i}] must be a mapping")
    name = entry.get("name")
    if not isinstance(name, str) or not PLUG_NAME_RE.match(name):
      raise ValueError(
        f"control.plugs[{i}].name must be a lowercase slug ([a-z0-9][a-z0-9_-]*), got {name!r}"
      )
    if name in seen:
      raise ValueError(f"control.plugs: duplicate plug name {name!r}")
    seen.add(name)
    after = entry.get("auto_off_after_s")
    if after is not None and not (
      isinstance(after, (int, float)) and not isinstance(after, bool) and after > 0
    ):
      raise ValueError(f"control.plugs[{i}].auto_off_after_s must be a positive number")
    driver = entry.get("driver", "wiz")
    if not isinstance(driver, str):
      raise ValueError(f"control.plugs[{i}].driver must be a string")
    # The real driver needs an address; the fake driver synthesises the bulb.
    if driver != "fake" and not entry.get("address"):
      raise ValueError(f"control.plugs: plug {name!r} has no address")
    retries = entry.get("retries")
    if retries is not None and not (
      isinstance(retries, int) and not isinstance(retries, bool) and retries >= 1
    ):
      raise ValueError(f"control.plugs[{i}].retries must be an int >= 1")
    delay = entry.get("retry_delay_s")
    if delay is not None and not (
      isinstance(delay, (int, float)) and not isinstance(delay, bool) and delay >= 0
    ):
      raise ValueError(f"control.plugs[{i}].retry_delay_s must be a non-negative number")
  return raw


def _plug_config(entry: dict) -> PlugConfig:
  """The PlugConfig for a validated `control.plugs` entry."""
  name = entry["name"]
  return PlugConfig(
    name=name,
    address=entry.get("address") or "fake",
    # An explicit null means the default, as _plug_entries accepts it.
    retries=int(_default(entry.get("retries"), 3)),
    retry_delay_s=float(_default(entry.get("retry_delay_s"), 0.2)),
    label=entry.get("label") or name,
    auto_off_after_s=entry.get("auto_off_after_s"),
    driver=entry.get("driver", "wiz"),
    mode=entry.get("mode", "ok"),
  )


def _jetson_config(raw: object) -> JetsonConfig | None:
  """Validate `control.jetson`; None when it is absent or has no base_url
  (the Jetson endpoints are then disabled)."""
  if raw is None:
    return None
  if not isinstance(raw, dict):
    raise ValueError("control.jetson must be a mapping")
  base_url = raw.get("base_url")
  if not base_url:
    return None
  if not isinstance(base_url, str) or not base_url.startswith(("http://", "https://")):
    raise ValueError("control.jetson.base_url must be an http:// or https:// URL")
  timeout = raw.get("timeout_s", 3.0)
  if not _positive(timeout):
    raise ValueError("control.jetson.timeout_s must be a positive number")
  token = raw.get("auth_token")
  if token is not None and not isinstance(token, str):
    raise ValueError("control.jetson.auth_token must be a string")
  return JetsonConfig(base_url=base_url, timeout_s=float(timeout), auth_token=token)


def _anomaly_settings(raw: object) -> dict:
  """Validate the supervisor `anomalies` section into AnomalyTracker kwargs."""
  if raw is None:
    raw = {}
  if not isinstance(raw, dict):
    raise ValueError("anomalies must be a mapping")
  out = {}
  for key, default in (("log_cap", 100), ("recent_cap", 10)):
    v = raw.get(key, default)
    if not (isinstance(v, int) and not isinstance(v, bool) and v >= 1):
      raise ValueError(f"anomalies.{key} must be an int >= 1")
    out[key] = v
  staleness = raw.get("heartbeat_staleness_s", 6.0)
  if not _positive(staleness):
    raise ValueError("anomalies.heartbeat_staleness_s must be a positive number")
  out["staleness_s"] = float(staleness)
  return out


def _default(v: object, default: object) -> object:
  return default if v is None else v


def _positive(v: object) -> bool:
  return isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0


def _reject_legacy_wiz(control: dict) -> None:
  """Fail loud on the removed shared `control.wiz` block, so a stale
  /etc/fessel/fessel.yaml is not silently run with default retry settings."""
  if "wiz" in control:
    raise ValueError(
      "control.wiz is no longer supported: set driver, retries and retry_delay_s "
      "on each control.plugs entry instead"
    )
