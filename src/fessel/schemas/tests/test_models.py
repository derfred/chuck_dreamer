import pytest
from pydantic import ValidationError

from fessel_schemas import (
  ArmMode,
  ArmState,
  Capabilities,
  DEFAULT_LIVE_STREAM,
  LiveActivate,
  LiveDeactivate,
  LiveState,
  LiveStateValue,
  LiveStream,
  ModeTriplet,
  PlugState,
  RecordingStartCmd,
  SafetyState,
  StateResponse,
  arm_stream_id,
  is_live_stream_id,
  mode_from_canonical,
  mode_to_canonical,
)


def test_mode_canonical_roundtrip():
  m = ModeTriplet(resolution="1280x720", fps=30, bitrate_bps=2_500_000)
  s = mode_to_canonical(m)
  assert s == "1280x720@30@2500000"
  assert mode_from_canonical(s) == m


def test_mode_from_canonical_rejects_garbage():
  with pytest.raises(ValueError):
    mode_from_canonical("nonsense")
  with pytest.raises(ValueError):
    mode_from_canonical("1280x720@30")  # missing bitrate


def test_capabilities_payload():
  mode = ModeTriplet(resolution="640x480", fps=15, bitrate_bps=800_000)
  caps = Capabilities(recording_mode=mode, max_lookback_seconds=120.0)
  dumped = caps.model_dump()
  # Recording resolution is a deploy setting carried in capabilities, and the
  # look-back bound tells the UI how far a recording can reach into the ring.
  # There is no `modes` list — the UI no longer picks a mode.
  assert dumped["recording_mode"]["resolution"] == "640x480"
  assert dumped["max_lookback_seconds"] == 120.0
  assert "modes" not in dumped


def test_recording_start_cmd_lookback_and_upload():
  # No per-recording mode (recording reuses the ring encode); look-back defaults
  # to 0 (start now) and upload_when_done defaults false.
  cmd = RecordingStartCmd(recording_id="r1")
  assert cmd.lookback_seconds == 0.0
  assert cmd.upload_when_done is False
  assert not hasattr(cmd, "mode")
  cmd2 = RecordingStartCmd(recording_id="r2", lookback_seconds=45.0, upload_when_done=True)
  assert cmd2.lookback_seconds == 45.0 and cmd2.upload_when_done is True
  with pytest.raises(ValidationError):
    RecordingStartCmd(recording_id="r3", lookback_seconds=-1.0)


def test_live_commands_name_only_their_stream():
  # No mode in activation (§2.2): the live commands name a stream, and an old
  # parameterless one means the Pi's own camera.
  a = LiveActivate()
  assert a.model_dump() == {"stream": DEFAULT_LIVE_STREAM} == {"stream": "pi"}
  # Unknown wire fields are ignored (pydantic default), not an error.
  assert LiveActivate.model_validate({"stray": "x"}).model_dump() == {"stream": "pi"}
  assert LiveDeactivate.model_validate({"stream": "arm-front"}).stream == "arm-front"
  for bad in ("", "Pi", "arm/front", "-x", "a" * 33):
    with pytest.raises(ValidationError):
      LiveActivate(stream=bad)
    assert not is_live_stream_id(bad)
  st = LiveState(state=LiveStateValue.running)
  assert st.model_dump()["state"] == "running" and st.stream == "pi"
  assert arm_stream_id("front") == "arm-front" and is_live_stream_id("arm-wrist_cam")


def test_live_streams_are_told_with_their_state():
  caps = Capabilities.model_validate(
    {"recording_mode": {"resolution": "1280x720", "fps": 30, "bitrate_bps": 1}, "max_lookback_seconds": 1}
  )
  assert caps.live_streams == {}
  st = StateResponse(live_streams={"pi": LiveStream(label="Pi camera", state=LiveStateValue.off)})
  assert st.model_dump(mode="json")["live_streams"] == {"pi": {"label": "Pi camera", "state": "off"}}
  assert StateResponse().live_streams == {}


def test_state_response_defaults():
  # The Slice-3 placeholder default: IDLE, no Jetson reached, no plugs verified.
  st = StateResponse()
  dumped = st.model_dump()
  assert dumped["safety_state"] == "IDLE"
  assert dumped["jetson"] is None
  assert dumped["plugs"] == {}
  assert dumped["camera"]["up"] is None


def test_state_response_with_plugs():
  st = StateResponse(
    safety_state=SafetyState.STOPPED,
    jetson={"state": "stopped"},
    plugs={
      "room-light": PlugState(
        on=True,
        verified=True,
        verified_at="2026-06-04T00:00:00Z",
        label="Room light",
        auto_off_at="2026-06-04T02:00:00Z",
      ),
      "desk-lamp": PlugState(on=False, verified=True, verified_at="2026-06-04T00:00:00Z"),
    },
  )
  dumped = st.model_dump()
  assert dumped["safety_state"] == "STOPPED"
  assert dumped["plugs"]["room-light"]["on"] is True
  assert dumped["plugs"]["room-light"]["label"] == "Room light"
  assert dumped["plugs"]["room-light"]["auto_off_at"] == "2026-06-04T02:00:00Z"
  assert dumped["plugs"]["desk-lamp"]["auto_off_at"] is None
  # Config order is preserved on the wire (the dashboard renders in this order).
  assert list(dumped["plugs"]) == ["room-light", "desk-lamp"]


def test_plug_state_unverified_default():
  # A plug whose verify failed: on may be known-or-unknown, verified is False.
  p = PlugState(on=False, verified=False, verified_at="2026-06-04T00:00:00Z")
  assert p.verified is False


# --- Slice 5 sensing shapes ---------------------------------------------------


def test_state_response_slice5_defaults():
  # Vision/audio default to not-healthy (no heartbeat seen yet); no anomalies.
  st = StateResponse()
  dumped = st.model_dump()
  assert dumped["vision"]["healthy"] is False
  assert dumped["vision"]["activity_score_ema"] == 0.0
  assert dumped["audio"]["healthy"] is False
  assert dumped["audio"]["level_db"] is None
  assert dumped["recent_anomalies"] == []


def test_anomaly_log_entry_roundtrip():
  from fessel_schemas import AnomalyLogEntry, AnomalyType, SafeBoxEvent

  ev = SafeBoxEvent(ts="2026-06-05T00:00:00Z", outside_fraction=0.18, threshold=0.05)
  entry = AnomalyLogEntry(
    ts=ev.ts,
    type=AnomalyType.safe_box_violation,
    anomaly_recording_id="rec-1",
    payload=ev.model_dump(mode="json"),
  )
  dumped = entry.model_dump(mode="json")
  assert dumped["type"] == "safe_box_violation"
  assert dumped["cleared"] is False
  assert dumped["payload"]["outside_fraction"] == 0.18


def test_anomaly_recording_metadata_is_listing_compatible():
  # S5.4: the anomaly metadata must carry the fields supervisor's /recordings
  # listing reads, plus a `type` discriminator.
  from fessel_schemas import AnomalyRecordingMetadata, AnomalyType

  meta = AnomalyRecordingMetadata(
    id="anom-1",
    anomaly_event_type=AnomalyType.audio_spike,
    trigger_ts="2026-06-05T00:00:00Z",
    started_at="2026-06-05T00:00:00Z",
    ended_at="2026-06-05T00:01:30Z",
    duration_seconds=90,
    segments=45,
  )
  dumped = meta.model_dump(mode="json")
  assert dumped["type"] == "anomaly"
  assert dumped["operator"] is None
  assert dumped["flagged_for_upload"] is False
  assert dumped["upload_state"] == "none"


def test_arm_state_from_a_runtime_state_body():
  # The `arm` block chuckd serves under GET /state.
  arm = ArmState.model_validate({
    "mode": "estop",
    "faults": ["OVER_TEMP"],
    "breach": {"ee_pos": [0.1, 0.2, 0.3], "outside_by_m": 0.03, "tick": 7, "t_wall": 1.5},
    "ticks": 9,
  })
  assert arm.mode is ArmMode.estop
  assert arm.breach is not None and arm.breach.outside_by_m == 0.03
  assert ArmState.model_validate({"mode": "normal"}).model_dump() == {
    "mode": "normal", "faults": [], "breach": None, "ticks": None}
  with pytest.raises(ValidationError):
    ArmState.model_validate({"mode": "flying"})


def test_jetson_passthrough_stays_opaque_with_or_without_arm():
  # A Jetson without an `arm` block (the J3.1 mock) is unchanged, and an `arm`
  # block is passed through verbatim, not coerced or rejected here.
  assert StateResponse(jetson={"state": "active", "home": True}).model_dump()["jetson"] == {
    "state": "active", "home": True}
  odd = {"state": "stopped", "arm": {"mode": "unexpected"}}
  assert StateResponse(jetson=odd).model_dump()["jetson"] == odd
