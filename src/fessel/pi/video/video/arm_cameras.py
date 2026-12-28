"""The arm's cameras, from the `video.arm` config: which live streams there are
besides the Pi's own camera, and where chuckd serves them.

  arm:
    base_url: http://192.168.1.40:8080   # chuckd's [http] on the computer at the arm
    cameras:                             # chuckd's camera names
      front: {}                          #   -> stream arm-front, "Arm: front"
      wrist: {label: "Gripper"}          #   -> stream arm-wrist, "Gripper"
    resolution: 640x480                  # the live profile the Pi encodes them at
    fps: 10
    bitrate_bps: 800000
    connect_timeout_s: 15.0

Without the section, or with no cameras, there is only the Pi's own stream.
Pure (no gi), so the config is tested without GStreamer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from fessel_schemas import arm_stream_id, is_live_stream_id

from .pipeline import chuckd_stream_url

# The live profile of the arm's cameras: like the Pi's own live view, for
# situational awareness. Each costs an encoder on the Pi while watched.
DEFAULT_ARM = {
  "resolution": "640x480",
  "fps": 10,
  "bitrate_bps": 800_000,
  "connect_timeout_s": 15.0,
}

PI_STREAM_LABEL = "Pi camera"

_RESOLUTION_RE = re.compile(r"^\d+x\d+$")


@dataclass(frozen=True)
class ArmCamera:
  stream: str  # live stream id, arm-<camera>
  camera: str  # chuckd's name for it
  label: str
  url: str  # chuckd's MJPEG stream of it


@dataclass(frozen=True)
class ArmCameras:
  cameras: tuple[ArmCamera, ...]
  resolution: str
  fps: int
  bitrate_bps: int
  connect_timeout_s: float


def arm_cameras_from_config(arm_cfg: dict | None) -> ArmCameras:
  """Parse `video.arm`; raises ValueError on a config that cannot work."""
  cfg = {**DEFAULT_ARM, **(arm_cfg or {})}
  named = cfg.get("cameras") or {}
  if not isinstance(named, dict):
    raise ValueError("arm.cameras must map chuckd's camera names to {label: ...}")
  base_url = str(cfg.get("base_url") or "")
  if named and not base_url.startswith(("http://", "https://")):
    raise ValueError("arm.base_url must be chuckd's http:// address when arm.cameras is set")
  if not _RESOLUTION_RE.match(str(cfg["resolution"])):
    raise ValueError('arm.resolution must be "<W>x<H>"')
  for key in ("fps", "bitrate_bps", "connect_timeout_s"):
    value = cfg[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
      raise ValueError(f"arm.{key} must be a positive number")
  cameras = []
  for camera, more in named.items():
    camera = str(camera)
    stream = arm_stream_id(camera)
    if not is_live_stream_id(stream):
      raise ValueError(f"arm.cameras: {camera!r} is not a usable camera name")
    if more is not None and not isinstance(more, dict):
      raise ValueError(f"arm.cameras.{camera} must be a mapping, e.g. {{label: ...}}")
    label = str((more or {}).get("label") or f"Arm: {camera}")
    cameras.append(
      ArmCamera(stream=stream, camera=camera, label=label, url=chuckd_stream_url(base_url, camera))
    )
  return ArmCameras(
    cameras=tuple(cameras),
    resolution=str(cfg["resolution"]),
    fps=int(cfg["fps"]),
    bitrate_bps=int(cfg["bitrate_bps"]),
    connect_timeout_s=float(cfg["connect_timeout_s"]),
  )
