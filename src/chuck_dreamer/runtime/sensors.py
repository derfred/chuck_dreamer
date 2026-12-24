"""Camera sensors — latest-value producer slots sampled at policy-step time.

A :class:`Sensor` is the observation-side analog of the M2 ``LeaderReader``
(``teleop.py``): a producer with a non-blocking ``latest()`` the policy loop
samples each step. Each sensor declares the modalities it ``produces`` so the
startup composition (``modalities.compose_modalities``) can fail fast.

``SimCameraSensor`` renders the MuJoCo scene through the backend's model/data —
the exact ``mujoco.Renderer`` recipe used by ``sim/pushing_env.py`` — and must
hold the backend's ``physics_lock`` while rendering (the renderer touches the
shared mjData stack that the physics thread writes via ``mj_step``).

``WebcamSensor`` reads a real camera (by index or device path) on a background
poll thread so ``latest()`` never blocks the policy loop; ``cv2`` is imported
lazily in ``start`` so the module stays import-safe on a machine without OpenCV.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .modalities import IMAGE
from .threads import PacedLoop

logger = logging.getLogger(__name__)

__all__ = ["Sensor", "SimCameraSensor", "WebcamSensor"]


def _parse_hw(render_size, *, default: tuple[int, int]) -> tuple[int, int]:
  """Coerce a ``"HxW"`` string (or ``(H, W)`` pair) to an ``(H, W)`` int tuple."""
  if render_size is None:
    return default
  if isinstance(render_size, str):
    h, w = (int(x) for x in render_size.lower().split("x"))
    return h, w
  h, w = (int(x) for x in render_size)
  return h, w


@runtime_checkable
class Sensor(Protocol):
  name: str                       # entity-path stem, e.g. "camera/front"
  produces: tuple[str, ...]       # modalities emitted, e.g. ("image",)

  def start(self) -> None: ...
  def stop(self) -> None: ...
  def latest(self) -> dict[str, np.ndarray] | None: ...   # None before first sample


class SimCameraSensor:
  """MuJoCo render of the backend's scene as the ``image`` modality.

  Renders synchronously inside ``latest()`` so it needs no thread of its own;
  ``start`` / ``stop`` manage the ``mujoco.Renderer`` and a private scratch
  ``MjData``.

  Crucially, the render does **not** hold the backend's physics lock for the
  slow GL call. The live ``mjData`` state is snapshotted into a private scratch
  buffer under the lock (a ~0.1 ms copy + ``mj_forward``), then the lock is
  released and ``render()`` runs lock-free against the scratch buffer. Holding
  the lock across the full ~5 ms render starved the control loop (which needs
  the same lock every tick), collapsing its tick rate — exactly the
  "slow perception must not affect the control loop" invariant (spec §3.2/§4.1).
  The scratch buffer mirrors ``MujocoBackend._fk_ee``'s pattern.

  The ``mujoco.Renderer`` owns a GL context that is bound to the thread that
  creates it: constructing it on one thread and calling ``render()`` on another
  crashes (SIGTRAP on macOS). ``start`` runs on the main thread but ``latest``
  runs on the policy thread, so the renderer is built **lazily on first
  ``latest``** — on the policy thread that uses it — and torn down only from
  that same thread (``stop``, called from the main thread, just drops the
  reference; process teardown reclaims the context).
  """

  produces: tuple[str, ...] = (IMAGE,)

  def __init__(
    self,
    backend,
    *,
    camera: str = "main_camera",
    height: int = 240,
    width: int = 320,
    name: str = "camera/front",
  ) -> None:
    if not (hasattr(backend, "model") and hasattr(backend, "data")
            and hasattr(backend, "physics_lock")):
      raise TypeError(
        f"SimCameraSensor needs a MuJoCo-style backend (model/data/physics_lock); "
        f"{type(backend).__name__} does not")
    self.name                     = name
    self._backend                 = backend
    self._camera                  = camera
    self._height                  = int(height)
    self._width                   = int(width)
    self._renderer: Any           = None
    self._scratch: Any            = None
    self._started                 = False
    self._owner_ident: int | None = None  # thread that built the GL context

  @classmethod
  def from_config(cls, cfg, *, backend, **params) -> "SimCameraSensor":
    render_size   = params.pop("render_size", None)
    height, width = _parse_hw(render_size, default=(240, 320))
    return cls(backend, height=height, width=width, **params)

  def start(self) -> None:
    # The renderer + its GL context are built lazily in latest() on the policy
    # thread (the GL context is thread-bound). start() only arms the sensor.
    self._started = True

  def stop(self) -> None:
    # Called from the main thread; only close the GL context if we happen to be
    # on the thread that created it. Otherwise drop the reference and let process
    # teardown reclaim it (closing a GL context cross-thread crashes).
    if self._renderer is not None and threading.get_ident() == self._owner_ident:
      self._renderer.close()
    self._renderer = None
    self._scratch = None
    self._started = False

  def latest(self) -> dict[str, np.ndarray] | None:
    import mujoco  # type: ignore[import-untyped]

    if not self._started:
      return None
    if self._renderer is None:
      # Build the renderer + scratch on this (policy) thread so the GL context
      # is created and used on the same thread.
      self._renderer    = mujoco.Renderer(self._backend.model, self._height, self._width)
      self._scratch     = mujoco.MjData(self._backend.model)
      self._owner_ident = threading.get_ident()
    # Snapshot the live state into the scratch buffer under the lock (cheap),
    # then render lock-free so the control loop is never starved by the GL call.
    with self._backend.physics_lock():
      self._scratch.qpos[:] = self._backend.data.qpos
      self._scratch.qvel[:] = self._backend.data.qvel
      mujoco.mj_forward(self._backend.model, self._scratch)
    self._renderer.update_scene(self._scratch, camera=self._camera)
    img = np.asarray(self._renderer.render(), dtype=np.uint8)
    return {IMAGE: img}


def _parse_device(device: int | str) -> int | str:
  """A camera index (``0``, ``"0"``) as an int; anything else (a path) as-is."""
  if isinstance(device, str) and device.strip().isdigit():
    return int(device.strip())
  return device


def _fourcc_code(fourcc: str) -> int:
  """Pack a 4-char code (e.g. ``"MJPG"``) as OpenCV's little-endian int fourcc."""
  return sum(ord(ch) << (8 * i) for i, ch in enumerate(fourcc))


class WebcamSensor(PacedLoop):
  """Real camera via ``cv2.VideoCapture`` on a background poll thread.

  ``device`` is a camera index or a device path. Prefer a stable path such as
  ``/dev/v4l/by-id/usb-...-video-index0`` on a machine with several cameras:
  ``/dev/videoN`` numbering depends on enumeration order and each UVC camera
  registers more than one node.

  Cameras are free to ignore the requested size, fps and fourcc, so ``start``
  logs what the device actually negotiated and warns on a size mismatch. A
  device that cannot be opened raises at ``start`` instead of silently yielding
  no frames. When reads keep failing for ``stale_after_s`` the held frame is
  dropped, so ``latest()`` reports a gap (``None``) rather than serving a frozen
  image as if it were live.
  """

  produces: tuple[str, ...] = (IMAGE,)

  def __init__(
    self,
    *,
    device: int | str = 0,
    height: int = 480,
    width: int = 640,
    fps: float | None = None,
    fourcc: str | None = None,
    name: str = "camera/front",
    poll_rate_hz: float = 30.0,
    stale_after_s: float = 1.0,
  ) -> None:
    super().__init__("runtime-webcam", poll_rate_hz)
    if fourcc is not None and len(fourcc) != 4:
      raise ValueError(f"fourcc must be 4 characters, got {fourcc!r}")
    self.name                       = name
    self._device                    = _parse_device(device)
    self._height                    = int(height)
    self._width                     = int(width)
    self._fps                       = None if fps is None else float(fps)
    self._fourcc                    = fourcc
    self._stale_after_s             = float(stale_after_s)
    self._cap: Any                  = None  # cv2.VideoCapture (untyped import)
    self._lock                      = threading.Lock()
    self._latest: np.ndarray | None = None
    self._overruns                  = 0
    self._overrun_logged_at         = float("-inf")

  @classmethod
  def from_config(cls, cfg, **params) -> "WebcamSensor":
    render_size = params.pop("render_size", None)
    if render_size is not None:
      params["height"], params["width"] = _parse_hw(render_size, default=(480, 640))
    return cls(**params)

  def daemon_config(self) -> dict[str, Any]:
    """This camera for ``chuckd``, which reads it without OpenCV or this class."""
    return {
      "device": str(self._device), "width": self._width, "height": self._height,
      "fps": self._fps, "fourcc": self._fourcc, "stale_after_s": self._stale_after_s,
    }

  def _on_start(self) -> None:
    import cv2  # type: ignore[import-not-found]

    cap = cv2.VideoCapture(self._device)
    if not cap.isOpened():
      cap.release()
      raise RuntimeError(
        f"could not open camera {self._device!r} (missing device, wrong index/path, "
        f"no permission, or already in use by another process)")
    if self._fourcc is not None:
      cap.set(cv2.CAP_PROP_FOURCC, _fourcc_code(self._fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
    if self._fps is not None:
      cap.set(cv2.CAP_PROP_FPS, self._fps)

    got_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    got_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    got_fps = float(cap.get(cv2.CAP_PROP_FPS))
    logger.info(
      "camera %s opened %r: %dx%d @ %.1f fps (requested %dx%d%s)",
      self.name, self._device, got_w, got_h, got_fps, self._width, self._height,
      "" if self._fps is None else f" @ {self._fps:g} fps")
    if (got_w, got_h) != (self._width, self._height):
      logger.warning(
        "camera %s delivers %dx%d, not the requested %dx%d; set render_size to a "
        "mode the device supports (v4l2-ctl -d <dev> --list-formats-ext)",
        self.name, got_w, got_h, self._width, self._height)
    self._cap = cap

  def _on_stop(self) -> None:
    if self._cap is not None:
      self._cap.release()
      self._cap = None
    with self._lock:
      self._latest = None

  def latest(self) -> dict[str, np.ndarray] | None:
    with self._lock:
      img = None if self._latest is None else self._latest.copy()
    return None if img is None else {IMAGE: img}

  def _run(self) -> None:
    import cv2  # type: ignore[import-not-found]

    last_ok = time.monotonic()
    stale   = False
    first   = True
    for _ in self.paced():
      ok, frame = self._cap.read()
      now = time.monotonic()
      if ok and frame is not None:
        if first:
          logger.info("camera %s first frame: shape %s", self.name, tuple(frame.shape))
          first = False
        if stale:
          logger.info("camera %s recovered after %.1fs without frames", self.name, now - last_ok)
          stale = False
        last_ok = now
        # cv2 yields BGR; the rest of the pipeline expects RGB.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with self._lock:
          self._latest = np.asarray(rgb, dtype=np.uint8)
      elif not stale and now - last_ok >= self._stale_after_s:
        logger.warning(
          "camera %s: no frame for %.1fs; dropping the held frame", self.name, now - last_ok)
        stale = True
        with self._lock:
          self._latest = None

  def _on_overrun(self, late_by_s: float) -> None:
    # cap.read() blocks until the device has a frame, so a poll rate at or above
    # the camera's own rate overruns routinely: summarise instead of per tick.
    self._overruns += 1
    now = time.monotonic()
    if now - self._overrun_logged_at >= 10.0:
      logger.warning(
        "webcam poll overran %d time(s) (last by %.4fs, rate %.1f Hz)",
        self._overruns, late_by_s, 1.0 / self.period)
      self._overruns = 0
      self._overrun_logged_at = now
