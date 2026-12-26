"""A camera whose images come from a program, for ``chuckd`` to read like a real one.

    camera = SimCamera("/tmp/camera")      # cameras.x: driver = "socket", device = "/tmp/camera"
    camera.send(image)                     # (height, width, 3), uint8, RGB

    python -m chuck_dreamer.sim_camera --device /tmp/camera --size 640x480

The second form shows a white bar that wanders from side to side.
"""

from __future__ import annotations

import argparse
import math
import socket
import struct
import threading
import time
from pathlib import Path

import msgpack
import numpy as np


class SimCamera:
  """Listens at ``device``, and sends each image to whoever is connected."""

  def __init__(self, device: str | Path) -> None:
    self.device     = Path(device)
    self._lock      = threading.Lock()
    self._viewers: list[socket.socket] = []
    self._listener  = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    self.device.unlink(missing_ok=True)
    self._listener.bind(str(self.device))
    self._listener.listen()
    threading.Thread(target=self._accept, name="sim-camera", daemon=True).start()

  def _accept(self) -> None:
    while True:
      try:
        viewer, _ = self._listener.accept()
      except OSError:
        return                       # closed
      viewer.settimeout(1.0)
      with self._lock:
        self._viewers.append(viewer)

  def send(self, image: np.ndarray, t: float | None = None) -> None:
    """Send an RGB image, taken at ``t`` on ``time.monotonic``, or now."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
      raise ValueError(f"an image is (height, width, 3), uint8, not {image.shape}, {image.dtype}")
    self.send_encoded("RGB3", image.shape[1], image.shape[0], image.tobytes(), t)

  def send_encoded(self, fourcc: str, width: int, height: int, data: bytes, t: float | None = None) -> None:
    """Send a frame as cameras have it: ``MJPG``, ``YUYV``, ``RGB3`` or ``BGR3``."""
    # The daemon's clock. On macOS time.monotonic is another one, which stands still
    # while the computer sleeps.
    now   = time.monotonic()
    taken = time.clock_gettime(time.CLOCK_MONOTONIC) - (0.0 if t is None else now - t)
    body  = msgpack.packb({"fourcc": fourcc, "width": width, "height": height, "t": taken, "data": data})
    with self._lock:
      viewers = list(self._viewers)
    for viewer in viewers:
      try:
        viewer.sendall(struct.pack("<I", len(body)) + body)
      except OSError:                # gone, or stuck in the middle of a frame
        with self._lock:
          self._viewers.remove(viewer)
        viewer.close()

  def close(self) -> None:
    # Wakes up `accept`, which closing alone does not.
    try:
      self._listener.shutdown(socket.SHUT_RDWR)
    except OSError:
      pass
    self._listener.close()
    self.device.unlink(missing_ok=True)
    with self._lock:
      for viewer in self._viewers:
        viewer.close()
      self._viewers.clear()


def bar(width: int, height: int, at: float) -> np.ndarray:
  """A white bar on black; ``at`` goes from 0, left, to 1, right."""
  image = np.zeros((height, width, 3), np.uint8)
  thick = max(1, width // 20)
  left  = round(at * (width - thick))
  image[:, left:left + thick] = 255
  return image


def main() -> None:
  parser = argparse.ArgumentParser(prog="python -m chuck_dreamer.sim_camera", description="A camera that shows a moving bar.")
  parser.add_argument("--device", type=Path, required=True, help="its socket, for the daemon's cameras.*.device")
  parser.add_argument("--size", default="640x480", metavar="WxH")
  parser.add_argument("--fps", type=float, default=30.0)
  args = parser.parse_args()
  width, height = (int(n) for n in args.size.split("x"))

  camera = SimCamera(args.device)
  try:
    due = time.monotonic()
    while True:
      camera.send(bar(width, height, (1 - math.cos(due)) / 2))
      due = max(due + 1 / args.fps, time.monotonic())
      time.sleep(max(0.0, due - time.monotonic()))
  except KeyboardInterrupt:
    pass
  finally:
    camera.close()


if __name__ == "__main__":
  main()
