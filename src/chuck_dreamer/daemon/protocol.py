"""The wire format of ``chuckd``: framed MessagePack maps.

The daemon's side, with every message, is ``rust/daemon/src/protocol.rs``.
"""

from __future__ import annotations

import socket
import struct
from typing import Any

import cv2
import msgpack
import numpy as np

VERSION = 1
#: Where the daemon is, unless its config says otherwise.
SOCKET = "/tmp/chuckd.sock"

_LENGTH = struct.Struct("<I")
_MAX_REPLY = 256 << 20

_DTYPES = {
  "bool": np.dtype("?"),
  "u8":   np.dtype("u1"),
  "i64":  np.dtype("<i8"),
  "f32":  np.dtype("<f4"),
  "f64":  np.dtype("<f8"),
}
_NAMES = {dtype: name for name, dtype in _DTYPES.items()}


class DaemonError(RuntimeError):
  """The daemon refused a request. ``code`` says why, for programs."""

  def __init__(self, code: str, message: str) -> None:
    super().__init__(message)
    self.code = code


class SessionEnded(DaemonError):
  """The session is over: an e-stop, an operator, or a client too long silent."""


def error(fault: dict[str, Any]) -> DaemonError:
  code, message = str(fault["code"]), str(fault["message"])
  if code == "session_ended":
    return SessionEnded(code, message)
  return DaemonError(code, message)


def encode_array(value: Any) -> dict[str, Any]:
  array = np.asarray(value)
  if array.dtype.newbyteorder("<") not in _NAMES:
    # Whatever holds all its values, such as i64 for an int32.
    array = next((array.astype(t) for t in (_DTYPES["i64"], _DTYPES["f32"], _DTYPES["f64"])
                  if array.dtype.kind in "iuf" and np.can_cast(array.dtype, t, "safe")), array)
  name = _NAMES.get(array.dtype.newbyteorder("<"))
  if name is None:
    raise TypeError(f"cannot send an array of {array.dtype}; use one of {', '.join(_DTYPES)}")
  data = array.astype(_DTYPES[name], copy=False).tobytes()
  return {"dtype": name, "shape": list(array.shape), "data": data}


def decode_array(message: dict[str, Any]) -> np.ndarray:
  """The array, not to be written to. An image that came as a JPEG is RGB too."""
  if "jpeg" in message:
    image = cv2.imdecode(np.frombuffer(message["jpeg"], np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
      raise ValueError("the daemon sent a damaged JPEG")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
  return np.frombuffer(message["data"], _DTYPES[message["dtype"]]).reshape(message["shape"])


def send(sock: socket.socket, message: dict[str, Any]) -> None:
  body = msgpack.packb(message)
  sock.sendall(_LENGTH.pack(len(body)) + body)


def receive(sock: socket.socket) -> dict[str, Any]:
  (length,) = _LENGTH.unpack(_read(sock, _LENGTH.size))
  if length > _MAX_REPLY:
    raise ConnectionError(f"the daemon sent a frame of {length} bytes")
  message = msgpack.unpackb(_read(sock, length))
  if not isinstance(message, dict):
    raise ConnectionError("the daemon sent something other than a map")
  return message


def _read(sock: socket.socket, n: int) -> bytearray:
  data = bytearray(n)
  view = memoryview(data)
  while view:
    got = sock.recv_into(view)
    if got == 0:
      raise ConnectionError("the daemon closed the connection")
    view = view[got:]
  return data
