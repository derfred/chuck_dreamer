"""Messages to and from ``chuckd``: a JSON header plus raw arrays.

The format is described, and implemented for the other side, in
``rust/daemon/src/wire.rs``.
"""

from __future__ import annotations

import json
import socket
import struct
from collections.abc import Mapping
from typing import Any

import numpy as np

_HEAD = struct.Struct(">II")
_MAX  = 1 << 30


def send(sock: socket.socket, header: Mapping[str, Any], arrays: Mapping[str, np.ndarray] | None = None) -> None:
  entries: dict[str, Any] = {}
  body: list[np.ndarray]  = []
  at = 0
  for name, value in (arrays or {}).items():
    a = np.ascontiguousarray(value)
    if a.dtype.hasobject:
      raise TypeError(f"array {name!r} holds Python objects")
    # ascontiguousarray makes a scalar 1-d; its own shape goes on the wire.
    entries[name] = {"dtype": a.dtype.str, "shape": list(np.shape(value)), "at": at, "len": a.nbytes}
    at += a.nbytes
    body.append(a)
  head = json.dumps({**header, "arrays": entries}, allow_nan=False).encode()
  sock.sendall(_HEAD.pack(len(head), at) + head)
  for a in body:
    if a.nbytes:
      sock.sendall(a.reshape(-1).view(np.uint8))


def recv(sock: socket.socket) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
  """The next message, or ``None`` if the peer closed the connection."""
  head = _read(sock, _HEAD.size, eof_ok=True)
  if head is None:
    return None
  n_header, n_body = _HEAD.unpack(head)
  if n_header > _MAX or n_body > _MAX:
    raise ConnectionError("not a chuckd message")
  header = json.loads(_read(sock, n_header) or b"")
  body   = _read(sock, n_body)
  arrays = {}
  for name, e in header.pop("arrays", {}).items():
    dtype        = np.dtype(e["dtype"])
    count        = e["len"] // dtype.itemsize
    # Copied: aligned, and writable for perception modules that work in place.
    arrays[name] = np.frombuffer(body or b"", dtype, count, e["at"]).reshape(e["shape"]).copy()
  return header, arrays


def _read(sock: socket.socket, n: int, *, eof_ok: bool = False) -> bytearray | None:
  buf  = bytearray(n)
  view = memoryview(buf)
  got  = 0
  while got < n:
    k = sock.recv_into(view[got:])
    if k == 0:
      if eof_ok and got == 0:
        return None
      raise ConnectionError("the connection broke in the middle of a message")
    got += k
  return buf
