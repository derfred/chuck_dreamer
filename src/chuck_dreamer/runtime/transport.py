"""Framed pickle messages over a Unix-domain socket: the client-server wire.

Client-server mode (``main.py serve`` + ``main.py run --remote <socket>``) needs
one transport both sides speak. This module keeps it deliberately small:
length-prefixed pickle frames on a local socket. Pickle is already the
project's serialization choice for plain array containers
(:mod:`chuck_dreamer.common.episode`), the socket is filesystem-permissioned
(``0600``) and local to the robot host, so the usual "never unpickle untrusted
data" caveat is satisfied by the file mode, not by the format.

Message shape: any picklable object, conventionally a dict with a ``kind`` key.
Server -> client: ``hello_ack``, ``rpc_result``, ``reset``, ``obs``,
``session_end``. Client -> server: ``hello``, ``rpc``, ``action``.
"""

from __future__ import annotations

import pickle
import socket
import struct
import threading
from typing import Any

PROTOCOL_VERSION = 1

# 8-byte big-endian length header; 512 MiB cap guards a corrupt header.
_HEADER = struct.Struct(">Q")
MAX_FRAME_BYTES = 512 * 1024 * 1024


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
  """Read exactly ``n`` bytes; ``None`` on a clean EOF before the first byte,
  ``EOFError`` if the connection dies mid-frame."""
  chunks: list[bytes] = []
  remaining = n
  while remaining > 0:
    chunk = sock.recv(remaining)
    if not chunk:
      if not chunks:
        return None
      raise EOFError("connection closed mid-frame")
    chunks.append(chunk)
    remaining -= len(chunk)
  return b"".join(chunks)


def send_msg(sock: socket.socket, msg: Any) -> None:
  """Send one length-prefixed pickle frame."""
  payload = pickle.dumps(msg, protocol=5)
  sock.sendall(_HEADER.pack(len(payload)) + payload)


def recv_msg(sock: socket.socket) -> Any | None:
  """Receive one frame; ``None`` on clean EOF, ``EOFError`` mid-frame."""
  header = _recv_exact(sock, _HEADER.size)
  if header is None:
    return None
  (n,) = _HEADER.unpack(header)
  if n > MAX_FRAME_BYTES:
    raise ValueError(f"frame header claims {n} bytes (> {MAX_FRAME_BYTES}); refusing")
  payload = _recv_exact(sock, n)
  if payload is None:
    raise EOFError("connection closed mid-frame")
  return pickle.loads(payload)


class Connection:
  """A framed message channel over one socket, safe for concurrent senders.

  Receiving is single-threaded by design: exactly one reader loop per
  connection dispatches frames (the server runs one per client, the client one
  total). Sending may come from several threads (policy loop stream + RPC
  answers), so it is serialized under a lock.
  """

  def __init__(self, sock: socket.socket) -> None:
    self._sock       = sock
    self._send_lock  = threading.Lock()
    self._closed     = False
    self._close_lock = threading.Lock()

  @property
  def closed(self) -> bool:
    with self._close_lock:
      return self._closed

  def send(self, msg: Any) -> None:
    """Send one frame; raises :class:`ConnectionError` once closed."""
    with self._send_lock:
      if self.closed:
        raise ConnectionError("connection is closed")
      send_msg(self._sock, msg)

  def recv(self) -> Any | None:
    """Next frame, or ``None`` on clean EOF."""
    return recv_msg(self._sock)

  def close(self) -> None:
    with self._close_lock:
      if self._closed:
        return
      self._closed = True
    try:
      self._sock.shutdown(socket.SHUT_RDWR)
    except OSError:
      pass
    self._sock.close()


def connect(socket_path: str | Any, timeout_s: float = 10.0) -> Connection:
  """Connect to a server's unix socket and return the framed connection."""
  path = str(socket_path)
  sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
  sock.settimeout(timeout_s)
  try:
    sock.connect(path)
  except OSError:
    sock.close()
    raise
  sock.settimeout(None)
  return Connection(sock)


def listen(socket_path: str | Any, *, backlog: int = 8) -> socket.socket:
  """Bind + listen on a unix socket, removing a stale socket file first.

  The socket is created ``0600``: the pickle protocol must not be reachable
  by other users on the host.
  """
  import os
  import stat
  from pathlib import Path

  path = Path(socket_path)
  path.parent.mkdir(parents=True, exist_ok=True)
  if path.exists():
    if not stat.S_ISSOCK(path.stat().st_mode):
      raise FileExistsError(f"{path} exists and is not a socket; refusing to remove it")
    path.unlink()
  sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
  sock.bind(str(path))
  os.chmod(path, 0o600)
  sock.listen(backlog)
  sock.settimeout(0.5)   # accept() wakes up to notice shutdown
  return sock
