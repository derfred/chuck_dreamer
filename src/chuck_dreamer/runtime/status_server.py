"""Read-only HTTP status endpoint for the runtime's safety/control state.

Serves the Jetson control-API ``GET /state`` shape (J3.1, see
``src/fessel/integration/mocks/jetson_mock.py``) plus an ``arm`` block, so the
fessel supervisor -- which caches the Jetson's ``/state`` and passes it through
to the dashboard -- can show the control loop's mode, fault flags and the
breach behind a latched e-stop:

  GET /state   -> 200 {"state": "active|paused|stopped",
                       "arm": {"mode": "normal|braking|braked|estop",
                               "faults": ["OVER_TEMP", ...],
                               "breach": {"ee_pos": [x, y, z], "outside_by_m": m,
                                          "tick": n, "t_wall": s} | null,
                               "ticks": n}}
  GET /healthz -> 200 {"status": "ok"}

Mode -> J3.1 ``state``: NORMAL is ``active``; BRAKING/BRAKED are ``paused`` (a
deliberate, recoverable stop with the arm coming to / holding rest); ESTOP is
``stopped`` (a latched freeze that needs an explicit release).

Strictly read-only: there are no POST routes, so nothing here can release or
e-stop the arm. Stdlib only, one daemon thread.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .control_loop import LoopStatus
from .control_mode import ControlMode
from .control_state import FaultFlags

logger = logging.getLogger(__name__)

_JETSON_STATE: dict[ControlMode, str] = {
  ControlMode.NORMAL:  "active",
  ControlMode.BRAKING: "paused",
  ControlMode.BRAKED:  "paused",
  ControlMode.ESTOP:   "stopped",
}


def fault_names(faults: FaultFlags) -> list[str]:
  """Set flags by name, lowest bit first (``NONE`` -> ``[]``)."""
  return [f.name for f in FaultFlags if f.value and f in faults and f.name is not None]


def status_payload(status: LoopStatus) -> dict[str, Any]:
  """The ``GET /state`` body for ``status``."""
  breach = None
  if status.breach is not None:
    b      = status.breach
    breach = {
      "ee_pos":       list(b.ee_pos),
      "outside_by_m": b.outside_by_m,
      "tick":         b.tick,
      "t_wall":       b.t_wall,
    }
  return {
    "state": _JETSON_STATE[status.mode],
    "arm": {
      "mode":   status.mode.value,
      "faults": fault_names(status.faults),
      "breach": breach,
      "ticks":  status.ticks,
    },
  }


class StatusServer:
  """Serves ``status()`` snapshots over HTTP on a daemon thread."""

  def __init__(self, status: Callable[[], LoopStatus], host: str = "127.0.0.1", port: int = 8081) -> None:
    self._status = status
    self._httpd  = ThreadingHTTPServer((host, int(port)), self._handler())
    self._httpd.daemon_threads = True
    self._thread: threading.Thread | None = None

  @property
  def address(self) -> tuple[str, int]:
    """The bound ``(host, port)`` -- the real port when configured with 0."""
    host, port = self._httpd.server_address[:2]
    return str(host), int(port)

  def start(self) -> None:
    self._thread = threading.Thread(target=self._httpd.serve_forever, name="runtime-status", daemon=True)
    self._thread.start()
    logger.info("runtime status server listening on http://%s:%d", *self.address)

  def stop(self) -> None:
    if self._thread is not None:
      self._httpd.shutdown()
      self._thread.join(timeout=2.0)
      self._thread = None
    self._httpd.server_close()

  def _handler(self) -> type[BaseHTTPRequestHandler]:
    status = self._status

    class Handler(BaseHTTPRequestHandler):
      def _send(self, code: int, body: dict) -> None:
        payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

      def do_GET(self) -> None:  # noqa: N802 -- BaseHTTPRequestHandler dispatch name
        path = self.path.split("?", 1)[0]
        if path == "/state":
          try:
            body = status_payload(status())
          except Exception:                                 # noqa: BLE001
            logger.exception("runtime status snapshot failed")
            self._send(500, {"error": "status unavailable"})
            return
          self._send(200, body)
        elif path == "/healthz":
          self._send(200, {"status": "ok"})
        else:
          self._send(404, {"error": "not found", "path": path})

      def log_message(self, fmt: str, *args: Any) -> None:
        logger.debug("status %s", fmt % args)

    return Handler


def build_status_server(cfg: Any, status: Callable[[], LoopStatus]) -> StatusServer | None:
  """A server per ``runtime.status_server``, or ``None`` when disabled."""
  if cfg is None or not bool(cfg.get("enabled", False)):
    return None
  return StatusServer(status, host=str(cfg.get("host", "127.0.0.1")), port=int(cfg.get("port", 8081)))
