"""Jetson HTTP control client (S3.2).

supervisor calls the Jetson's control API over the **local LAN** (the Jetson
is not on the tailnet — all Jetson<->Pi traffic is local). The client is
intentionally thin: it relays pause/stop/resume and reads /state, and it
surfaces failures honestly rather than swallowing them. supervisor does NOT
implement business logic on top of it; if the Jetson returns 200 the command
is considered relayed.

A non-2xx response or a timeout is raised as JetsonError, which the control
endpoints translate into a 5xx with a structured body. Long timeouts hide
failures on a local LAN, so the timeout is short and configurable.

Auth between supervisor and the Jetson is an optional pre-shared token in a
header, agreed with the Jetson team (J3.1). When unset, no auth header is
sent (the choice is documented Jetson-side and tracked as a config item here).

The images of the arm's cameras come from there too, for a glance and not as
video. They are kept off the path of the control calls: an HTTP client of
their own, one request at a time however many people watch, and an answer
(also a failure) is reused for a moment.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import quote

import httpx

log = logging.getLogger(__name__)

# Descriptive User-Agent so the Jetson side and logs can attribute the traffic
# to supervisor (Slice 1 convention for supervisor's outbound HTTP).
USER_AGENT = "fessel-supervisor"

# An image that is late is of no use: the next one is asked for soon.
IMAGE_TIMEOUT_S = 2.0
# How long an answer about the cameras is given to others who ask the same.
IMAGE_REUSE_S = 0.5
IMAGE_AGE_HEADER = "X-Image-Age-Ms"


class JetsonError(RuntimeError):
  """Raised when the Jetson call failed (timeout, connection error, or non-2xx).

  `status` is the Jetson's HTTP status when one was received, else None.
  """

  def __init__(self, action: str, detail: str, status: int | None = None) -> None:
    super().__init__(detail)
    self.action = action
    self.detail = detail
    self.status = status


@dataclass(frozen=True)
class CameraImage:
  jpeg: bytes
  # Since the camera took it; None when the Jetson did not say.
  age_s: float | None


@dataclass(frozen=True)
class JetsonConfig:
  base_url: str
  timeout_s: float = 3.0
  auth_token: str | None = None


class JetsonClient:
  """Thin HTTP client over the Jetson control API.

  The httpx client factory is injected so tests can supply a transport/mock;
  production builds a default httpx.Client with the short timeout.
  """

  def __init__(
    self,
    cfg: JetsonConfig,
    client: httpx.Client | None = None,
    now: Callable[[], float] = time.monotonic,
  ) -> None:
    self._cfg     = cfg
    self._headers = {"User-Agent": USER_AGENT}
    if cfg.auth_token:
      self._headers["Authorization"] = f"Bearer {cfg.auth_token}"
    self._client = client or httpx.Client(
      base_url=cfg.base_url.rstrip("/"),
      timeout=cfg.timeout_s,
      headers=self._headers,
    )
    self._image_client = client or httpx.Client(
      base_url=cfg.base_url.rstrip("/"),
      timeout=min(cfg.timeout_s, IMAGE_TIMEOUT_S),
      headers=self._headers,
    )
    self._now = now
    # Held while asking about the cameras. Guards _image_answers: path ->
    # (when it was answered, the answer).
    self._image_lock = threading.Lock()
    self._image_answers: dict[str, tuple[float, httpx.Response | JetsonError]] = {}

  def _post(self, action: str, path: str) -> dict:
    try:
      resp = self._client.post(path)
    except httpx.HTTPError as e:
      raise JetsonError(action, f"{type(e).__name__}: {e}") from e
    if resp.status_code >= 400:
      raise JetsonError(action, f"jetson returned {resp.status_code}", status=resp.status_code)
    return _json_or_empty(resp)

  def pause(self) -> dict:
    return self._post("pause", "/control/pause")

  def stop(self) -> dict:
    return self._post("stop", "/control/stop")

  def resume(self) -> dict:
    return self._post("resume", "/control/resume")

  def state(self) -> dict:
    """Read the Jetson's current state. Used by the background refresh and the
    /state aggregation. Raises JetsonError on failure (caller decides whether
    a stale cached value is preferable to surfacing the error)."""
    try:
      resp = self._client.get("/state")
    except httpx.HTTPError as e:
      raise JetsonError("state", f"{type(e).__name__}: {e}") from e
    if resp.status_code >= 400:
      raise JetsonError("state", f"jetson returned {resp.status_code}", status=resp.status_code)
    return _json_or_empty(resp)

  def cameras(self) -> list[str]:
    """The names of the arm's cameras."""
    _, resp = self._ask_cameras("/cameras")
    names = _json_or_empty(resp).get("cameras")
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
      raise JetsonError("cameras", "jetson sent no list of cameras")
    return names

  def camera_image(self, name: str) -> CameraImage:
    """The latest image of a camera. JetsonError with status 404 if there is
    no such camera."""
    at, resp = self._ask_cameras(f"/camera/{quote(name, safe='')}")
    if resp.headers.get("content-type") != "image/jpeg":
      raise JetsonError("cameras", "jetson sent no JPEG")
    try:
      age_s = float(resp.headers[IMAGE_AGE_HEADER]) / 1000 + (self._now() - at)
    except (KeyError, ValueError):
      age_s = None
    return CameraImage(resp.content, age_s)

  def _ask_cameras(self, path: str) -> tuple[float, httpx.Response]:
    """The answer to a GET, and when it came. Whoever has waited for somebody
    else's request gets its answer, so a Jetson that hangs holds up everybody
    for one timeout, not each for theirs in turn."""
    if not self._image_lock.acquire(timeout=2 * IMAGE_TIMEOUT_S):
      raise JetsonError("cameras", "the jetson is slow to send images")
    try:
      now = self._now()
      self._image_answers = {
        p: a for p, a in self._image_answers.items() if now - a[0] < IMAGE_REUSE_S
      }
      if path not in self._image_answers:
        answer = self._fetch_cameras(path)
        self._image_answers[path] = (self._now(), answer)
      at, answer = self._image_answers[path]
    finally:
      self._image_lock.release()
    if isinstance(answer, JetsonError):
      raise JetsonError(answer.action, answer.detail, answer.status)
    return at, answer

  def _fetch_cameras(self, path: str) -> httpx.Response | JetsonError:
    try:
      resp = self._image_client.get(path)
    except httpx.HTTPError as e:
      return JetsonError("cameras", f"{type(e).__name__}: {e}")
    if resp.status_code >= 400:
      why = _json_or_empty(resp).get("error") or f"jetson returned {resp.status_code}"
      return JetsonError("cameras", str(why), status=resp.status_code)
    return resp

  def close(self) -> None:
    self._client.close()
    self._image_client.close()


def _json_or_empty(resp: httpx.Response) -> dict:
  try:
    body = resp.json()
  except ValueError:
    return {}
  return body if isinstance(body, dict) else {"value": body}
