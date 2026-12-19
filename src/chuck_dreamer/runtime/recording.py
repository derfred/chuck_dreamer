"""Where an episode's recordings go, and what they are called.

``runtime.logging`` decides whether a run is recorded, in which format, in
which directory and under which name. :class:`EpisodeOutput` is that decision
resolved for one episode; the harness builds it once and hands it to the
recording sink and to any component that writes files of its own (see
:class:`EpisodeAware`), so every file of an episode shares one directory,
timestamp and naming scheme.

Names come from a template. Either give the whole template as ``name``, or
give ``prefix`` and/or ``suffix`` and let them compose with the timestamp::

    name:   "{policy}-{time}"          ->  go_to_pose-20261211-055552
    suffix: (default "episode")        ->  episode-20261211-055552
    prefix: "lift"                     ->  lift-episode-20261211-055552
    prefix: "lift", suffix: "{policy}" ->  lift-go_to_pose-20261211-055552

``name`` and ``prefix``/``suffix`` are exclusive. Placeholders: ``{time}``
(``%Y%m%d-%H%M%S``, or ``{time:<strftime>}`` for another format),
``{policy}``, ``{backend}`` and ``{seed}``. A name that is already taken in
the directory gets ``-1``, ``-2``, ... appended.
"""

from __future__ import annotations

import dataclasses
import re
import string
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
  from .modalities import RuntimeObservation

__all__ = [
  "FORMATS",
  "EpisodeAware",
  "EpisodeOutput",
  "RecordingSink",
  "component_name",
  "resolve_name",
]

# Recording formats. hdf5 is reserved for recordings that training can load
# directly; its writer does not exist yet.
FORMATS          = {"rerun": ".rrd", "hdf5": ".h5"}
TIME_FORMAT      = "%Y%m%d-%H%M%S"
DEFAULT_SUFFIX   = "episode"


class _Stamp:
  """``{time}`` renders as :data:`TIME_FORMAT`; ``{time:%H%M}`` as given."""

  def __init__(self, when: datetime) -> None:
    self._when = when

  def __format__(self, spec: str) -> str:
    return self._when.strftime(spec or TIME_FORMAT)


def resolve_name(
  *,
  name: str | None,
  prefix: str | None,
  suffix: str | None,
  default_suffix: str,
  fields: Mapping[str, Any],
  when: datetime,
  what: str = "runtime.logging",
) -> str:
  """Render a recording name from either ``name`` or ``prefix``/``suffix``.

  ``prefix``/``suffix`` compose as ``{prefix}-{suffix}-{time}``; an empty or
  missing ``prefix`` drops out together with its dash, and a missing
  ``suffix`` is ``default_suffix``.
  """
  if name is not None and (prefix is not None or suffix is not None):
    raise ValueError(f"{what}: set either `name` or `prefix`/`suffix`, not both")
  if name is not None:
    template = str(name)
  else:
    parts    = [prefix, default_suffix if suffix is None else suffix, "{time}"]
    template = "-".join(str(p) for p in parts if p)

  values = {**fields, "time": _Stamp(when)}
  for _, key, _, _ in string.Formatter().parse(template):
    if key is not None and key.split(".")[0].split("[")[0] not in values:
      known = ", ".join("{" + k + "}" for k in sorted(values))
      raise ValueError(f"{what}: unknown placeholder {{{key}}} in {template!r}; known: {known}")
  rendered = template.format(**values)
  if not rendered.strip() or rendered.strip(" ./") == "":
    raise ValueError(f"{what}: {template!r} renders to an empty name")
  return rendered


def component_name(target: str, shorthands: Mapping[str, str]) -> str:
  """``{policy}``/``{backend}``: the CLI shorthand for ``target`` if it has
  one, else its class name in snake_case (``my.mod:PickCube`` -> ``pick_cube``)."""
  for short, path in shorthands.items():
    if path == target:
      return short
  cls = re.split(r"[:.]", target)[-1]
  return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", cls).lower()


@dataclass(frozen=True)
class EpisodeOutput:
  """One episode's recording destination, shared by every file it produces.

  ``prefix`` is the configured (unrendered) episode prefix, so a component
  can default its own files to the same one. ``t0`` is the monotonic instant
  at zero on the recording's ``time`` timeline; it is known once the sink has
  started, so it is ``None`` in :meth:`EpisodeAware.on_episode_start`.

  ``metadata`` is how the run was set up (the composed config, the command
  line, ...; see ``harness.recording_metadata``), as ``{key: text}``. Every
  file of the episode should carry it, so any one of them is enough to tell
  what produced it: the sink writes it into the recording, and an
  :class:`EpisodeAware` component that writes a file of its own writes it
  there too.
  """

  enabled: bool
  format: str
  dir: Path
  name: str
  when: datetime
  fields: Mapping[str, Any] = field(default_factory=dict)
  prefix: str | None = None
  t0: float | None = None
  metadata: Mapping[str, str] = field(default_factory=dict)

  @property
  def extension(self) -> str:
    return FORMATS[self.format]

  @property
  def recording_id(self) -> str:
    """Rerun recording id: files that share it open as one recording."""
    return self.name

  @property
  def path(self) -> Path:
    """The episode recording itself."""
    return self.dir / f"{self.name}{self.extension}"

  def with_t0(self, t0: float) -> EpisodeOutput:
    return dataclasses.replace(self, t0=float(t0))

  def unique_path(self, name: str, extension: str | None = None) -> Path:
    """``dir/name.ext``, numbered ``name-1.ext``, ... if that is taken."""
    ext  = self.extension if extension is None else extension
    path = self.dir / f"{name}{ext}"
    n    = 1
    while path.exists():
      path = self.dir / f"{name}-{n}{ext}"
      n   += 1
    return path

  @classmethod
  def from_config(
    cls,
    logging_cfg: Any,
    *,
    fields: Mapping[str, Any],
    when: datetime | None = None,
    metadata: Mapping[str, str] | None = None,
  ) -> EpisodeOutput:
    """Resolve ``runtime.logging`` for one episode.

    ``logging.rerun.rrd_dir``, the setting ``logging.dir`` replaced, is still
    honoured when ``dir`` is absent.
    """
    get     = logging_cfg.get
    fmt     = str(get("format", "rerun"))
    if fmt not in FORMATS:
      raise ValueError(f"runtime.logging.format must be one of {sorted(FORMATS)}; got {fmt!r}")
    rerun   = get("rerun") or {}
    out_dir = get("dir") or rerun.get("rrd_dir") or "runtime_logs/rrd"
    when    = datetime.now() if when is None else when
    prefix  = get("prefix")
    name    = resolve_name(name=get("name"), prefix=prefix, suffix=get("suffix"),
                           default_suffix=DEFAULT_SUFFIX, fields=fields, when=when)
    out     = cls(enabled=bool(get("enabled", True)), format=fmt, dir=Path(str(out_dir)),
                  name=name, when=when, fields=dict(fields), prefix=prefix,
                  metadata=dict(metadata or {}))
    taken   = out.unique_path(name)
    return dataclasses.replace(out, name=taken.name[: -len(out.extension)])


@runtime_checkable
class EpisodeAware(Protocol):
  """A component that writes files of its own alongside an episode.

  The harness calls :meth:`on_episode_start` before the component starts and
  :meth:`on_episode_end` once the episode's recording is closed. Both are
  also called when recording is disabled (``output.enabled`` is false), so a
  component can skip the work that would only feed a file.
  """

  def on_episode_start(self, output: EpisodeOutput) -> None: ...

  def on_episode_end(self, output: EpisodeOutput) -> None: ...


class RecordingSink(Protocol):
  """Where an episode's telemetry and observations are recorded.

  The harness starts one per episode; the control loop feeds it through the
  shared :class:`~chuck_dreamer.runtime.telemetry.TelemetryQueue`, the policy
  loop through :meth:`log_observation`. Implementations:
  :class:`~chuck_dreamer.runtime.rerun_sink.RerunSink` (``format: rerun``) and
  :class:`~chuck_dreamer.runtime.telemetry.DiscardSink` (recording disabled).
  """

  @property
  def path(self) -> Path | None:
    """The recording file, once started (``None`` if nothing is written)."""
    ...

  @property
  def t0(self) -> float:
    """Monotonic instant at zero on the recording's ``time`` timeline."""
    ...

  @property
  def dropped(self) -> int:
    """Observations dropped because the sink fell behind."""
    ...

  def start(self, recording_id: str) -> None: ...

  def stop(self) -> None: ...

  def log_observation(self, obs: RuntimeObservation, *, step: int, t: float) -> None:
    """Record one policy step; ``t`` is a raw ``time.monotonic()`` stamp.

    Called on the policy thread, so it must not block.
    """
    ...
