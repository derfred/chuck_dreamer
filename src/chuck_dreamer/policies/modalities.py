"""The modality-bearing runtime observation, plus startup composition checks.

A :class:`RuntimeObservation` exposes the ``t`` / ``q_meas`` / ``leader_qpos``
*attributes* the scripted policies read (``GoToPose`` / ``SineSweep`` read
``obs.t``; ``ManualPolicy`` reads ``obs.leader_qpos`` / ``obs.has_leader`` /
``obs.q_meas``), the full ``modalities`` dict of what the daemon sent and
perception made of it, and an adapter to the training-side component-dict
:class:`~chuck_dreamer.training.observation.Observation` the Dreamer encoder
consumes (M6).

The modality *names* are the training component vocabulary
(``image`` / ``joints`` / ``proprio`` / ``ee`` / ``object_xy`` / ``object_uv``)
re-exported here so the runtime and the model agree on a single set, plus the
runtime-only ``leader_qpos`` and the always-present ``t`` / ``q_meas``.

:func:`compose_modalities` builds the active set the session produces and
validates that the perception pipeline is order-consistent;
:func:`check_required` is the fail-fast: a session whose
declared required modality is produced by nobody never starts.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from chuck_dreamer.training.observation import (
  EE,
  IMAGE,
  JOINTS,
  OBJECT_UV,
  OBJECT_XY,
  PROPRIO,
  VALID_COMPONENTS,
)
from chuck_dreamer.training.observation import Observation as TrainingObservation

if TYPE_CHECKING:
  from .perception import PerceptionModule
  from .teleop import LeaderState

__all__ = [
  "RuntimeObservation",
  "ModalityError",
  "compose_modalities",
  "check_required",
  # re-exported modality names
  "IMAGE",
  "JOINTS",
  "PROPRIO",
  "EE",
  "OBJECT_XY",
  "OBJECT_UV",
  "VALID_COMPONENTS",
  "LEADER_QPOS",
  "T",
  "Q_MEAS",
]

# Runtime-only / always-present modality names. ``t`` and ``q_meas`` are there
# at every step; ``leader_qpos`` is the teleop modality.
T = "t"
Q_MEAS = "q_meas"
LEADER_QPOS = "leader_qpos"

# What there always is before any perception runs.
_BASE_MODALITIES = frozenset({T, Q_MEAS})


class Unsupported(ValueError):
  """This policy cannot run on this robot: what the ``require...`` methods of a
  :class:`~chuck_dreamer.policies.Survey` raise, and scripts may too."""


class ModalityError(Unsupported):
  """A required modality is unproduced, or a pipeline consume is unsatisfiable."""


@dataclass(frozen=True)
class RuntimeObservation:
  """What a policy sees at one step: clock + joints + all produced modalities.

  ``t`` / ``q_meas`` / ``leader_qpos`` are named attributes for the scripted
  policies. ``modalities`` is the full dict of this step, from the daemon and
  from perception (it *includes* ``t`` /
  ``q_meas`` / ``leader_qpos`` so introspection over :meth:`present` is
  complete); the typed accessors and :meth:`get` read from it.

  TODO(M6): revisit the observation interface before plugging in Dreamer. This
  surface is a deliberate bridge — attribute accessors for the scripted
  policies plus a ``modalities`` dict and a :meth:`to_observation` adapter onto
  the training component-dict ``Observation``. M6 should spend dedicated cycles
  reconciling the runtime observation, the training ``Observation``, and
  Dreamer's declared obs-space: units (e.g. object_xy is mm from the localizer
  vs metres in training), dtypes, image-normalization timing, world-frame
  conventions, and whether ``to_observation`` is the right seam or the runtime
  should build the training ``Observation`` natively. Do not treat this as
  final.
  """

  t: float
  """Seconds since the producing :meth:`Policy.reset` call."""

  q_meas: np.ndarray
  """Latest measured joint positions, shape ``(n_joints,)``."""

  leader_qpos: np.ndarray | None = None
  """Latest leader joint positions in follower order + radians, shape
  ``(n_joints,)``; ``None`` when no leader is configured or before its first
  read."""

  modalities: dict[str, np.ndarray] = field(default_factory=dict)
  """Every modality produced this step, keyed by modality name (the daemon's,
  perception emits, and the base ``t`` / ``q_meas`` / ``leader_qpos``)."""

  leader: "LeaderState | None" = None
  """The leader reading behind :attr:`leader_qpos`, with its ``age`` and ``ok``."""

  metrics: dict[str, Any] = field(default_factory=dict, repr=False)
  """What :meth:`log` has been given."""

  def log(self, values: Mapping[str, Any] | None = None, /, **metrics: Any) -> None:
    """Have numbers, strings and arrays about this step recorded, as ``metrics/<name>``.

    ``values`` is for names such as ``plan/cost``. They are sent once ``act`` has
    returned and its action is on its way, and nowhere if nobody records. For
    messages use ``logging``: they are recorded too, from INFO up.
    """
    self.metrics.update(values or {}, **metrics)

  # -- introspection (spec §5) ----------------------------------------------

  def get(self, name: str, default=None):
    """The value for modality ``name``, or ``default`` if absent this step."""
    return self.modalities.get(name, default)

  def has(self, name: str) -> bool:
    """Whether modality ``name`` is present this step."""
    return name in self.modalities

  def present(self) -> frozenset[str]:
    """The set of modality names present in this observation."""
    return frozenset(self.modalities)

  # -- typed accessors over well-known modalities ---------------------------

  @property
  def image(self) -> np.ndarray | None:
    """The camera image modality, shape ``(H, W, 3)`` uint8, or ``None``."""
    return self.modalities.get(IMAGE)

  @property
  def object_xy(self) -> np.ndarray | None:
    """World-frame object position (estimator-native units), or ``None``."""
    return self.modalities.get(OBJECT_XY)

  @property
  def object_uv(self) -> np.ndarray | None:
    """Object pixel coordinates ``(u, v)`` in the camera image, or ``None``."""
    return self.modalities.get(OBJECT_UV)

  @property
  def has_leader(self) -> bool:
    """Whether a leader-modality reading is present this step."""
    return self.leader_qpos is not None

  # -- M6 adapter -----------------------------------------------------------

  def to_observation(self, obs_mode: tuple[str, ...]) -> TrainingObservation:
    """Build the training component-dict ``Observation`` for ``obs_mode``.

    Raises if any requested component is absent this step — the caller is
    expected to have validated the policy's obs-space against the composed
    modality set at startup (see :func:`check_required`), so a miss here is a
    per-step gap (e.g. the localizer found no mask) worth surfacing loudly.
    """
    missing = [c for c in obs_mode if c not in self.modalities]
    if missing:
      raise ModalityError(
        f"to_observation(): components {missing!r} absent this step "
        f"(present={sorted(self.modalities)!r})")
    return TrainingObservation.from_components(
      {c: self.modalities[c] for c in obs_mode})


# -- composition + fail-fast ---------------------------------------------------


def compose_modalities(
  offered: Iterable[str],
  perception: Iterable[PerceptionModule],
  *,
  leader_present: bool = False,
) -> frozenset[str]:
  """Return the active modality set and validate the pipeline order.

  Active set = ``{t, q_meas}`` (+ ``leader_qpos`` when a leader is enabled)
  ∪ what the daemon ``offered`` ∪ every perception module's ``emits``.

  Each module's ``consumes`` must be a subset of everything there before it.
  Unlike the offline stage machinery this does **not** reorder -- the pipeline
  is a deliberate, stateful authoring choice -- it only raises
  :class:`ModalityError` on an unsatisfiable consume.
  """
  available: set[str] = {*_BASE_MODALITIES, *offered}
  if leader_present:
    available.add(LEADER_QPOS)
  for m in perception:
    missing = [c for c in m.consumes if c not in available]
    if missing:
      raise ModalityError(
        f"perception module {m.name!r} consumes {missing!r} which neither the daemon nor an "
        f"earlier module produces; available before it = {sorted(available)!r}")
    available.update(m.emits)
  return frozenset(available)


def check_required(required: frozenset[str], available: frozenset[str]) -> None:
  """Fail fast if any required modality is unproduced."""
  missing = required - available
  if missing:
    raise ModalityError(
      f"required modality(s) {sorted(missing)!r} are not produced by the daemon "
      f"or a perception module; available = {sorted(available)!r}")
