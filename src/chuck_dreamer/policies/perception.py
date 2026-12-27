"""The perception pipeline.

A perception module declares the modalities it ``consumes`` and ``emits`` and
transforms a per-step modality dict in place. The pipeline runs the configured
modules **inline at the start of each policy step**, in order — so slow
perception reduces the effective policy rate but never touches the control loop,
which is the daemon's. This mirrors the offline
``Stage`` protocol's ``produces`` / ``requires`` idea
(``lerobot/nodes``) but is online and stateful: a module may hold
per-episode warm-start state, cleared by :meth:`PerceptionModule.reset` at the
top of each episode.

The SAM2 object localizer lives in ``perception_object.py`` (off by default). The
pose of the tip, ``ee``, comes from the daemon.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

__all__ = ["PerceptionModule", "PerceptionPipeline"]


@runtime_checkable
class PerceptionModule(Protocol):
  name: str
  consumes: tuple[str, ...]
  emits: tuple[str, ...]

  def reset(self) -> None:
    """Clear per-episode state (e.g. warm-start pose). Called once per episode."""
    ...

  def process(self, data: dict[str, np.ndarray], *, t: float) -> dict[str, np.ndarray]:
    """Read ``consumes`` from ``data``; return only the new ``emits`` entries.

    The pipeline merges the returned dict back into ``data`` so a later module
    can consume it. Returning an empty dict is the "gap" signal (e.g. the
    localizer found no mask this step): the modality is simply absent from the
    observation, which the typed accessors report as ``None``.
    """
    ...


class PerceptionPipeline:
  """Runs an ordered list of perception modules inline each policy step."""

  def __init__(self, modules: list[PerceptionModule]) -> None:
    self._modules = list(modules)

  @property
  def modules(self) -> list[PerceptionModule]:
    return list(self._modules)

  def reset(self) -> None:
    """Forward ``reset`` to every module (per-episode warm-start clear)."""
    for m in self._modules:
      m.reset()

  def run(self, data: dict[str, np.ndarray], *, t: float) -> dict[str, np.ndarray]:
    """Fold each module's emits into ``data``, in configured order. A module
    without what it consumes this time, such as a camera only preferred and now
    lost, is left out, and so are its emits."""
    for m in self._modules:
      if all(c in data for c in m.consumes):
        data.update(m.process(data, t=t))
    return data
