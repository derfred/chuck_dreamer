"""Object localizer perception module — wraps the SAM2 + pose-fit estimator.

It wraps the existing
``ObjectPoseEstimator`` (``chuck_dreamer.perception.estimator``) behind
the :class:`~chuck_dreamer.policies.perception.PerceptionModule`
protocol, emitting world-frame object position (``object_xy``) and its image
projection (``object_uv``).

For a script, :meth:`ObjectLocalizerModule.load` makes one::

    run(policy, perception=[ObjectLocalizerModule.load("bench", first_frame_prompt=(320, 240))])

* **It needs a calibration.** It raises if intrinsics and extrinsics are not in
  the artifact store.
* **It is not real-time** (the estimator's CPU rasterization + SAM2 are slow).
  Inline perception only reduces the policy's rate, not the control loop's.

There is no UI to click the object, so the first-frame SAM2 prompt is a required
``first_frame_prompt``, ``(u, v)``; subsequent frames warm-start from
the previous pose (held as module state, cleared each episode by ``reset``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from omegaconf import DictConfig

from .modalities import IMAGE, OBJECT_UV, OBJECT_XY

__all__ = ["ObjectLocalizerModule"]


class ObjectLocalizerModule:
  """Per-frame object pose via SAM2 + silhouette/edge fit, as a perception module."""

  name = "object_localizer"
  consumes: tuple[str, ...] = (IMAGE,)
  emits: tuple[str, ...] = (OBJECT_XY, OBJECT_UV)

  def __init__(self, estimator, *, first_frame_prompt: tuple[int, int]) -> None:
    self._estimator = estimator
    self._first_frame_prompt = (int(first_frame_prompt[0]), int(first_frame_prompt[1]))
    self._prev_pose = None

  @classmethod
  def load(cls, dataset_id: str, *, first_frame_prompt: tuple[int, int], cfg: DictConfig | None = None) -> ObjectLocalizerModule:
    """With the camera calibration of ``dataset_id``. ``cfg``: the project's
    config, for ``object_localization`` and ``store``; by default as it is."""
    from chuck_dreamer.config import load_config
    from chuck_dreamer.perception import ObjectPoseEstimator, init_from_config
    from chuck_dreamer.store import ArtifactStore, load_calibration

    cfg = load_config() if cfg is None else cfg
    ol = init_from_config(cfg)
    # Strict load — raises MissingArtifact if intrinsics/extrinsics are not
    # in the store.
    calibration, _versions = load_calibration(
      ArtifactStore(Path(cfg.store.root)), dataset_id)
    estimator = ObjectPoseEstimator(
      calibration=calibration,
      mesh_path=Path(ol.mesh_path),
      config={
        "sam2_checkpoint": ol.sam2_checkpoint,
        "use_sam2": ol.use_sam2,
      },
      device=ol.device,
      use_sam2=ol.use_sam2,
    )
    return cls(estimator, first_frame_prompt=first_frame_prompt)

  def reset(self) -> None:
    self._prev_pose = None

  def process(self, data: dict[str, np.ndarray], *, t: float) -> dict[str, np.ndarray]:
    from chuck_dreamer.perception.estimator import pose_to_prompt

    image = data[IMAGE]
    pose = self._estimator.estimate(
      image,
      prev_pose=self._prev_pose,
      prompt=None if self._prev_pose is not None else self._first_frame_prompt,
    )
    if pose is None:
      # Gap (segmentation failed): keep the warm-start anchor, emit nothing.
      return {}
    self._prev_pose = pose
    u, v = pose_to_prompt(pose, self._estimator.camera)
    return {
      OBJECT_XY: np.asarray(pose.xy_mm, dtype=np.float32),
      OBJECT_UV: np.asarray([u, v], dtype=np.float32),
    }
