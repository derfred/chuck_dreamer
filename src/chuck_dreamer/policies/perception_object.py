"""Object localizer perception module — wraps the SAM2 + pose-fit estimator.

It wraps the existing
``ObjectPoseEstimator`` (``chuck_dreamer.perception.estimator``) behind
the runtime :class:`~chuck_dreamer.policies.perception.PerceptionModule`
protocol, emitting world-frame object position (``object_xy``) and its image
projection (``object_uv``).

It is **wired but off by default** (the ``policies.perception`` config list is
empty), for two reasons:

* **It needs a calibration.** ``load_calibration`` is strict —
  it raises if intrinsics/extrinsics aren't in the artifact store — so this
  module's ``from_config`` fails fast with a clear message when calibration
  is absent.
* **It is not real-time** (the estimator's CPU rasterization + SAM2 are slow).
  Inline perception only reduces the policy's rate, not the control loop's.

There is no UI to click the object, so the first-frame SAM2 prompt is a required
``first_frame_prompt: [u, v]`` from config; subsequent frames warm-start from
the previous pose (held as module state, cleared each episode by ``reset``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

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
  def from_config(cls, cfg, **params) -> "ObjectLocalizerModule":
    from omegaconf import OmegaConf

    from chuck_dreamer.perception import ObjectPoseEstimator, init_from_config
    from chuck_dreamer.store import ArtifactStore, load_calibration

    prompt = params.get("first_frame_prompt")
    if prompt is None:
      raise ValueError(
        "ObjectLocalizerModule requires 'first_frame_prompt: [u, v]' in its "
        "params (there is no UI to click the object)")
    dataset_id = params.get("dataset_id")
    if dataset_id is None:
      raise ValueError(
        "ObjectLocalizerModule requires 'dataset_id' in its params to locate the "
        "cached camera calibration")

    ol = init_from_config(cfg)
    store_root = OmegaConf.select(cfg, "store.root") if cfg is not None else None
    if not store_root:
      raise ValueError(
        "ObjectLocalizerModule reads calibration from the artifact store; "
        "set store.root in the config")
    # Strict load — raises MissingArtifact if intrinsics/extrinsics are not
    # in the store.
    calibration, _versions = load_calibration(
      ArtifactStore(Path(store_root)), str(dataset_id))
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
    return cls(estimator, first_frame_prompt=tuple(prompt))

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
