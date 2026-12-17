"""Configuration management using OmegaConf."""

from typing import Any, Mapping, Optional, Sequence

import numpy as np
from omegaconf import DictConfig, ListConfig, OmegaConf

from .config_compose import (  # noqa: F401 -- re-exported
  BASE_DIR, Composed, Composition, ConfigError, compose, discover_groups, search_dirs,
)


# Spatial dim at the CNN bottleneck (after all encoder strided convs).
# Combined with the per-layer strides this fixes the input resolution:
#   image_size = CNN_BOTTLENECK_HW * prod(strides)
CNN_BOTTLENECK_HW = 4


def derive_image_size(strides: tuple[int, ...]) -> int:
  """Image side length implied by an encoder's per-layer strides.

  Each conv strides spatial dims down and we want the post-encoder feature
  map to be ``CNN_BOTTLENECK_HW`` per side, so the input must be
  ``CNN_BOTTLENECK_HW * prod(strides)`` per side. Padding is chosen
  per-layer in the encoder so each layer divides cleanly.
  """
  prod = 1
  for s in strides:
    prod *= int(s)
  return CNN_BOTTLENECK_HW * prod


# Idempotent: ``replace=True`` keeps re-imports during testing from raising.
OmegaConf.register_new_resolver(
  "derive_image_size",
  lambda strides: derive_image_size(tuple(int(s) for s in strides)),
  replace=True,
)


def load_composed(
  config_path: Optional[str | Sequence[str]] = None,
  overrides: Sequence[str] = (),
  aliases: Optional[Mapping[str, Any]] = None,
  *,
  profile: Optional[str] = None,
  groups: Sequence[str] = (),
  config_dirs: Sequence[str] = (),
) -> Composed:
  """Compose the config (see :mod:`chuck_dreamer.config_compose`), then normalize it.

  Precedence (lowest -> highest, last wins):
    1. ``configs/base/*.yaml`` (every repository default).
    2. The chosen variant of each config group (``groups`` as
       ``"group=variant"``, on top of the profile's and ``-c`` files' choices).
    3. ``profile`` (``configs/profiles/<name>.yaml``, or a path).
    4. Each path in ``config_path`` in order.
    5. ``aliases`` (CLI shortcuts; ``None`` values skipped).
    6. ``overrides`` (``-o key=value`` flags).

  ``config_dirs`` are searched for groups and profiles before ``configs/``
  (as is ``$CHUCK_CONFIG_PATH``). A key no base file defines is an error,
  outside the free-form component params.

  Afterwards ``cfg.training.data.warmup_source`` and ``cfg.eval.source`` are
  ``list[dict]`` with ``path``, ``format``, ``num_episodes`` per entry, and
  ``runtime.sensors`` / ``runtime.perception`` are ordered lists.
  """
  if config_path is None:
    configs: list[str] = []
  elif isinstance(config_path, str):
    configs = [config_path]
  else:
    configs = list(config_path)

  composed = compose(
    profile=profile, configs=configs, groups=groups, aliases=aliases,
    overrides=overrides, config_dirs=config_dirs,
  )
  cfg = composed.cfg
  if cfg.get("seed") is None:
    cfg.seed = int(np.random.default_rng().integers(0, 2**31))
  _normalize_warmup_source(cfg)
  _normalize_eval_source(cfg)
  _normalize_obs_mode(cfg)
  return composed


def load_config(
  config_path: Optional[str | Sequence[str]] = None,
  overrides: Sequence[str] = (),
  aliases: Optional[Mapping[str, Any]] = None,
  *,
  profile: Optional[str] = None,
  groups: Sequence[str] = (),
  config_dirs: Sequence[str] = (),
) -> DictConfig:
  """The composed, normalized config; see :func:`load_composed` for the layers.

  Notebooks and scripts select a profile or variants the same way the CLI
  does: ``load_config(profile="bench", groups=["safety=lab_box"])``.
  """
  return load_composed(
    config_path, overrides, aliases,
    profile=profile, groups=groups, config_dirs=config_dirs,
  ).cfg


def group_variants(group: str, config_dirs: Sequence[str] = ()) -> list[str]:
  """Variant names of a config group on the search path (``[]`` if no such group)."""
  info = discover_groups(search_dirs(config_dirs)).get(group)
  return sorted(info.variants) if info else []


def lookup_device(
  cfg: DictConfig,
  path: str,
  pytorch_only: bool = False,
) -> str:
  """Resolve the device string at ``path`` in ``cfg`` to a concrete device.

  ``path`` is a dotted key (e.g. ``"hardware.device"`` or
  ``"object_localization.device"``) — the config carries several device
  fields, so callers name the one they mean. A missing key, ``None``, or
  ``"auto"`` triggers discovery: mlx → cuda → mps → cpu, picking the first
  available backend (cpu if nothing importable). mlx wins whenever it's
  importable; it's only skipped under ``pytorch_only`` (below). On mps we
  set ``PYTORCH_ENABLE_MPS_FALLBACK`` so ops without an MPS kernel fall
  back to cpu rather than erroring. Any other value passes through
  unchanged (e.g. ``"cuda:1"``, ``"mlx"``).

  With ``pytorch_only=True`` an ``"mlx"`` device raises and mlx is dropped
  from discovery — use it at call sites that hand the result to a
  torch-only API (SAM2, ``torch.device``) where the MLX backend makes no
  sense.
  """
  raw       = OmegaConf.select(cfg, path)
  requested = str(raw).lower() if raw is not None else "auto"

  if pytorch_only and requested == "mlx":
    raise ValueError(
      f"{path}=mlx is not valid here; this call site requires a torch device.")

  if requested != "auto":
    return requested

  if not pytorch_only and _mlx_available():
    return "mlx"
  try:
    import torch
    if torch.cuda.is_available():
      return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
      import os
      os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
      return "mps"
  except ImportError:
    pass
  return "cpu"


def _mlx_available() -> bool:
  """Whether the MLX backend can be imported (Apple-silicon only)."""
  try:
    import mlx.core  # noqa: F401
    return True
  except ImportError:
    return False


def _normalize_episode_source(
  raw: Any,
  default_fmt: Any,
  default_n: Any,
) -> list[dict]:
  """Expand a path / dict / list-of-either spec into a uniform ``list[dict]``.

  Accepts three forms:
    * ``str``                  — single path, inherits the supplied
                                 ``default_fmt`` / ``default_n``.
    * ``list`` of str | dict   — mixed entries; dict entries may override
                                 ``format`` / ``num_episodes`` per source.
    * ``dict``                 — single entry, same override rules as a
                                 list-of-one dict.

  Each output entry carries fully-resolved ``path``, ``format``,
  ``num_episodes`` keys.
  """
  if isinstance(raw, str):
    items: list[Any] = [raw]
  elif isinstance(raw, ListConfig):
    items = list(raw)
  else:
    items = [raw]

  normalized: list[dict] = []
  for item in items:
    if isinstance(item, str):
      normalized.append({
        "path":         item,
        "format":       default_fmt,
        "num_episodes": default_n,
      })
    else:
      normalized.append({
        "path":         item["path"],
        "format":       item.get("format",       default_fmt),
        "num_episodes": item.get("num_episodes", default_n),
      })
  return normalized


def _normalize_warmup_source(cfg: DictConfig) -> None:
  """Normalize ``training.data.warmup_source`` into a ``list[dict]``.

  After normalization the top-level ``warmup_format`` /
  ``warmup_num_episodes`` keys are deleted so consumers can't accidentally
  read stale defaults.
  """
  data_cfg = cfg.training.data
  data_cfg.warmup_source = _normalize_episode_source(
    data_cfg.warmup_source,
    data_cfg.warmup_format,
    data_cfg.warmup_num_episodes,
  )
  del data_cfg.warmup_format
  del data_cfg.warmup_num_episodes


def _normalize_obs_mode(cfg: DictConfig) -> None:
  """Normalize ``env.obs_mode`` into a canonical list of component names.

  Accepts a string (legacy single-mode form) or a list of strings, and
  rewrites both to a list under ``cfg.env.obs_mode``. Delegates the
  vocabulary check to :func:`Observation.normalize_obs_mode` — typos
  trip here rather than at the encoder.
  """
  from .training.observation import normalize_obs_mode

  raw = cfg.env.obs_mode
  cfg.env.obs_mode = list(normalize_obs_mode(raw))


def _normalize_eval_source(cfg: DictConfig) -> None:
  """Normalize ``eval.source`` into a ``list[dict]``.

  After normalization the top-level ``eval.data_format`` /
  ``eval.num_episodes`` keys are deleted so consumers can't accidentally
  read stale defaults.
  """
  eval_cfg = cfg.eval
  eval_cfg.source = _normalize_episode_source(
    eval_cfg.source,
    eval_cfg.data_format,
    eval_cfg.num_episodes,
  )
  del eval_cfg.data_format
  del eval_cfg.num_episodes


if __name__ == "__main__":
  print(OmegaConf.to_yaml(load_config()))
