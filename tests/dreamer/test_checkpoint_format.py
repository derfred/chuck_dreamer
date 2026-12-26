"""The MLX and PyTorch backends write the same ``.safetensors`` format."""

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from chuck_dreamer.config import load_config  # noqa: E402
from chuck_dreamer.dreamer import build_model  # noqa: E402

DEVICES    = ("mlx", "cpu")
OBS_SHAPE  = {"image": (32, 32, 3), "joints": (5,)}
ACTION_DIM = 7


def _build(device, obs_mode=("image", "joints"), aux_scale=1.0):
  cfg = load_config()
  cfg.hardware.device           = device
  cfg.env.obs_mode              = list(obs_mode)
  cfg.training.losses.aux_scale = aux_scale
  cfg.model.encoder.image_size  = 32
  for part in (cfg.model.encoder, cfg.model.decoder):
    # Every size differs, so a wrongly permuted weight cannot fit by accident.
    part.cnn_channels = [6, 10, 14]
    part.cnn_kernels  = [4, 4, 4]
    part.cnn_strides  = [2, 2, 2]
  return build_model(cfg, obs_shape={c: OBS_SHAPE[c] for c in obs_mode}, action_dim=ACTION_DIM)


def _train_step(model, obs_mode=("image", "joints")):
  rng = np.random.default_rng(0)

  def normal(*shape):
    return rng.standard_normal((2, 3, *shape)).astype(np.float32)

  model.wm_update(model.coerce({
    "obs":        {c: normal(*OBS_SHAPE[c]) for c in obs_mode},
    "action":     normal(ACTION_DIM),
    "reward":     normal(),
    "aux_target": normal(5),
  }))


def _layout(path):
  with safe_open(str(path), framework="np") as f:
    slices = {k: f.get_slice(k) for k in f.keys()}
    return {k: (tuple(s.get_shape()), s.get_dtype()) for k, s in slices.items()}, set(f.metadata())


def _forward(model):
  """Every head's output, without sampling, on fixed inputs."""
  rng = np.random.default_rng(1)

  def normal(*shape):
    return model.coerce(rng.standard_normal((4, *shape)).astype(np.float32))

  feat  = normal(model.feat_dim)
  embed = model.encode({c: normal(*OBS_SHAPE[c]) for c in ("image", "joints")})
  state = model.posterior_step(model.initial_state(4), normal(ACTION_DIM), embed, sample=False)
  state = model.prior_step(state, normal(ACTION_DIM), sample=False)
  out = {
    "embed": embed, "h": state.h, "s": state.s, "reward": model.predict_reward(feat),
    "critic": model.critic(feat), "actor": model.actor_action(feat, sample=False),
    "aux": model.aux_head(feat), **model.decode(feat),
  }
  return {k: v.detach().numpy() if isinstance(v, torch.Tensor) else np.array(v) for k, v in out.items()}


@pytest.mark.parametrize("trained", [False, True])
@pytest.mark.parametrize("aux_scale", [0.0, 1.0])
@pytest.mark.parametrize("obs_mode", [("image",), ("joints",), ("image", "joints")])
def test_both_backends_write_the_same_layout(tmp_path, obs_mode, aux_scale, trained):
  layouts = []
  for device in DEVICES:
    model = _build(device, obs_mode, aux_scale)
    if trained:
      _train_step(model, obs_mode)
    path = tmp_path / f"{device}.safetensors"
    model.save(str(path), extra_metadata={"iteration": "3"})
    layouts.append(_layout(path))
  assert layouts[0] == layouts[1]
  assert {k.split(".")[0] for k in layouts[0][0]} == {"wm", "actor", "critic"}


@pytest.mark.parametrize("source, target", [DEVICES, DEVICES[::-1]])
def test_a_checkpoint_survives_the_other_backend(tmp_path, source, target):
  original, copy = _build(source), _build(target)
  _train_step(original)
  original.save(str(tmp_path / "a.safetensors"), extra_metadata={"iteration": "3"})
  assert copy.load(str(tmp_path / "a.safetensors")) == {"iteration": "3"}
  copy.save(str(tmp_path / "b.safetensors"))

  a, b = load_file(tmp_path / "a.safetensors"), load_file(tmp_path / "b.safetensors")
  assert a.keys() == b.keys()
  assert [k for k in a if not torch.equal(a[k], b[k])] == []

  expected, actual = _forward(original), _forward(copy)
  for name in expected:
    np.testing.assert_allclose(actual[name], expected[name], atol=2e-5, err_msg=name)


def _learning_rate(model):
  opt = model._opt_wm
  return float(opt.learning_rate if hasattr(opt, "learning_rate") else opt.param_groups[0]["lr"])


@pytest.mark.parametrize("device", DEVICES)
def test_resuming_takes_the_learning_rate_from_the_config(tmp_path, device):
  path = str(tmp_path / "ckpt.safetensors")
  _build(device).save(path)
  # MLX checkpoints used to carry the optimizer, learning rate included.
  save_file({**load_file(path),
             "opt_wm.step":          torch.tensor(9, dtype=torch.uint64),
             "opt_wm.learning_rate": torch.tensor(0.5)}, path)

  model      = _build(device)
  configured = pytest.approx(float(model.config.training.optimizer.wm_lr))
  model.load(path)
  assert _learning_rate(model) == configured
  _train_step(model)
  assert _learning_rate(model) == configured
