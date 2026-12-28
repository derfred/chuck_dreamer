"""Loading a checkpoint for evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

from chuck_dreamer.eval.checkpoint import load_checkpoint

CHECKPOINT = Path(__file__).resolve().parents[2] / "final.safetensors"


def test_a_checkpoint_loads_without_mlx(monkeypatch):
  """MLX is only there on Apple Silicon."""
  monkeypatch.setitem(sys.modules, "mlx.core", None)
  monkeypatch.delitem(sys.modules, "chuck_dreamer.dreamer.mlx_model", raising=False)
  loaded = load_checkpoint(str(CHECKPOINT), device="cpu")
  assert loaded.model.action_dim == 7 and loaded.model.image_size == 128
