"""Holds ``ReplayBuffer._evict`` to its Lean model (``formal/Eviction.lean``).

The table, written by ``formal/Table.lean``, has every buffer of up to four
episodes drawn from three kinds, against two capacities.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from chuck_dreamer.training.replay_buffer import ReplayBuffer

ROWS = json.loads((Path(__file__).parent / "eviction_table.json").read_text())


def test_eviction_matches_the_model():
  assert ROWS
  for row in ROWS:
    buf = ReplayBuffer(capacity_steps=row["cap"], min_episode_len=1, protected_tags=["keep"])
    for steps, protected in row["before"]:
      buf._episodes.append({"action": np.zeros((steps, 1)), "tags": ("keep",) if protected else ()})
      buf._total_steps += steps
    buf._evict()
    assert [[len(ep["action"]), bool(ep["tags"])] for ep in buf._episodes] == row["after"], row
    assert len(buf) == sum(steps for steps, _ in row["after"])
