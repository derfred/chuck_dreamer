"""What runs in the policy's process: policies, leaders and perception modules.

The arm, the cameras and the safety limits are the daemon's (``rust/``), and
:func:`run` runs a policy on it::

    from chuck_dreamer.policies import FigureEight, run

    run(FigureEight(width_m=0.1), rate_hz=20)

A :class:`Survey` lets the script choose, first, from what the daemon offers::

    with Survey() as survey:
      camera = survey.require("camera/wrist", "camera/front")
      table  = survey.prefer("tip/table")
      survey.run(Grasp(camera=camera, in_table_frame=table is not None))
"""

from __future__ import annotations

from .drive import Drive, arguments
from .modalities import (
  ModalityError,
  RuntimeObservation,
  Unsupported,
  check_required,
  compose_modalities,
)
from .perception import PerceptionModule, PerceptionPipeline
from .survey import NoDaemon, Plan, Survey, run
from .sources import FigureEight, GoToPose, ManualPolicy, PoseSequence, SineSweep
from .teleop import (
  FakeLeaderReader,
  LeaderReader,
  LeaderState,
  ScriptedLeaderReader,
)

__all__ = [
  "run",
  "arguments",
  "Survey",
  "Plan",
  "NoDaemon",
  "Drive",
  "RuntimeObservation",
  "ModalityError",
  "Unsupported",
  "compose_modalities",
  "check_required",
  "PerceptionModule",
  "PerceptionPipeline",
  "GoToPose",
  "PoseSequence",
  "FigureEight",
  "SineSweep",
  "ManualPolicy",
  "LeaderReader",
  "FakeLeaderReader",
  "ScriptedLeaderReader",
  "LeaderState",
]
