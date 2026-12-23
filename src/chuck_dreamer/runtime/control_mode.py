"""The control loop's modes.

::

    NORMAL   --request_estop--> ESTOP    --release--> NORMAL
    NORMAL   --stop_for_shutdown--> BRAKING  --(at rest)--> BRAKED --release--> NORMAL
    BRAKING  --request_estop--> ESTOP          (escalation always wins)
    BRAKED   --request_estop--> ESTOP

Stops are latched: they persist until explicitly released, so a producer that
has not noticed the request cannot drive the arm out of a stopped state. The
machine itself is ``rust/core/src/mode.rs``.
"""

from __future__ import annotations

from enum import Enum


class ControlMode(Enum):
  """What the control loop is currently doing."""
  NORMAL  = "normal"    # consuming actions, tracking the trajectory
  BRAKING = "braking"   # coast-to-stop segment in flight
  BRAKED  = "braked"    # coast-down finished; holding position
  ESTOP   = "estop"     # latched freeze; no motion commanded


class InvalidTransition(RuntimeError):
  """A mode change that is not allowed now (releasing an arm that still coasts)."""
