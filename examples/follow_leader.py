"""Follow the daemon's leader arm until Ctrl-C."""

from chuck_dreamer.policies import ManualPolicy, run

run(ManualPolicy(), name="teleop", rate_hz=25)
