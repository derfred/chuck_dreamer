"""Follow the daemon's leader arm until Ctrl-C."""

from chuck_dreamer.policies import ManualPolicy, run

# With the leader on this computer instead: leader=LerobotLeaderReader(port="/dev/ttyACM1")
run(ManualPolicy(), name="teleop", rate_hz=25)
