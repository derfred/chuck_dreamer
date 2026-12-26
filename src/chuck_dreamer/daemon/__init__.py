"""Client of ``chuckd``, the daemon that owns the arm (``rust/daemon``).

    from chuck_dreamer.daemon import Daemon

    with Daemon("/tmp/chuckd.sock") as daemon:
      with daemon.session("my_policy", rate_hz=10) as arm:
        for obs in arm.steps():
          arm.act(obs, policy(obs["joints"]))
"""

from .client import ActResult, Arm, Daemon, Observation
from .protocol import DaemonError, SessionEnded
from .robot import ArmInfo, Box, Modality, Profile, Robot

__all__ = [
  "ActResult", "Arm", "ArmInfo", "Box", "Daemon", "DaemonError", "Modality", "Observation", "Profile", "Robot", "SessionEnded",
]
