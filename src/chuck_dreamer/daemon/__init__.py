"""Client of ``chuckd``, the daemon that owns the arm (``rust/daemon``).

    from chuck_dreamer.daemon import Daemon

    with Daemon("/tmp/chuckd.sock") as daemon:
      with daemon.session("my_policy", rate_hz=10) as arm:
        for obs in arm.steps():
          arm.act(obs, policy(obs["joints"]))
"""

from .client import ActResult, Arm, Daemon, Observation
from .protocol import DaemonError, SessionEnded

__all__ = ["ActResult", "Arm", "Daemon", "DaemonError", "Observation", "SessionEnded"]
