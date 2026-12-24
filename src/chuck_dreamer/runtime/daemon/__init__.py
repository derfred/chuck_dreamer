"""Running the arm in ``chuckd``, a process of its own.

``chuckd`` (``rust/daemon``) owns the arm, its safety limits, the cameras and
the leader arm. A policy process connects to its Unix socket, takes control,
observes and acts. When that process dies or stalls the arm brakes and holds.

- :mod:`.wire`, :mod:`.client`: the protocol, and what any client needs.
- :mod:`.config`: what the daemon is started with, from the composed config.
- :mod:`.launch`: starts the daemon; also hosts a backend written in Python
  (:mod:`.provider`), such as MuJoCo.
- :mod:`.remote`: the runtime's policy side against a daemon.
- :mod:`.recorder`: writes a session's recording, in a process of its own.
"""

from .client import Client, DaemonError, Observation, default_socket

__all__ = ["Client", "DaemonError", "Observation", "default_socket"]
