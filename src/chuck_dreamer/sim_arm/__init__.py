"""An SO-101 on a simulated serial port, for ``chuckd`` to drive like a real one.

    python -m chuck_dreamer.sim_arm --port /tmp/so101 --calibration /tmp/so101.json

It speaks the servos' own protocol, so everything from the daemon's servo driver
on up runs as it does with the real arm. The arm itself is ideal: no gravity, no
load.
"""
