"""Swing every joint gently around the rest pose, until Ctrl-C."""

from chuck_dreamer.policies import SineSweep, run

run(SineSweep(amplitude=0.3, freq_hz=0.25))      # rad; or a value per joint
