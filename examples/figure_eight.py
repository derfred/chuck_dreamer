"""Draw a figure eight with the tip, around where it is, until Ctrl-C."""

from chuck_dreamer.policies import FigureEight, run

run(FigureEight(width_m=0.12, height_m=0.06, period_s=4.0, plane="yz"), rate_hz=20)
