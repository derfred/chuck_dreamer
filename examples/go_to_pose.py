"""Go to a pose, slowly, and stay there until Ctrl-C:

    python examples/go_to_pose.py 0 -0.6 0.6 1.2 0 0.3
"""

from chuck_dreamer.policies import GoToPose, arguments, run

parser = arguments(__doc__)
parser.add_argument("pose", type=float, nargs=6, metavar="RAD", help="pan, lift, elbow, wrist, roll and jaw")
args = parser.parse_args()

run(GoToPose(args.pose, duration_s=3.0), args=args)
