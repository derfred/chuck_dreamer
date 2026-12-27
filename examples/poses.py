"""Visit poses one after the other, and return. They are in a JSON file, joints in
rad, such as one that scripts/lab/probe_box.py writes:

    python examples/poses.py bench_box_walls.json --safety careful
"""

import json
from pathlib import Path

from chuck_dreamer.policies import PoseSequence, arguments, run

parser = arguments(__doc__)
parser.add_argument("file", type=Path)
parser.add_argument("--move", type=float, default=6.0, metavar="S", help="time to go from one to the next")
parser.add_argument("--hold", type=float, default=3.0, metavar="S", help="time to stay")
args = parser.parse_args()

run(PoseSequence(json.loads(args.file.read_text()), move_s=args.move, hold_s=args.hold, relative=False), args=args)
