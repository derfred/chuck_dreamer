# Rust control core

The control thread of `src/chuck_dreamer/runtime/`: everything that runs
between a policy's setpoint and the servos.

- `core/`: the control loop, trajectory planner, mode machine, tip FK, safety
  limiters, servo bus. No Python.
- `daemon/`: `chuckd`, the same control loop as a process of its own, with the
  cameras and the leader arm. See below.
- `py/`: the `chuck_rt` extension module (PyO3), conversions only. Its Python
  signatures are in `py/chuck_rt.pyi`.

Config, policies, sensors, perception and telemetry sinks stay in Python and
reach the loop through `runtime/control_loop.py`, `control_channel.py`,
`telemetry.py`, `workspace.py` and `feetech_backend.py`.

A backend can be written in Python: any object with the methods of
`runtime/backend.py:RobotBackend`. The control thread then takes the GIL twice
per tick, to read and to write. The rest of the tick never needs it.

```bash
uv sync                        # in the repo root; rebuilds after Rust changes
uv run pytest tests/runtime

cd rust
export PYO3_PYTHON=$PWD/../.venv/bin/python   # the bindings need Python 3.12
cargo test
cargo clippy --all-targets -- -D warnings
```

`tests/runtime/golden/control_loop.npz` holds runs recorded from the Python
loop this replaced. `test_runtime_golden.py` replays them.

## The daemon

`chuckd` owns the arm. A policy is a client on its Unix socket, on the same
machine, and can crash, stall or be restarted without the arm noticing more
than a missing setpoint.

```bash
cargo build --release -p chuckd      # on Linux needs libclang (apt: libclang-dev)

python main.py -g rig=mine -g safety=my_box daemon --backend feetech
python main.py run --connect --policy figure_eight     # in another terminal
python main.py arm status            # or: estop, release, end

python main.py run --backend mujoco --daemon           # both, for one run
```

| Runs in    | What                                                                    |
|------------|-------------------------------------------------------------------------|
| `chuckd`   | control loop, safety limits, servo bus, webcams (Linux), leader arm, status endpoint |
| policy     | policy, perception, any sensor of your own, fake and scripted leaders   |
| `daemon`   | a backend in Python (MuJoCo, `sim`) with the sensors and viewer that need it; not for a physical arm |
| recorder   | one process per recorded run; pulls from `chuckd`, so it outlives the policy |

What holds:

- One client is in control. Anybody may observe or e-stop.
- When the client in control ends its session or its connection breaks, the arm
  brakes and holds. When it only stops sending, the arm finishes its last
  segment and holds.
- An e-stop stays until `arm release`, across policies. The client in control
  cannot release it, and no new one gets control before.
- Limits come from the daemon's config. Those of `run --connect` are ignored.
- Started on an arm that is already holding, the daemon takes over without
  switching the torque off. Killed or crashed, it leaves the torque on. Asked to
  end, it lets the arm go limp unless the backend has
  `disable_torque_on_disconnect: false`.
- It does not calibrate. It reads lerobot's calibration file and refuses an arm
  whose servos disagree with it.

A client needs `chuck_dreamer.runtime.daemon.Client`; the module's docstring
shows the loop. The protocol is in `daemon/src/wire.rs` and `server.rs`.
