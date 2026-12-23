# Rust control core

The control thread of `src/chuck_dreamer/runtime/`: everything that runs
between a policy's setpoint and the servos.

- `core/`: the control loop, trajectory planner, mode machine, tip FK, safety
  limiters, servo bus. No Python.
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
