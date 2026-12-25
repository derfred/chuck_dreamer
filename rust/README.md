# The runtime daemon

`chuckd` owns the arm and its control loop. A policy is a Python process that
connects to it, and can crash, stall or be restarted while the arm holds.

- `core/`: the control loop, trajectory planner, mode machine, forward
  kinematics and safety limiters. Knows nothing about clients.
- `daemon/`: `chuckd`: config, sessions and the protocol.

It is being built up next to the in-process runtime of
`src/chuck_dreamer/runtime/`, which it will replace. So far it drives only a
fake arm, which lands on every command. It takes joint targets, offers the
modalities `joints` and `tip/arm`, and drops what policies log.
[FUNCTIONALITY.md](FUNCTIONALITY.md) lists what there is to port, how far it is,
and which end-to-end tests cover it.

```bash
cargo run --manifest-path rust/Cargo.toml -- configs/daemon/fake.toml

cd rust && cargo test && cargo clippy --all-targets -- -D warnings
uv run pytest tests/daemon -m "not e2e"   # the Python client against a real chuckd
uv run pytest tests/daemon/e2e            # daemon and policies together, about 2 min
```

An end-to-end test starts `chuckd` and one or more policies as processes of
their own, and judges by what an onlooker saw the arm do
(`tests/daemon/e2e/harness.py`). `CHUCKD=/path/to/chuckd` tests a binary built
elsewhere.

The client is `chuck_dreamer.daemon`, the messages are in
`daemon/src/protocol.rs`.

## What holds

- Only a session moves the arm, and one client has it at a time. Anybody may
  observe, pause, resume and stop.
- Speed limits, workspace box and timeouts come from a safety profile in the
  daemon's config. A policy picks one by name when it starts a session.
- Every action names the observation it was computed from. If that is too old,
  or from before a pause, the action is refused.

| Event | Arm | Session |
|---|---|---|
| No action for `policy_timeout_s`, counted from the first | brakes, holds | goes on with the next action |
| Pause | brakes, holds | goes on after `resume` |
| Connection lost, or silent for `idle_timeout_s` | brakes, holds | ended |
| E-stop, tip outside the box, control loop failure | freezes | ended |

An e-stop is released by its number. The arm then still holds until the next
session starts. After a control loop failure only a restart helps.
