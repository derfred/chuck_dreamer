# The runtime daemon

`chuckd` owns the arm and its control loop. A policy is a Python process that
connects to it, and can crash, stall or be restarted while the arm holds.

- `core/`: the control loop, trajectory planner, mode machine, forward
  kinematics and safety limiters. Knows nothing about clients.
- `daemon/`: `chuckd`: config, sessions and the protocol.
- `webcam/`: webcams on macOS.
- `realtime/`: has the control loop wake up in time on macOS, which otherwise puts
  off timers by up to 160 ms.

The last two have `unsafe` code, which the others forbid: what they call in macOS
cannot be called without.

What runs in the policy's process is in `src/chuck_dreamer/policies/`: policies,
leaders and perception modules. [FUNCTIONALITY.md](FUNCTIONALITY.md) lists what
there is, on which side, and which end-to-end tests cover it.

```bash
cargo run --manifest-path rust/Cargo.toml -- configs/daemon/fake.toml

cd rust && cargo test && cargo clippy --all-targets -- -D warnings
uv run pytest tests/daemon -m "not e2e"   # the Python client against a real chuckd
uv run pytest tests/daemon/e2e            # daemon and policies together, about 6 min
```

An end-to-end test starts `chuckd` and one or more policies as processes of
their own, and judges by what an onlooker saw the arm do
(`tests/daemon/e2e/harness.py`). `CHUCKD=/path/to/chuckd` tests a binary built
elsewhere.

Most of them run twice: with the fake arm, and with simulated servos at the end
of a serial line. `-k servos` runs only the latter, `-k "not servos"` all the rest.

The client is `chuck_dreamer.daemon`, the messages are in
`daemon/src/protocol.rs`.

## At the bench

```bash
uv run python -m chuck_dreamer.daemon status      # also: info, pause, resume, end, reload
uv run python -m chuck_dreamer.daemon stop hand in the way
uv run python -m chuck_dreamer.daemon release 3   # the number is in the status
uv run python -m chuck_dreamer.daemon limp        # THE ARM DROPS: support it
uv run python -m chuck_dreamer.daemon hold
uv run python -m chuck_dreamer.daemon rest 3      # THE ARM MOVES; also: home. The number of the e-stop, if any
```

`$CHUCKD_SOCKET` or `--socket` says where the daemon is. A limp arm has no
torque and can be moved by hand; the box does not stop it. No session starts
until it holds again. This is also the way to bring back an arm that is e-stopped
outside its box: `limp` with the number of the e-stop, move it, `hold`.

`rest` sends the arm to `arm.rest`, a safe pose in which it can go limp without
support. `home` sends it to `arm.home`, where an experiment starts, usually in
the box. Without `arm.home` in the config, home is the rest pose. This works in
any state: it ends a session, clears the e-stop that is named, and has a limp
arm hold first. **The box does not count on the way**, and the arm does not know
what it might run into: watch it. It is slow (`safety.return_velocity`, 0.2
rad/s), and `stop`, `hold` and `pause` stop it.

`reload` has the daemon read its config file again: safety profiles, timeouts and
the recording directory. All of it takes effect or, if there is a mistake or a
change that needs a restart, nothing. A policy has to be paused for it, and goes
on with the new limits after `resume`. An arm that is e-stopped because its box
was wrong can be freed that way: correct the box, `reload`, `release`.

`scripts/lab/probe_box.py record` finds the box: touch the hazards with the limp
arm, and it prints the table for the config. It also writes poses to try the box
with, for `examples/poses.py`.

## Running a policy

```python
from chuck_dreamer.policies import FigureEight, run

run(FigureEight(width_m=0.1), rate_hz=20, safety="careful")
```

A policy is run by a script like this one, configured in code. `examples/` has more:

```bash
uv run python examples/figure_eight.py
uv run python examples/go_to_pose.py 0 -0.6 0.6 1.2 0 0.3 --duration 10 --no-log
```

- Every script has the options `--socket`, `--token-file`, `--images`, `--safety`,
  `--camera`, `--rate`, `--duration` and `--no-log`, which win over what it gives
  `run`, and those of the survey below. For options of its own it adds them to
  `arguments()`, as `examples/go_to_pose.py` does. Without `--socket` or
  `$CHUCKD_SOCKET` the daemon is the one on this computer.
- A policy is a class with `reset(q)` and `act(obs) -> Action`
  (`src/chuck_dreamer/policy.py`).
- One that sends the tip's position instead of joints says so with an attribute
  `action_space`, as in the table below.
- An attribute `requires` names what it needs beyond joints and tip: a modality of
  the daemon, `image` for the only or the chosen camera, or what a module in
  `run(..., perception=[...])` makes; `a|b` for the first of these there is. While
  something required is missing, the policy is not asked and the arm holds.
  `prefers` names what it takes if there is one, and goes on without.
- A `Survey` lets the script choose from what the daemon offers before it makes
  the policy, and decide itself what to do when something is not there:

  ```python
  with Survey() as survey:
    wrist = survey.prefer("camera/wrist")                    # None if there is none
    front = survey.require("camera/front")                   # or it raises Unsupported
    space = survey.prefer_action_space("cartesian/table", "cartesian/arm") or "joints"
    if survey.profile.workspace is None:
      raise Unsupported(f"not without a box, and {survey.profile.name} has none")
    survey.run(Grasp(camera=wrist or front, action_space=space))
  ```

  Each `prefer...` (`prefer`, `prefer_action_space`, `prefer_profile`) gives the
  first of its arguments there is, or None; each `require...` the same, or raises
  `Unsupported` with the reason, which in `with` ends the script with it.
  `survey.why_not(name)` says why something is not there, `survey.robot` is all the
  daemon offers: `arm` (joints, limits, home, rest), `modalities` (shape, unit,
  frame, rate, and `trouble` if there is none at the moment), `cameras`,
  `action_spaces` and `profiles`. `use_perception`, `use_leader` and `use_camera`
  say where modalities come from. What is required, the policy is never asked
  without; what is preferred, it is given when there is one.
  The command line has the last word: `--without` hides a modality, `--action-space`,
  `--safety` and `--camera` replace what the script asks for, `--require` and
  `--prefer` add to it, and `--dry-run` says what would be asked of the daemon, and
  moves nothing. A policy may refuse a profile, but cannot choose one: that is for
  the script and `--safety`. `python -m chuck_dreamer.daemon info` shows what the
  daemon offers.
- The recording has the script and its command line, and what
  `run(..., metadata={"checkpoint": ...})` or `survey.run` adds.
- In `act`, `obs.log(cost=1.2, plan=points, phase="approach")` records numbers,
  arrays and strings as `metrics/<name>`, at the time of the observation. They are
  sent after the action, and what cannot be sent costs a warning, not the run.
- Messages through Python's `logging`, from INFO up, are recorded as `policy/log`,
  and so is the error that a policy ends with.

## From another computer

```toml
[server]
listen = "0.0.0.0:7447"
token_file = "policy_token"    # at least 16 letters and digits: openssl rand -hex 16
```

```bash
uv run python examples/sine_sweep.py --socket tcp://robot:7447 --token-file policy_token
CHUCKD_TOKEN=... uv run python -m chuck_dreamer.daemon --socket tcp://robot:7447 status
```

- The protocol is the same as on the socket, and so is what a client may do. The
  token stands for the permissions of the socket's file.
- **The connection is not encrypted**: whoever can listen in has the token. Use a
  network you trust, a VPN, or leave `listen` out and forward the socket:
  `ssh -L /tmp/chuckd.sock:/tmp/chuckd.sock robot`.
- Images come as JPEG, as the camera made it if it did. `--images raw` (or
  `Daemon(..., images="raw")`) has them exact, at ten times the size or more.
- An observation and its action each take one round trip, and
  `max_observation_age_s` includes the way there and back.
- When the network fails, the arm brakes after `policy_timeout_s`, and after
  `idle_timeout_s` another policy can have it. A policy does not reconnect.

## What an action says

A policy picks an action space when it starts a session:

| `action_space` | `arm.act(obs, ...)` |
|---|---|
| `joints` | `q`, rad |
| `cartesian/arm` | `pos`, m, and `jaw`, rad; maybe `quat`, `[w, x, y, z]`. Arm coordinates |
| `cartesian/table` | The same in table coordinates, if `arm.table` in the config says where the table is |

- `tip/arm` and `tip_quat/arm` are the modalities to go with them, and the same
  with `/table`. The orientation is that of `gripper_frame_link` in the URDF.
- Five joints cannot have the tip anywhere in any orientation. The position comes
  first; then the gripper turns towards `quat` as far as it can. Without `quat`
  the arm keeps near its rest pose.
- A point out of reach has the arm go to the nearest one it finds. `ik_error_m`
  and `ik_error_rad` in the result say how far off that is.
- Between two actions the arm goes straight in the joints, not on the table.

## Arms

| `arm.driver` | |
|---|---|
| `fake` | Lands on every command. `configs/daemon/fake.toml` |
| `feetech` | The servos of an SO-101 on a serial port. Copy `configs/daemon/so101.toml` and set port, calibration file, rest pose and box |

The servo driver needs lerobot's calibration file and refuses an arm whose
servos do not match it. **It has not been run on a real arm yet.** To try it
without one:

```bash
uv run python -m chuck_dreamer.sim_arm --port /tmp/so101 --calibration /tmp/so101.json
# and in the config: port = "/tmp/so101", calibration = "/tmp/so101.json"
```

- On start the arm holds the pose it is in. Servos that are not set up yet let
  go for a moment first; those that are holding already never do.
- On an orderly exit the arm goes limp, unless `limp_on_exit = false`. If the
  daemon crashes or its control loop fails, the servos hold.
- Single bad answers only cost a measurement (`BUS_ERROR`). After
  `stale_after_s` without a position it is `STALE_Q`, and the arm stops. After
  `lost_after_s` the control loop fails: there is no reconnecting, since servos
  that were without power have lost their torque and settings.

## As a service

A fessel release also publishes `chuckd` as a Debian package, with the same
version, for arm64 and amd64 (Ubuntu 22.04, Debian 12 and later). Once the
computer at the arm has fessel's apt repository
(`src/fessel/pi/deploy/apt/README.md`):

```bash
sudo apt install chuckd
sudoedit /etc/chuckd/chuckd.toml             # port, calibration, rest pose, box
sudo systemctl enable --now chuckd@$USER
journalctl -fu chuckd@$USER
```

- It runs as that user, who is the only one who can connect to its socket, and
  need not be in the groups `dialout` and `video`. Recordings go to
  `/var/lib/chuckd`.
- Installing and upgrading neither starts nor restarts it, since the arm goes limp
  when it ends. After an upgrade, support the arm or send it to `rest`, then
  `sudo systemctl restart chuckd@$USER`. **Removing the package stops it, and the
  arm drops.**
- After a crash, or while the arm or a camera is missing, it is started again every
  5 s. An arm that was moving holds where it was.
- `chuckd --version`, `GET /healthz` and `python -m chuck_dreamer.daemon --json info` say
  which version runs. One built by hand says `dev`.
- `deploy/dpkg/build-dpkg.sh` builds the package for the computer it runs on.

## In MuJoCo

```bash
uv sync                                        # once
cargo run --release --manifest-path rust/Cargo.toml -- configs/daemon/mujoco.toml
uv run python examples/figure_eight.py
```

With `driver = "mujoco"` for the arm, and for a camera if there is to be one, the
daemon starts the simulation itself, and ends it when it ends. `[arm.mujoco]` says
which Python has the project installed, and optionally the scene's `seed`, a
`viewer`, and `options` of the project's own config. If the simulation ends early,
such as by closing its window, the arm is lost, and `chuckd` has to be restarted.

The simulation is a process with six servos on a serial port and a camera. The
daemon drives it with the same code as the real arm, and policies cannot tell the
difference. `python main.py simulate` runs it alone, for a daemon whose config has
the drivers `feetech` and `socket`. The
arm has weight: it sags a little, falls when it goes limp, and pushes objects.
Everything stands still until the daemon first gives the servos torque.

Joint angles are those of the real arm and its URDF. The training scenes have the
model's own: lift and elbow a quarter turn off, pan the other way round. So a
policy trained on their `joints` does not fit here, nor on the real arm. Table
coordinates are the scene's world coordinates.

## The leader arm

A table `[leader]` with `port` and `calibration` (lerobot's file of the leader)
is offered as the modality `leader`: joint positions, rad, with the gripper's
range mapped onto that of the arm. The leader goes limp and stays so.
`python examples/follow_leader.py` follows it.

At the start, and after the leader was lost, the arm goes to where the leader is
at the speed of the safety profile. A pose older than `stale_after_s` (0.2 s) is
not given to policies, so the arm stops when the leader is unplugged. It is
opened again until it is back.

A real leader is always the daemon's. For trying things out, a script can bring a
scripted one: `run(..., leader=ScriptedLeaderReader(...))`.

## Cameras

A table `[cameras.x]` in the config is offered as the modality `camera/x`: RGB
images, `(height, width, 3)`, uint8. A policy names those it wants when it starts
a session, and gets the latest image of each with every observation.

| `driver` | `device` |
|---|---|
| `v4l2` | A USB camera on Linux, such as `/dev/v4l/by-id/...`. **Not yet run with a real one.** Building it needs libclang |
| `avfoundation` | A webcam on macOS: its name or ID, from `chuckd --cameras`. **Not yet run with a real one** |
| `socket` | The Unix socket of a program that has the images, such as a simulation: `chuck_dreamer.sim_camera` |

```bash
uv run python -m chuck_dreamer.sim_camera --device /tmp/camera --size 640x480
# and in the config, under [cameras.front]: driver = "socket", device = "/tmp/camera"
```

- On macOS, start `chuckd` from a terminal the first time: macOS then asks whether
  the terminal may use the camera, and `chuckd` waits up to a minute for the answer.
  A name has to be unique; of two cameras of the same model, take the IDs. macOS
  decodes the images, so recordings and remote policies get a JPEG that the daemon
  has made, not the camera's own.
- The daemon starts only when every camera delivers images of the configured
  size, and does not touch the arm before.
- The age of an image counts from when it was taken.
- When the last image is older than `stale_after_s`, observations have the camera
  in `missing` instead, and no session that wants it starts. The arm does not
  stop for that: the policy decides. The daemon keeps trying to open the camera,
  and `status` says what is wrong.

## The operator's page

With `[http]` in the config, `http://<the daemon's computer>:8081/` shows what the
arm is doing and what to do next: its state and the reason for a stop, joints
and servos, the tip in its box, the cameras, and what happened last. Everything
else is in the recordings.

| Button | |
|---|---|
| STOP | An e-stop, at once |
| Pause, Resume | The running policy |
| Release e-stop | The arm goes on holding. Not while the tip is outside the box |
| Return home, Return to rest | THE ARM MOVES, in any state, box or not. Asks first |
| Go limp | THE ARM DROPS. Asks first |
| Hold here | Has a limp arm hold, and stops one on its way to a pose |

**There is no login.** Whoever can reach the port can move the arm. Other web
pages in the operator's browser cannot. STOP needs the network, the daemon and
the browser to work: it does not replace the switch of the power supply, and the
page says so when it has lost the daemon.

The daemon ends when it cannot start, with a missing camera for instance. There
is no page then: the reason is in its log.

## Status and buttons for fessel

```toml
[http]
listen = "0.0.0.0:8081"
token_file = "http_token"    # at least 16 letters and digits; without it, no buttons for fessel
```

This is what fessel's supervisor asks of the computer at the arm: `GET /state` and
`GET /healthz` for everybody, and `POST /control/pause`, `/control/stop` and
`/control/resume` with `Authorization: Bearer <token>`.

fessel's Pi also shows the cameras in fessel's web UI. It reads
`GET /ui/camera/<name>/stream`, the stream the operator's page shows too: every
image of the camera as it comes, as MJPEG (`multipart/x-mixed-replace`). It
ends once the camera has no image younger than its `stale_after_s`, and is
`503` while there is none; the Pi then asks again. At most 8 streams are open
at once, so that the page always gets an answer.

- `stop` is an e-stop. None of these releases one: that takes the operator's page,
  or `python -m chuck_dreamer.daemon release`.
- `resume` ends a pause of the running session, else it is `409`.
- Between sessions the state is `paused`. A pause then does not keep the next
  session from starting.
- The connection is not encrypted. Keep it to a network you trust.

## Recordings

A session that asks for it is recorded to one Rerun file in `recording.dir`:

```python
daemon.session("my_policy", rate_hz=10, recording={"prefix": "lift", "metadata": {"task": "cube"}})
# lift-episode-20261225-201500.rrd
```

| Entity | |
|---|---|
| `control/...`, `world/ee_tip` | Every tick: measured and commanded joints, target, tip, mode, timing, servo health |
| `events` | What happened: mode changes, e-stops, faults, refused actions |
| `obs/...`, `camera/...` | What the policy was given. An image is kept as the camera sent it, and only once |
| `policy/...` | Its actions, and how old the observation was each time |
| `metrics/...` | What it passed to `arm.log` |
| `metadata/...` | The daemon's config, the session, and what the policy gave |

It goes on until the arm is at rest, also when the policy crashes or the daemon
is told to end.

## What holds

- Only a session moves the arm, and one client has it at a time. Anybody may
  observe, pause, resume and stop.
- Speed limits, workspace box and timeouts come from a safety profile in the
  daemon's config. A policy picks one by name when it starts a session.
- Every action names the observation it was computed from. If that is too old,
  or from before a pause, the action is refused.

- The tip at `arm.rest` has to be inside the box, or the daemon does not start.
  For a rest pose elsewhere, `funnel_m` adds a corridor between the two.
  `arm.home` has to be in the box or that corridor.

| Event | Arm | Session |
|---|---|---|
| No action for `policy_timeout_s`, counted from the first | brakes, holds | goes on with the next action |
| Pause | brakes, holds | goes on after `resume` |
| Connection lost, or silent for `idle_timeout_s` | brakes, holds | ended |
| Sent `home` or to `rest` | brakes, then goes there slowly, box or not | ended |
| E-stop, tip outside the box, control loop failure | freezes; a limp one holds again | ended |

An e-stop is released by its number. The arm then still holds until the next
session starts. After a control loop failure only a restart helps.
