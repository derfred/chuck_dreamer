# Chuck Dreamer

## Installation

Requires Python 3.12+. Uses [uv](https://github.com/astral-sh/uv) for package management.

```bash
uv sync
```

## Usage

```bash
python main.py [-p PROFILE] [-g GROUP=VARIANT ...] [-c FILE ...] [--config-dir DIR ...] [--verbose] COMMAND [OPTIONS]
```

## Configuration

The config is composed from layers. Each layer merges on top of the ones before it:

1. **Base** (`configs/base/*.yaml`): every key with its repo default, split by topic (`model`, `training`, `runtime`, ...). This is the schema. A key that does not exist here is an error in every later layer, so a typo fails loudly instead of being ignored.
2. **Groups** (`configs/<group>/<variant>.yaml`): interchangeable variants of one topic, mounted at a fixed place in the tree (`_group.yaml` says where). Pick one per group with `-g group=variant`:

   | group        | mounts at                        | variants                                  |
   |--------------|----------------------------------|-------------------------------------------|
   | `machine`    | top level                        | `h200`                                    |
   | `rig`        | `runtime.rig`                    | `example` (home pose, serial ports)       |
   | `backend`    | `runtime.backend`                | `fake`, `sim`, `mujoco`, `feetech`        |
   | `safety`     | `runtime.control_loop.safety`    | `example_box`, `unboxed`                  |
   | `perception` | `runtime`                        | `webcam`, `sim_camera`, `sim_camera_ee`   |

   A variant can build on another one in the same group (`defaults: [sim_camera]`) and can declare `requires: {backend: mujoco}`. If two groups set the same key, that is an error unless the later one lists the key under `override:`.
3. **Profile** (`-p NAME`, from `profiles/NAME.yaml`): a named setup that spans topics. It chooses group variants in its `defaults:` list (`- backend: fake`), can inherit from other profiles (`- other_profile`), and can override any key.
4. **Files** (`-c FILE`, repeatable): ad-hoc overlays of the whole tree. They can also have a `defaults:` list.
5. **Command line**: command options such as `--policy` and `--backend`, then `-o key=value`.

Group choices are resolved before anything is merged. A `-g` on the command line beats the profile's choice, which beats the group default. `--backend X` is shorthand for `-g backend=X` when the variant exists.

Personal variants and profiles live outside the repo. Add their directory with `--config-dir DIR` (repeatable) or `CHUCK_CONFIG_PATH=dir1:dir2`. These directories are searched before `configs/`, so a file there with the same name shadows the repo's file. Use the same layout: `DIR/safety/my_box.yaml`, `DIR/profiles/bench.yaml`. A group that exists only in your directory needs a `_group.yaml`.

```bash
python main.py --config-dir ~/chuck -p bench -g safety=my_box run
python main.py -p webcam_smoke run      # webcam + fake arm, no hardware needed
python main.py -g machine=h200 train    # big-GPU training settings
```

Inspecting the result:

```bash
python main.py config groups                         # groups, variants, profiles
python main.py -p bench config show runtime.control_loop.safety
python main.py -p bench config show runtime.control_loop.safety --explain   # which file set each key
python main.py config rebuild run.rrd                # the command line that reproduces a recording/checkpoint
```

Every composed config records its own recipe under `composition`: profile, files, group choices, overrides, and git commit. Recordings and checkpoints embed it, and `config rebuild` reads it back.

Some details:

- `runtime.sensors` and `runtime.perception` are **named maps** (`sensors: {front: {target: ..., ...}}`), so different layers can add, replace (by giving a new `target`), or remove (`front: null`) entries. Entries run in `order`, then in definition order.
- Changing the `target` of `runtime.backend`, `runtime.policy`, or `runtime.leader` discards the old `params`. Params the new target does not take are an error.
- A physical arm (`backend: feetech`) will not start without a workspace box. Choose a safety variant with a box, or use `-g safety=unboxed` to run without one on purpose.
- The machine-specific settings (home pose, serial ports, calibration id) belong to a `rig` variant in your own config dir. See `configs/rig/example.yaml`. The ports can also come from `CHUCK_FOLLOWER_PORT`/`CHUCK_LEADER_PORT`.

## How to get started

The basic approach of this project is to train a world model based on simulation data to learn the basic pushing dynamics and then augment it with real-world data. For this purpose the project implements a customizable simulation environment.

Get a feel for the environment and the data collection process by running:
```
mjpython main.py show-scene   # on macos
python main.py show-scene     # on linux
```

This will show you a window with a simulated scene. By default it uses a very simple heuristic policy that moves the end-effector after pressing "space". There are many customization options that you can find in `src/chuck_dreamer/sim/scene_generator.py`.

The next step is to generate a dataset of simulated trajectories. This will use the heuristic policy to generate many trajectories and save them to disk. Run:

```
python main.py generate-scenes --episodes 100 --output data/scenes
```

Many of these trajectories will not be interesting, because the default heuristic policy is very simple. To select interesting trajectories both in positive and negative sense, you can use the `notebooks/sample_episodes.ipynb` notebook.

At the end of the notebook you are given a list of train and eval episodes. You should move them to the `data/train` and `data/eval` folders, respectively.

### Adding real-world data

Adding real-world data requires several data augmentation steps to add data that the simulation provides, in particular:
- Object position in the image (object_uv)
- Object position in the world (object_xy)
- Segmentation masks (segmentation_*)

The details of the data-format can be found in the EpisodeWriter class in `src/chuck_dreamer/sim/episode_writer.py`. We provide about 500 episodes of real-world data on [HuggingFace](https://huggingface.co/chorfiyoussef). In particular the following datasets are relevant (the numbers after the # in the project specific selector syntax, and they skip the calibration episodes at the beginning of the dataset):
```
chorfiyoussef/task1_2005_3_20260520_195038#11-9999
chorfiyoussef/task1_2005_2_20260520_191951#11-9999
chorfiyoussef/task1_2005_1_20260520_181642#11-9999
chorfiyoussef/task_2_1805_3#8-9999
chorfiyoussef/task_2_1805_2#8-9999
chorfiyoussef/task_2_1805_1#8-9999
chorfiyoussef/task_1_1805_6#8-9999
chorfiyoussef/task_1_1805_5#8-9999
chorfiyoussef/task_1_1805_4#8-9999
chorfiyoussef/task_1_1805_3#8-9999
chorfiyoussef/task_1_1805_2#8-9999
```

For these datasets the calibration data has already been extracted and saved in the `calibration_cache` folder in this repository. If you want to recreate them yourself, delete the dataset specific folder in `calibration_cache` and run:
```
python main.py import-lerobot <DATASET_SELECTOR> --doctor
```

Without going into excessive detail, the augmentation of the real-world data relies on 3D reconstruction of the object from the scenes and extracting 3d pose and segmentation masks. The above command will provide you with further commands for the individual steps, many of which require manual data annotation.

When a dataset is ready for training, you can use the `import-lerobot` command to convert it to the same format as the simulated data. For example:
```
python main.py import-lerobot chorfiyoussef/task_2_1805_1#8-9999 --output data/real --tag real
```

The use of the `--tag real` option add a "real" tag to the resulting episodes, they significance of which will become clear in the next section.

### Modelling & Training

This codebase implements a fairly standard Dreamer v1 style world model [https://arxiv.org/abs/1912.01603](https://arxiv.org/abs/1912.01603). There are options to augment the visual reconstruction loss with additional data. In our experiments we used:
* Image reconstruction loss (image)
* Focus Masked based loss boosting based on the segmentation masks of the object
* Auxiliary loss on the predicted object position in the image (object_xy)

Affordances exist to use multi-modal inputs, but they were not systematically investigated in this project. The additional data modalities that are available are:
* Object position in the image (object_uv)
* Object position in the world (object_xy)
* End-effector position in world coordinates (ee_xy)
* Joint positions (joints)

These can be combined using the `-o env.obs_mode='["image", "object_uv", ...]` option on the train command. Which we will now explore in more detail:

```
python main.py train -o ..overrides... -c ..configfile...
```

All training options are documented in the default config files under `configs/base/` (see the Configuration section below). For the next section we will focus on the data-mixing options, which are relevant for the purposes of augmenting the simulated data with real-world data. The relevant incantations are:

```
python main.py train -o 'training.data.protected_tags=["real"]' -o training.data.tag_weights.real=2.0
```

This will instruct the replay buffer to sample real-world episodes with twice the probability of simulated episodes. The `protected_tags` option ensures that all episodes with the "real" tag are not evicted from the replay buffer. The significance of this is that during training new simulated episodes are generated and added to the replay buffer, as we can cheaply generate these on the fly. For real-world episodes this is not the case.

Finally the trainer provides some options for scaling the training process. For this purpose the `machine` config group has an `h200` variant (`python main.py -g machine=h200 train ...`) with optimized settings for training on an NVIDIA H200 GPU. We provide our highest performing checkpoint here: (final.safetensors)[final.safetensors].

### Evaluation

The codebase provides Trackio and Weights & Biases integration for tracking an ongoing training run. For more detailed evaluation of a checkpoint we provide the `eval` command, which can be used as follows:

```
python main.py eval --all --checkpoint PATH_TO_CHECKPOINT -o hardware.device=mlx # override the device to eval a CUDA checkpoint on a mac for example
```

This command will execute the template notebooks in `src/chuck_dreamer/evals` on the provided checkpoint. It will also provide rerun compatible versions to inspect the reconstructions of the world model on the eval episodes. The evaluations focus on the following aspects:
* Reconstruction quality of the prior and posterior world model
* Open-loop rollout quality of the prior world model compared to the zero-dynamics baseline
* Quality of the learned reward model
* Informativeness of the learned latent space with respect to the dynamic variables of the system (object position, end-effector position, etc.) using linear probes.

### Inference

The inference topic is last because it is the least developed aspect of this project. The first step is to calibrate the camera and robot for the particular setup. Using the `python main.py annotate-live --output my_local_calibration.yaml` command you will be guided through process of calibrating the extrinsics of the camera and position of the robot arm relative to the world frame.

Given this calibration, you can then come to the main event:
```
python main.py run --checkpoint PATH_TO_CHECKPOINT --port /dev/tty.YOUR_SO101_PORT --policy cem # or dreamer if you extend the trainer
```

The `run` command will show a window with the live camera feed and provide basic control over the robot.

#### Client-server mode (persistent runtime)

Starting a one-shot `run` pays the full boot cost every time (interpreter + heavy
imports, servo connect/calibration, camera open, model load) and drops the arm's
torque when the process exits. In client-server mode the plant boots once and
stays up:

```
# terminal 1 — boots the backend, control loop, sensors and recording once,
# then listens on a unix socket (0600) until Ctrl-C:
python main.py serve --backend feetech -o runtime.backend.params.port=/dev/tty.YOUR_SO101_PORT ...

# terminal 2 — runs the policy in ITS OWN process and streams actions to the server:
python main.py run --remote runtime_logs/runtime.sock --policy sine_sweep --duration 30
```

Each `run --remote` is one *session*: the server runs a policy loop on the
connection, records one episode per session (naming fields `{policy}` etc. work
as usual), and on session end — duration, `session.stop`, or client
disconnect — brakes and **holds** the arm (torque stays on; only server
shutdown disconnects the backend).

A second client can use the same socket to check `status`, read the startup
`config`, or send `estop`, `brake`, `release` and `session.stop` requests.
The socket uses framed pickle messages. Only allow trusted clients to connect.

`run` without `--remote` still runs the policy in-process for one episode.

#### Live configuration

The `set` RPC takes a `key` and a `value`. For example,
`{"key": "read.budget_s", "value": 0.005}` changes the read budget to 5 ms.
The server applies control changes at a tick boundary and keeps them across
sessions. The `config` RPC still reports startup settings.

- Control settings include `read.budget_s`, `read.stale_hold_s`,
  `safety.max_velocity`, `safety.max_acceleration`, `safety.coast_to_stop_time`,
  `safety.workspace`, `safety.workspace_margin_m` and `safety.workspace_funnel_m`.
  New motion limits apply to future plans. An active segment keeps its progress.
- `session.start` accepts a `live_config` map of these keys. The server
  validates the whole map before applying any of it.
- `policy_rate_hz` changes the active session's pacing only. The control rate,
  joint limits, backend and sensors stay fixed until restart.
