"""The lab in MuJoCo, for ``chuckd`` to take for the real one: an SO-101 on a
simulated serial port and a camera, over the table of the training scenes.

    cargo run --manifest-path rust/Cargo.toml -- configs/daemon/mujoco.toml

The daemon runs it as ``python -m chuck_dreamer.sim_robot`` when its config has the
driver ``mujoco``. ``python main.py simulate`` runs it alone.
"""
