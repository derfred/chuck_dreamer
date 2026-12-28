# Functionality of the runtime

What the runtime does, where each part goes in the split into daemon and
policy, how far it is, and which end-to-end test covers it. Update it along with
the code.

The daemon owns the hardware and everything that must still work when the policy
is dead, slow or wrong. The policy process owns what needs Python or a GPU, or
changes from one experiment to the next.

**State:** `done`, `partly`, `open` (still to be done), or `-` where there is
nothing to do. **Test:** in `tests/daemon/e2e/`, without the `test_` of file
and function; empty where there is none. All but those of `servos` and `cameras` run twice,
with the fake arm and with simulated servos.

## A. Control and safety

| # | Function | Where | State | Test |
|---|---|---|---|---|
| A1 | Control loop at a fixed rate, overrun detection | daemon | done | all of them run on it; overruns are not tested |
| A2 | Latest setpoint wins; sequence number and age of actions | daemon | done | `failing_policies`: `a_policy_too_slow_for_its_observations_moves_nothing` |
| A3 | Trajectory planning within velocity and acceleration limits | daemon | done | `motion`: `the_arm_uses_the_speed_its_profile_allows_but_no_more`, `a_faster_policy_does_not_make_the_arm_faster`, `the_arm_follows_a_moving_target` |
| A4 | Coast to a stop and hold when setpoints run out | daemon | done | `failing_policies`: `a_stalled_policy_stops_the_arm_and_may_go_on` |
| A5 | Modes: normal, braking, braked, e-stop with latch and release | daemon | done | `operator`: `an_estop_freezes_the_arm_and_ends_the_policy` |
| A6 | Joint limits; clamping when the measurement is stale | daemon | done | `safety`: `targets_beyond_the_joint_limits_end_at_the_limits`; `servos`: `silence_stops_the_arm_and_it_goes_on_afterwards` |
| A7 | Workspace box: slowdown, inset, breach e-stop, home funnel | daemon | done | `safety`: `the_tip_stops_at_the_wall_and_comes_back`, `an_arm_that_rests_outside_its_box_gets_in_and_back`, `the_corridor_to_the_rest_pose_has_walls`, `the_same_goal_is_reached_without_a_box`; `servos`: `an_arm_pushed_out_of_its_box_stops_the_policy` |
| A8 | Forward kinematics from the URDF, with offsets per arm | daemon; policies may use the Python one | done | the box tests compute the tip with Pinocchio; offsets are not tested |
| A9 | Checks at startup | daemon | done | `safety`: `an_arm_found_outside_its_box_does_not_move`, `a_rest_pose_outside_the_box_is_refused_without_a_funnel`; `lifecycle`, `servos` and `cameras` have the other refusals |

## B. Arm hardware

| # | Function | Where | State | Test |
|---|---|---|---|---|
| B1 | Feetech bus: block reads, position writes, read budget | daemon | done, but not yet run on a real arm; no reconnecting after a lost cable | `servos`: `lost_and_garbled_answers_are_survived`, `an_arm_gone_for_good_ends_the_session`; the budget only in unit tests |
| B2 | Health flags: temperature, load, voltage, bus errors, stale position | daemon | done | `servos`: `the_health_of_the_servos_is_reported`, `silence_stops_the_arm_and_it_goes_on_afterwards`; load only in unit tests |
| B3 | Units and jaw mapping, from lerobot's calibration file | daemon | done | all of them with servos; `servos`: `an_arm_that_is_not_the_calibrated_one_is_refused`; an inverted jaw only in unit tests |
| B4 | Servo gains, torque on and off, limp on exit | daemon | done | `servos`: `an_arm_fresh_from_the_factory_is_set_up_without_a_jump`, `an_arm_is_set_up_over_a_bad_line`, `a_killed_daemon_leaves_the_arm_holding_and_the_next_takes_over`, `the_arm_goes_limp_on_an_orderly_exit_if_so_configured` |
| B5 | Interactive calibration (lerobot) | separate Python tool | - | |
| B6 | `probe_box.py`: finding the box by moving the limp arm | separate tool | done | `by_hand`: `the_box_is_found_by_touching_its_walls` |

## C. Sensors and perception

| # | Function | Where | State | Test |
|---|---|---|---|---|
| C1 | Webcam capture, mode negotiation, dropping stale frames | daemon | done, but not yet run with a real camera | `cameras`: all but one use a simulated camera; reading USB cameras has no automatic test, on macOS only its parts (`rust/webcam`) |
| C2 | Leader arm, with age and health | daemon | done, but not yet run with a real leader | `leader`: `the_arm_follows_the_leader`, `a_lost_leader_stops_the_arm_until_it_is_back`, `only_who_needs_the_leader_is_refused_without_it`, `a_leader_that_is_not_the_calibrated_one_is_refused` |
| C3 | Scripted and fake leaders | policy, `run(..., leader=...)` | done | `leader`: `a_policy_can_bring_a_leader_of_its_own` |
| C4 | Perception, including the SAM2 object localizer | policy | done; the localizer itself has not run with the daemon | `drive`: `a_policy_acts_on_what_perception_finds` |
| C5 | Pose of the end effector | daemon | done, in arm and table coordinates | `cartesian`: `the_pose_of_the_tip_is_told_in_both_frames` |
| C6 | Observations: what the daemon offers, and what a session asks for | daemon offers, policy picks | done | `motion`: `a_policy_sees_what_the_arm_does`; `cameras`: `the_daemon_tells_what_its_cameras_offer`, `the_age_of_an_image_counts_from_when_it_was_taken` |

## D. Policy

| # | Function | Where | State | Test |
|---|---|---|---|---|
| D1 | Policy loop and pacing | policy, in the client | done | `motion`: `a_policy_takes_the_arm_through_its_goals`, `a_policy_runs_at_its_own_rate`, `a_policy_may_take_its_time_to_think` |
| D2 | Policies: go-to-pose, sine, pose sequence, figure eight, teleop | policy, scripts such as those in `examples/` | done | `drive`: one test for each; teleop: `leader` |
| D3 | Running a policy, configured in code | policy, `run` | done | `drive`: all, `the_recording_keeps_the_script_and_its_options` |
| D4 | Cartesian actions and IK, in arm or table coordinates | daemon; joints remain an option | done | `cartesian`: all |

## E. Simulation

| # | Function | Where | State | Test |
|---|---|---|---|---|
| E1 | Fake arm that lands on every command | daemon | done | all but `servos` use it |
| E2 | Simulated SO-101 with servo and bus timing | behind a simulated serial port: `chuck_dreamer.sim_arm` | done; no gravity, no load | all of them use it |
| E3 | MuJoCo physics and cameras; a policy cannot tell it from the real arm | the drivers `mujoco`: a process that the daemon starts, behind a simulated serial port and camera | done; its window (`viewer`) has no automatic test | `mujoco`: all |

## F. Operations

| # | Function | Where | State | Test |
|---|---|---|---|---|
| F1 | Telemetry of every tick, and events | daemon | done | `recordings`: `a_recording_has_what_the_arm_did_and_what_the_policy_wanted` |
| F2 | Recordings: naming, metadata, flush on stop | daemon | done, as `.rrd` | `recordings`: all |
| F3 | Metrics from the policy in the recording | policy sends, daemon records | done | `recordings`: `a_recording_has_what_the_arm_did_and_what_the_policy_wanted` |
| F4 | HTTP status and buttons for fessel, and the cameras as MJPEG streams for the page and fessel's Pi | daemon, `[http]` | done; the buttons need a token | `http`: all; `page`: `it_streams_the_cameras`, `streams_leave_room_for_the_page` |
| F5 | Configuration of arm, cameras and safety | daemon, TOML | done | unit tests in `rust/daemon/src/config.rs`; the examples: `mujoco`, `lifecycle` |
| F6 | Startup and shutdown in order | each its own | done | `lifecycle`: all; `failing_policies`: `ctrl_c_ends_a_policy_and_not_the_daemon` |

## G. New with the daemon

| # | Function | Where | State | Test |
|---|---|---|---|---|
| G1 | Sessions: one policy at a time; brake and hold when it is gone | daemon | done | `operator`: `the_arm_has_one_policy_at_a_time`; `failing_policies`: `a_killed_policy_leaves_the_arm_at_rest`, `a_policy_that_crashes_leaves_the_arm_at_rest`, `a_policy_silent_for_too_long_loses_the_arm`; `motion`: `policies_come_and_go` |
| G2 | Policy timeout | daemon | done | see A4 |
| G3 | Refusing invalid actions; an e-stop when the control loop fails | daemon | done | `failing_policies`: `a_policy_with_nonsense_for_actions_moves_nothing`; the failing loop only in `rust/daemon/tests` |
| G4 | Pause, e-stop, release and taking the arm away, from any connection | daemon | done | `by_hand`: `the_arm_can_be_stopped_from_a_shell`; `operator`: `a_pause_holds_the_arm_until_it_is_resumed`, `an_operator_can_take_the_arm_away`, `onlookers_do_not_disturb_the_policy` |
| G5 | Limp mode, to move the arm by hand | daemon | done | `by_hand`: `a_limp_arm_is_moved_by_hand_and_holds_where_it_is_left`, `an_arm_outside_its_box_is_brought_back_by_hand`, `an_arm_does_not_go_limp_under_a_policy`, `an_estop_has_a_limp_arm_hold` |
| G6 | Changing the configuration while running | daemon: `reload` | done for safety, timeouts and recordings; the rest needs a restart | `reload`: all |
| G7 | Network: transport, authentication, image compression | both | done, not encrypted | `network`: all |
| G9 | Going home, or to the rest pose, slowly from any state | daemon | done | `return`: all |
| G10 | A page for the operator: state, basic actions | daemon | done, no login | `page`: all |
| G8 | Safety profiles that a session picks by name | daemon | done | `motion`: `the_arm_uses_the_speed_its_profile_allows_but_no_more`; `safety`: `the_same_goal_is_reached_without_a_box` |

## H. Gone with the in-process runtime

What the Python runtime could do and the daemon does not, or not in full. It was in
`src/chuck_dreamer/runtime/`, last on `main` in commit `dfcd848`.

| Function | Instead |
|---|---|
| Recordings named by a template, with a suffix, a date format or the seed | a prefix |
| A recording of where the simulated arm really was, every millisecond | the daemon's recording, with what it measured |
| Slow or failing transactions of the simulated bus, by config | the commands of `chuck_dreamer.sim_arm --control`, for tests |
| `obs.control`: age and faults of the measurement, for policies | the daemon sends both, but `run` does not pass them on; a policy that uses the client directly has them |
| Refusing to drive a real arm without a box, unless told so | none: what the daemon's config says goes |
| MuJoCo faster than real time | the environment for training, `chuck_dreamer.sim` |
