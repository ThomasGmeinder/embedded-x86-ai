# Testing ledger

What was run or measured in this workshop, with the command or the log it was
read from. The newest entry is last. An entry is corrected with a marked
amendment, not rewritten.

## 2026-11-27 — The faster shoulder lift, read from the twin's controller logs: 2.2 times less time in planned moves, no sign of lost accuracy

**What changed.** Commit `4d820e4` (2026-11-26 10:08:53) raised the shoulder
lift's speed limit from 0.30543 to 2.14152 rad/s
(`so_arm101_moveit_config/config/joint_limits.yaml`) and made a streamed joint
brake before its target (`vla_pipeline/robot/moveit_arm.py`).

**What this entry is.** A reading of logs that already existed, done on
2026-11-27 at 17:05. No test was run for it: the graphics processor and the
NPU were in use. Every run in these logs is the MuJoCo twin (the controller
logs load `so101_sim/models/scene_vvla.xml`). None is the physical arm.

**Where the numbers come from.** `~/.ros/log/ros2_control_node_*.log`. For
every planned move the joint trajectory controller writes "Received new action
goal" and then "Goal reached, success!" or a cancel. The time of a move is the
time between those two lines. The stream warnings are the lines "Joint
position limit reached" in the `servo_node_*.log` of the same session.

**The comparison.** One session of 335 planned moves and 164 gripper goals
occurs five times: four times with the old limit and once with the new one, 10
minutes before the commit. Which test file produces that session was not read;
that it is the same one is taken from the equal counts of moves, cancels and
gripper goals.

| Session start | Limit | Controller log | Time in planned moves | Median move | Longest move | Moves of 3 s or more | Whole session | Stream warnings |
|---|---|---|---|---|---|---|---|---|
| 11-25 19:30:24 | old | `ros2_control_node_3749533_1795631424350.log` | 513.1 s | 0.69 s | 8.00 s | 50 | 929 s | 935 |
| 11-25 22:13:45 | old | `ros2_control_node_4037175_1795641225469.log` | 513.6 s | 0.69 s | 7.98 s | 51 | 923 s | 1,140 |
| 11-26 00:14:09 | old | `ros2_control_node_40090_1795648449719.log` | 512.1 s | 0.69 s | 7.87 s | 50 | 947 s | 1,119 |
| 11-26 00:45:26 | old | `ros2_control_node_125048_1795650326830.log` | 512.9 s | 0.69 s | 7.98 s | 50 | 991 s | 1,443 |
| 11-26 09:58:59 | new | `ros2_control_node_668049_1795683539088.log` | 233.3 s | 0.55 s | 2.30 s | 0 | 578 s | 578 |

In all five sessions: 331 of the 335 moves reached their goal, 4 were
cancelled, and no line reports an abort or a path or goal tolerance.

**Speed.**

- The time spent in planned moves is 2.2 times shorter (512.1 to 513.6 s
  against 233.3 s).
- The gain is in the long moves: 50 or 51 moves took 3 s or more before, none
  does now, and the longest move went from about 8 s to 2.30 s. The median
  move went from 0.69 to 0.55 s.
- The whole session is 1.6 to 1.7 times shorter (923 to 991 s against 578 s).
  Gripper moves, planning and perception are not affected by the limit.
- The one session after the commit (11-26 10:50:39,
  `ros2_control_node_762414_1795686639175.log`, 61 moves, 60 reached, 1
  cancelled) has the same picture: median 0.54 s, longest 2.30 s, no move of
  3 s or more.

**Accuracy: what the logs show.**

- The same moves reach their goal as before (331 of 335, the same 4 cancels).
- No move was aborted for a tolerance in any session.
- MoveIt Servo's position-limit warnings went down, from 935 to 1,443 per
  session to 578. The same commit added the braking of streamed joints, so
  this cannot be put down to the speed limit alone.

**Accuracy: what the logs do not show.**

- **Position error.** The controller log holds no position error. The only
  figure is the one the session that made the change wrote into
  `joint_limits.yaml`: the arm was at most 0.003 rad behind the commanded path
  with the old limit and at most 0.011 rad with the new one, nothing in the
  jaws. The log of that measurement was in `/tmp` and is gone, so the figure
  was not read again.
- **Where the gripper ends up.** The per-test result files in
  `_artifacts/sim_tests/tier1/` were written on 2026-11-25 at 17:11 to 17:16,
  before the change. There is no pair of result files to compare.
- **The controller's tolerance.** Where the goal tolerance is set was not
  found, so "goal reached" means "within a tolerance that was not read".
- **The physical arm.** No run after the change. The old limit was the speed
  the STS3215 servo can still hold in its worst pose with the heaviest prop;
  the twin cannot show whether the real servo keeps up at 2.14152 rad/s under
  load.

**Not used for the comparison.** The sessions of 2026-11-26 between 08:17 and
09:58: several limits were being tried that morning (the comment in
`joint_limits.yaml` lists four), and which limit each session ran with is not
in the logs.

## 2026-11-29 — The live voice test after the warm-up clip: 0.45 / 0.46 / 0.56 s from the last word to the command. What the two commits of 2026-11-26 reported, entered late

**What changed.** Commit `0b44ffe` (2026-11-26 09:41:25) warms the voice model
up with a clip of half a second of silence when the voice session opens
(`vla_pipeline/llm/voice.py`, `LlamaIntentParser.warm_up` in
`vla_pipeline/llm/llama_intent.py`); before, the warm-up was the typed word
"hello".

**What was run.** The whole of `tests/sim/test_voice_live.py`, on 2026-11-29
from 18:57:43 to 18:58:17, on commit `db7c6bf` with only `AGENT_MISTAKES.md`
changed in the working tree.

- Environment: `scripts/test_env.sh`, sourced in a child shell, as
  `./run_sim_tests.sh` sources it.
- Command: `"$PY" -m pytest --rootdir "$REPO_ROOT" tests/sim/test_voice_live.py -v -s --tb=short -rA`,
  in a tmux session under `systemd-inhibit`.
- Log `/tmp/vvla-voice-live-1.log`, exit file `/tmp/vvla-voice-live-1.exit`: 0.
- Result: **2 passed, 1 expected failure, 33.05 s.** The expected failure is
  `test_a_typed_home_alone_is_no_command`, as before.
- Checked before the start: no pipeline, twin, Gemma server or test was
  running. A notebook kernel of another project (`listening_and_seeing`) was
  alive; whether it used the graphics processor was not checked.

**The spoken sentences.** A stand-in microphone plays them in a synthetic voice
(espeak-ng, a speech synthesiser) in real time into the real `open_voice`
session; the server is the real Gemma 4 on the integrated graphics, started by
the test on a free port. Seconds, from the test's own lines:

| Sentence | Command | Last word to the command | Request up to the command | Last word to the complete answer |
|---|---|---|---|---|
| "pick up the ball" (the first after start) | `pick_place(ball)` | 0.56 | 0.24 | 0.72 |
| "fetch the cube" (heard as "get me the cube") | `fetch_block` | 0.49 | 0.19 | 0.65 |
| "go home" | `home` | 0.46 | 0.15 | 0.57 |
| "stop robot" | `stop` | 0.46 | 0.14 | 0.57 |
| "open your hand" | `release` | 0.45 | 0.15 | 0.59 |
| "what is the weather like today" | none, as it must be | | | |

- Least 0.45 s, middle 0.46 s, most 0.56 s.
- The server was ready 5.7 s after its start; the warm-up clip took 0.72 s
  (0.65 s to its command).
- The typed part of the file: "stop robot", "Please STOP ROBOT now", "robot
  stop" and "stop robot now" gave `stop`; "stop", "halt", "freeze", "stop it",
  "abort" and "stop talking" gave no command; 0.16 to 0.19 s each.

**Against the run before the clip.** The README of commit `8722efc`
(2026-11-26) gives 0.48 / 0.49 / 0.86 s for the same five commands, the 0.86 s
being the first after start. The log of that run was not read for this entry.
So the first command went from 0.86 to 0.56 s. It is still the slowest: its
request took 0.24 s up to the command, the later ones 0.14 to 0.19 s.

**Limits.** One run. One synthetic voice, no person. An idle machine: no arm,
no twin and no vision model ran beside it.

**Not measured here: what the two commits reported.** These figures are copied
from the commit messages and the code comments of `0b44ffe` and `4d820e4`. The
logs behind them were not read for this entry, and nothing of it was run again.

- Warm-up (`0b44ffe`, the docstring of `LlamaIntentParser.warm_up`): on two
  fresh servers each, after the typed "hello" the first spoken command's
  request took 0.34 s up to the command and every later one 0.16 s; after a
  clip of silence the first took 0.17 s. Through `open_voice` with the stand-in
  microphone the first command came 0.57 s after the last word, 0.86 s before.
  Today's first request took 0.24 s, not 0.17 s.
- Streamed joints (`4d820e4`, comments in `vla_pipeline/robot/moveit_arm.py`):
  - Asked for full speed until one Servo period before the target, a joint ran
    past it and came back: a 1 rad step took 1.7 to 5.5 s to settle. How long
    it takes with the braking is not written down anywhere.
  - Asked for the speed limit itself, the twin cruised near 2.0 rad/s with
    peaks of 2.24 to 2.29 rad/s against a limit of 2.14 rad/s. Hence 0.9 of
    the limit.
  - With each joint limited on its own, mimic froze at a joint's end stop in 9
    of 12 runs of its range test (the docstring of `jog_velocities`).
    `AGENT_MISTAKES.md`, entry of 2026-11-26, gives 2 of 12 rounds passed for
    the same trial, which is 10 failed; the two figures differ by one and were
    not reconciled. With one factor over all joints: 6 of 6 rounds, 84 of 84
    tests (the same journal entry).
  - `./run_sim_tests.sh` on that commit: exit 0, its eight pytest runs with 10,
    177 and 1 expected failure, 5, 1, 1, 1, 8 and 56 passed.

**After the document edits of this date.** The only code file touched is
`vla_pipeline/main.py`, and only its docstring. Run on 2026-11-29 from 19:04:41
to 19:04:45, same environment and tmux shape, log
`/tmp/vvla-docs-check-1.log`, exit file `/tmp/vvla-docs-check-1.exit`: 0.

- Command: `"$PY" -m pytest --rootdir "$REPO_ROOT" tests/sim/test_run_pipeline_args.py tests/sim/test_copies.py tests/sim/test_warm_up.py tests/sim/test_jog_velocity.py -m "sim and not docs" -v -s --tb=short -rA`
- Result: **37 passed in 2.96 s** (4, 19, 3 and 11). `test_run_pipeline_args`
  is the one test file that imports `vla_pipeline.main`.
- Not run: `./run_sim_tests.sh` as a whole, and the notebooks.

## 2026-11-30 — The twin beside the arm (`--with-twin`) and the fit of its motors: every "arm" is a simulation; the regression script fails on a debug-symbol lookup and passes without it

**What changed.** New on this date, uncommitted on `ff64168` when run:
`so101_sim/src/so101_sim/shadow.py`, `shadow_node.py`, `fit.py`; the flag
`--with-twin` in `vla_pipeline/main.py`, `so101_sim/src/so101_sim/stack.py`
and `run_pipeline.sh`; `sim.shadow` in `so101_sim/src/so101_sim/config.py` and
`config/pipeline.yaml`. `DEVELOPMENT_LEDGER.md`, entry of this date, says what
they are.

**No physical arm.** `/dev/ttyACM*` and `/dev/ttyUSB*` do not exist on this
machine. Two stand-ins take the arm's place:

- the ROS twin of `--digital-twin`, which has the motors of the model the twin
  beside it loads, so any gap is an error of the new process;
- in `tests/sim/test_shadow.py`, the same MuJoCo model with other motors (pan:
  gain 600, torque limit 1.3 N·m, damping 1.1, friction 0.11, rotor inertia
  0.045; elbow: 800, 1.6, 0.75, 0.052, 0.035; the model has 998.22, 1.91,
  0.60, 0.052, 0.028) behind a 20 ms command delay, driven by three sine
  waves per joint.

**How every run was started.** In a tmux session under `systemd-inhibit`, with
a log, an exit file and a `tmux wait-for` event. The environment is
`scripts/test_env.sh`, sourced in a child script; for the notebook tier,
`workshop/run_notebooks.sh --test`. Before each run a separate command checked
that no pipeline, ROS node, test or Servo service was alive, with one exception
given below. A notebook kernel of another project (`listening_and_seeing`) was
alive throughout.

**1. `tests/sim/test_shadow.py`** — command
`"$PY" -m pytest --rootdir "$PWD" tests/sim/test_shadow.py -m "sim and not docs" -v --tb=short -rA`

| Run | Time | Log | Result | What the failures were |
|---|---|---|---|---|
| 1 | 12:57 | `/tmp/vvla-shadow-unit-1.log` | 10 passed, 2 failed, 9.6 s | The lag of a signal shifted by 45 ms was reported as 37 ms: the cross-correlation compared windows of different length. The fit found 38 ms for a true 20 ms delay |
| 2 | 12:59 | `/tmp/vvla-shadow-unit-2.log` | 11 passed, 1 failed, 57.4 s | Lag fixed (one fixed window). The fit, now once per delay, found 10 ms: at the true 20 ms it stopped at 0.584 degrees rms, with slopes taken over 0.1% of a parameter |
| 3 | 13:01 | `/tmp/vvla-shadow-unit-3.log` | **12 passed, 90.4 s** | Slopes over 1% either side: 0.389, 0.232, **0.067**, 0.699, 0.975, 1.207, 1.588 degrees rms left at 0 to 60 ms |
| 4 | 13:09 | `/tmp/vvla-shadow-unit-4.log` | **12 passed, 109.3 s** | After the model became the scene without its loose objects. The same seven figures |
| 5 | 14:58 | `/tmp/vvla-shadow-unit-5.log` | **12 passed, 108.6 s** | The files as they were left, after a re-wrapped docstring in `shadow.py` and one space in `config/pipeline.yaml`. The fit test in its command form |

The fit test was then changed to run `python -m so101_sim.fit` as a command.
In that form it ran inside the regression script (item 5): delay 20 ms; on the
session it was not fitted to, the pan's gap went from 1.99 to 0.01 degrees rms
and the elbow's from 10.60 to 0.65. The proposed values, as multiples of the
model's, against the stand-in's true ones: pan 0.58 / 0.75 / 2.03 / 2.13 / 1.83
against 0.60 / 0.68 / 1.83 / 2.12 / 1.61; elbow 0.83 / 0.89 / 1.34 / 1.58 /
1.29 against 0.80 / 0.84 / 1.25 / 1.00 / 1.25.

The report for the stand-in's 12 s session, with the model's motors in the
twin (printed on this date with the same code):

```
joint                 travel   gap rms   gap max   real lag   twin lag
                       (deg)     (deg)     (deg)       (ms)       (ms)
shoulder_pan_joint      78.4     15.39     47.86        189         34
shoulder_lift_joint      0.0      0.01      0.08          -          -
elbow_flex_joint        51.2      4.32     15.37         66         20
wrist_flex_joint         0.0      0.00      0.01          -          -
wrist_roll_joint         0.0      0.00      0.00          -          -
```

**2. `tests/moveit/test_shadow_node.py`** — the new process on the ROS twin's
live trajectory controller, while `MoveItArm` plans to `ready` and back.
Command `"$PY" -m pytest --rootdir "$PWD" tests/moveit/test_shadow_node.py -v --tb=short -rA -s`

| Run | Time | Log | Result | Gap, degrees rms (worst cycle) | What it showed |
|---|---|---|---|---|---|
| 1 | 13:03 | `/tmp/vvla-shadow-node-1.log` | 1 failed, 30.6 s | lift 0.73 (1.02), elbow 1.04 (1.41), wrist flex 0.74 (1.05), roll 1.52 (2.23) | The arm ran 4 ms ahead of the published reference, the twin 16 ms behind: the twin was fed `reference`, and the controller writes `output`, one cycle ahead |
| 2 | 13:05 | `/tmp/vvla-shadow-node-2.log` | exit 139, no test ran | | Segmentation fault of the pytest process in the existing `arm` fixture: see "A crash in Fast DDS" below |
| 3 | 13:06 | `/tmp/vvla-shadow-node-3.log` | 1 passed, 25.4 s | lift 0.01 (0.04), elbow 0.35 (0.70), others 0.00 | Not used as evidence: a `servo_node` left by run 2 was alive (`AGENT_MISTAKES.md`). It showed the elbow 0.70 degrees off while parked and 0.000 while moving: the arm file alone lacks the scene's collision exclusion |
| 4 | 13:08 | `/tmp/vvla-shadow-node-4.log` | **1 passed, 19.8 s** | at most 0.02 (0.19) | Lag 16 to 19 ms on both sides |
| 5 | 13:16 | `/tmp/vvla-shadow-node-5.log` | **2 passed, 31.3 s** | 0.00 (0.00) on every joint | Headless and with the window. Bounds set after run 4: 0.1 rms, 0.5 at worst |

**3. The window by itself** (a scratch script, not a test, 13:13 to 13:15):
it opened and followed the twin over 150 cycles. Leaving the process right
after closing it ended in a segmentation fault in `libEGL_mesa` under GLFW's
Wayland library (core dump of 13:13:33); with the viewer's thread joined first
the exit status is 0. On this Wayland desktop the window had no title bar
(`libdecor-gtk` failed to load); with GLFW's X11 library it has one.

**4. The whole pipeline with the flag** — command
`cd workshop && ./run_notebooks.sh --test -k "with_twin" -v --tb=short -rA -s`,
13:12:37 to 13:13:11, log `/tmp/vvla-with-twin-e2e-1.log`, exit 0.
**1 passed, 216 deselected, 28.2 s.**
`./run_pipeline.sh --digital-twin --with-twin --text-commands --headless`, a
typed "wave at me", then end of input. The twin's recording: pan 50.0, lift
96.6, elbow 140.9, wrist flex 52.5 degrees of travel; gap 0.00 degrees rms on
every joint, 0.01 at the worst cycle; lag 37, 20, 22 and 18 ms, the same on
both sides.

**5. The regression script, `./run_sim_tests.sh -v --tb=short`.**

- **As it is: fails.** 13:17:13 to 13:20:20, log `/tmp/vvla-sim-tests-1.log`,
  exit 1. Run 1 (`tests/npu`): 10 passed. Run 2 (`tests/sim`, not docs):
  **188 passed, 1 failed, 1 expected failure, 183.9 s**. Runs 3 to 8 did not
  start. Failed:
  `tests/sim/test_entry_points.py::test_the_robot_notebooks_rig_commands_round_trip`,
  because `move_group` ended with exit code -15, where the test accepts -2
  and -11.
- **Why.** `move_group` crashes when it unloads a plugin at shutdown (known:
  the test's comment, and 653 core dumps on this machine, the last of
  2026-11-26). On crashing it prints a stack trace, and the printer asks
  Ubuntu's debug-symbol server for symbols: every login shell has
  `DEBUGINFOD_URLS=https://debuginfod.ubuntu.com` from
  `/etc/profile.d/debuginfod.sh`. On this date the lookup did not finish within
  the 5 s the launch allows, and the launch sent SIGTERM. Evidence:
  `~/.cache/debuginfod_client/7efd5f972dd2e88e9fc42bf4521db3688c1bb9c3/` (the
  build id of `move_group`) holds one empty, abandoned download for each of
  the six launches shut down today, at 13:04:06, 13:06:49, 13:08:48, 13:13:05,
  13:16:43 and 13:17:35; the launch log's last `move_group` lines are "Stack
  trace (most recent call last)" and one frame. The server itself was not
  timed: the request was not permitted in this session.
- **The check.** The same one test with `DEBUGINFOD_URLS` unset, 13:22:50 to
  13:23:04, log `/tmp/vvla-debuginfod-check-1.log`: **1 passed, 13.7 s**;
  `move_group` ended at once (exit code -2) and no new download appeared.
- **With that variable unset: passes.** 13:23:33 to 13:40:37, log
  `/tmp/vvla-sim-tests-2.log`, exit 0. The eight runs: **10; 189 and 1
  expected failure; 5; 1; 1; 1; 8; 58 passed** (1.3, 183.7, 39.7, 21.2, 20.8,
  30.6, 96.5 and 624.6 s). The run on commit `4d820e4` had 177 and 56 where
  this has 189 and 58: the 12 tests of `test_shadow.py` and the 2 of
  `test_shadow_node.py`.
- Nothing in the repository was changed for this. The same failure can hit
  any run of the script on a day the symbol server is slow.

**A crash in Fast DDS** (run 2 of item 2). The pytest process died in the
existing `arm` fixture before the new test's body, while
`vla_pipeline/robot/moveit_arm.py:662` (`_sim_bringup`) destroyed its temporary
node. Core dump of 13:05:30, process 3321340: the main thread was in
`rmw_destroy_node`, deleting the participant's `TCPv4Transport`; the crashed
thread was a `libfastrtps.so.2.14` thread erasing from a map in that
transport. Seen once in six starts of that fixture today. It left a
`servo_node` user service behind, which was stopped by hand. Not looked into
further.

**6. The notebook tier: not a result. The webcam driver deadlocked on the first
camera open.** Command `cd workshop && ./run_notebooks.sh --test -v --tb=short -rA`
with `DEBUGINFOD_URLS` unset, 13:41:35 to 14:56:09, log
`/tmp/vvla-notebooks-1.log`, exit 1: **7 failed, 4 passed, 206 deselected,
4468.6 s.**

- Kernel log, 13:41:42: `amd_isp_capture amd_isp_capture: fail to get out
  prop`, `fail to setup output`. From 13:45:21 on, every two minutes:
  `task v4l2_camera_nod:3410261 blocked for more than ... seconds`, in
  `vb2_ioctl_streamon` → `isp4vid_qops_start_streaming` →
  `isp4sd_enable_streams` → `isp4sd_stop_stream`, "blocked on a mutex likely
  owned by task v4l2_camera_nod:3410261". The same trace as on 2026-11-26
  (`AGENT_MISTAKES.md`). The webcam had last been used at 13:12 to 13:13
  (item 4), 28 minutes earlier, without a kernel message.
- Passed, none of which needs camera frames:
  `test_run_pipeline_with_twin_records_the_arm_beside_its_twin`,
  `test_readme_lists_every_notebook_folder`, and the notebooks `02_ros2/02_robot`
  and `02_ros2/03_intent_node`.
- Failed: `test_run_pipeline_drives_the_twin` (every typed command ran; at
  shutdown the launch reports the camera node, exit code -9);
  `test_instructor_commands_run` (timeout after 600 s); the notebooks
  `01_npu_yolo`, `02_cpu_mediapipe`, `02_ros2/01_cameras` and
  `03_integration/01_behavior` (timeout after 900 s each);
  `03_integration/02_digital_twin` (Fast DDS shared-memory errors while it
  waited for the reset).
- Left behind, stuck in the kernel and not killable: the camera node 3410261
  and five notebook processes (3415470, 3422141, 3431802, 3441690, 3453542,
  started 13:43 to 14:39). Two more camera nodes (3414335, 3462753) wait on
  the device. The webcam stays held until the machine is restarted.
- The run was not watched while it ran and so was not stopped at 13:41
  (`AGENT_MISTAKES.md`, 2026-11-30).
- So the notebook tier has **not** been run on this change. It cannot be
  until the machine is restarted.

**Limits.** No physical arm, so no real gap. The stand-in arm differs from the
twin only in parameters the fit can change. One synthetic motion per session.
The fit's 20 ms is one of the seven delays it tries; a delay between two of
them was not tried. The notebook tier is open (item 6).

## 2026-11-30 — The webcam: 38 of 43 camera node starts never streamed, all 38 without a format request. The fix is tested on stand-ins and against the deadlocked driver, not on a working webcam

**What changed.** New `so101_sim/src/so101_sim/webcam.py`; the guard
`so101_sim/src/so101_sim/device_stop.py`; `launch/strix_vla.launch.py`;
`vla_pipeline/vision/camera.py`; `workshop/run_notebooks.sh`. Uncommitted on
`ff64168`. `DEVELOPMENT_LEDGER.md`, second entry of this date, has the cause.

**The webcam could not be opened for any of this.** Its driver has been
deadlocked since 13:41:42 (the entry above, item 6) and stays so until the
machine is restarted. Nothing below opened `/dev/video0`.

**1. The camera node's own logs** (`~/.ros/log/v4l2_camera_node_*.log`, 43
files, 2026-11-15 to 2026-11-30; read, nothing run). Per start: the line
"Current pixel format", whether a line "Requesting format" follows, and
whether anything follows "Starting camera" besides a stop signal (a working
start logs its image conversion and its calibration file there).

| Format the node found | "Requesting format" | Starts | Logged past "Starting camera" |
|---|---|---|---|
| NV12 @ 1920x1080 | yes, twice | 3 | 3 |
| NV12 @ 1280x720 | yes, twice | 2 | 2 |
| YUYV @ 640x480 | no | 38 | 0 |

The start that deadlocked the driver today (13:41:42, process 3410261): "Current
pixel format: YUYV @ 640x480", then "Starting camera", nothing after. The one
before it (13:12:45), which streamed: "Current pixel format: NV12 @ 1280x720",
"Requesting format: 1280x720 YUYV", "Success", "Requesting format: 640x480
YUYV", "Success", "Starting camera", then the conversion line 0.28 s later.

**2. The interface numbers** in `webcam.py`, against the system's
`linux/videodev2.h` with a compiled check: `VIDIOC_QUERYCAP` 0x80685600 (104
bytes), `VIDIOC_S_FMT` 0xC0D05605 (208 bytes, the format at offset 8), YUYV
0x56595559, NV12 0x3231564E. They agree.

**3. Against the real deadlocked driver** (reads `/proc`, opens nothing).

- `python -m so101_sim.webcam`, 16:20: exit 1. It lists the three camera nodes
  that hold `/dev/video0`, process 3410261 "waiting in isp4sd_stop_stream", and
  six behind it in `_vb2_fop_release`: the five notebook processes and, new
  since the entry above, the user's browser (`msedge`, 3510303).
- `webcam.prepare` with a stand-in for the open call: raised `WebcamDeadlocked`;
  the open was never called.
- The camera launch as `./run_pipeline.sh --digital-twin` starts it
  (`ros2 launch launch/strix_vla.launch.py arm:=false cameras:=true digital_twin:=true --noninteractive`),
  16:23:17 to 16:23:18, log `/tmp/vvla-webcam-launch-1.log`: the guard printed
  "[webcam] /dev/video0 was not started: the webcam driver is deadlocked:
  process 3410261 (v4l2_camera_nod) will never return from isp4sd_stop_stream,
  and 6 more are stuck behind it", exited with 1, and the launch ended. No
  camera node was started and no process was added to those stuck in the
  kernel. On 2026-11-26 and at 13:43 and 14:54 today the same start added a
  stuck camera node each time.

**4. On stand-ins** — command
`"$PY" -m pytest --rootdir "$PWD" tests/sim/test_webcam.py tests/sim/test_device_stop.py tests/sim/test_launch_split.py tests/sim/test_copies.py tests/sim/test_camera_wait.py -m "sim and not docs" -v --tb=short -rA`,
16:22:49 to 16:22:51, log `/tmp/vvla-webcam-unit-1.log`, exit 0:
**42 passed, 1.5 s** (10, 5, 4, 19 and 4). The `/proc` is a directory of
files and the device answers two requests; this proves which request is sent
and when the device is not opened, not that the driver then streams.

**5. The regression script on this change** — `./run_sim_tests.sh -v --tb=short`
with `DEBUGINFOD_URLS` unset (the entry above, item 5, says why), 16:25:17 to
16:41:06, log `/tmp/vvla-sim-tests-3.log`, exit 0. The eight runs: **10; 202
and 1 expected failure; 5; 1; 1; 1; 8; 58 passed** (1.3, 182.1, 29.9, 17.3,
17.7, 30.1, 97.3 and 568.0 s). The second run had 189 before this change: the
10 tests of `test_webcam.py` and 3 new ones in `test_device_stop.py`. The
script started no camera node (no `v4l2_camera_node` line in its log), so it
says nothing about the webcam itself.

**6. Not run: the cure on the real webcam.** `tests/sim/test_webcam_live.py`
starts the camera launch three times in a row and expects a frame each time.
It has never run, and neither has any other code path that sends the format
request to the real device. The notebook tier was not run after this change
either. Both are due after a restart.

**Amendment to item 6, 2026-11-30 after the restart of 17:35: the cure ran on
the real webcam, and the webcam streamed on every start.** Before the runs:
`python -m so101_sim.webcam` said the device was open nowhere and the driver
held no task; the kernel log of the new boot had no `amd_isp_capture` failure.
A second watcher followed the kernel log during the runs and reported nothing.

Command, each time:
`"$PY" -m pytest --rootdir "$PWD" tests/sim/test_device_stop.py tests/sim/test_webcam_live.py -v --tb=short -rA -s`

| Run | Time | Log | Result | What happened |
|---|---|---|---|---|
| 1 | 17:45:54 | `/tmp/vvla-webcam-live-1.log` | 5 passed, 1 failed, 3.5 s | Both camera starts streamed. The test's frame check failed on the second: `ros2 topic echo` without a message type gave up before it had discovered the topic ("Could not determine the type for the passed topic") |
| 2 | 17:46:42 | `/tmp/vvla-webcam-live-2.log` | 5 passed, 1 failed, 4.5 s | With the type named, a frame arrived on the second start (exit status 0). The test compared the first word of the output with the height; the tool prints "A message was lost!!!" notices before it |
| 3 | 17:47:18 | `/tmp/vvla-webcam-live-3.log` | **6 passed, 6.0 s** | Three starts in a row, a frame each time |

- Both failures were in the test's own frame check, written before it could
  be run. In every one of the seven camera starts of these three runs the
  node logged "Current pixel format: NV12 @ 640x480" (what the guard left),
  "Requesting format: 640x480 YUYV", "Starting camera", its first image
  conversion, and "process has finished cleanly" after one stop signal.
- Before the fix, 38 of 38 starts that found the camera at YUYV 640x480 never
  streamed (item 1). The second and third start of each run here are that
  case: the node before them left YUYV at 640x480.
- After the runs: no camera node alive, the driver holds no task, and the
  kernel log has no `amd_isp_capture` failure for this boot.
- Still not run after the restart: the notebook tier, and
  `./run_sim_tests.sh` on the last edit of `test_webcam_live.py`, which the
  script does not select (the test is marked `docs`).

**The notebook tier after the restart: 11 passed, 1 failed; the failure is in
the cameras notebook's own QoS demonstration, not in the camera.** Command
`cd workshop && ./run_notebooks.sh --test -v --tb=short -rA` with
`DEBUGINFOD_URLS` unset, 17:51:06 to 17:56:19, log `/tmp/vvla-notebooks-2.log`,
exit 1: **11 passed, 1 failed, 219 deselected, 303.1 s.** A watcher on the
kernel log ran beside it and reported nothing; afterwards the driver held no
task and the boot's kernel log had no `amd_isp_capture` failure.

- Passed: `test_run_pipeline_drives_the_twin`,
  `test_run_pipeline_with_twin_records_the_arm_beside_its_twin`,
  `test_the_webcam_delivers_a_frame_on_every_start_in_a_row`,
  `test_instructor_commands_run`, `test_readme_lists_every_notebook_folder`,
  and the notebooks `01_npu_yolo`, `02_cpu_mediapipe`, `02_ros2/02_robot`,
  `02_ros2/03_intent_node`, `03_integration/01_behavior` and
  `03_integration/02_digital_twin`. In the run of 13:41 on the deadlocked
  webcam, 7 of the 11 tests it then had failed (the entry above, item 6).
- Failed: `test_notebook_runs[02_ros2/01_cameras]`. "cell-16 printed an error:
  [WARN] [mount_publisher]: New subscription discovered on topic
  '/cameras/mount/image_raw', requesting incompatible QoS. No messages will be
  sent to it. Last incompatible policy: RELIABILITY". The camera itself worked
  in that notebook: "camera open: /dev/video0", "frame received over the
  topic: True (480, 640, 3)".
- Why: cell 14 makes that mismatch on purpose and ends as soon as its
  subscriber is told of it. The warning above is printed by the publisher's
  node, in the background. `tests/sim/test_workshop_notebooks.py` tolerates it
  in cell 14 only (`TOLERATE`). It was printed 23 ms after cell 14 had ended.
- The same test alone, `./run_notebooks.sh --test -k "01_cameras" -v --tb=short -rA`,
  17:58:08 to 17:58:17, log `/tmp/vvla-cameras-notebook-1.log`: failed the
  same way, the warning again 23 ms after cell 14.
- Cell 14 waits on the subscriber's event since commit `65ea442`
  (2026-11-26 01:13). No run of this notebook since then is on record that
  got past the webcam: 2026-11-26 and 13:41 today ended in the deadlock. So
  whether it ever passed in this form is not known. Nothing changed today
  touches the notebook or its test. Left as it is; not fixed.

**7. The kernel log back to 2026-11-02** (`journalctl -k -b all`, read at
16:35). "fail to get out prop": once on 11-15, three times on 11-16, once each
on 11-17, 11-26 and 11-30. Every hung-task trace of a camera process is in
`vb2_core_streamon` (the start) or in `_vb2_fop_release` (a close behind it);
none is in a stop path. The branch began to start the webcam with
`v4l2_camera_node` in commit `4a5285a` (2026-11-10). Between 11-02 and 11-11
the log has "fail to disable stream" and "fail to stop stream" (once on 11-02,
six times on 11-11) with no hung task.
