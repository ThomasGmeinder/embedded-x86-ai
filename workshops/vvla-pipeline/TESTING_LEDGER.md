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
