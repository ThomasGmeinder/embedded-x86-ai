# Development ledger

What was decided or found in this workshop and why, with the measurement
behind it. The measurements themselves, with their commands and logs, are in
`TESTING_LEDGER.md`. The newest entry is last. An entry is corrected with a
marked amendment, not rewritten.

## 2026-11-27 — The faster shoulder lift holds on the twin; the physical arm is not measured

**The change.** Since commit `4d820e4` (2026-11-26) the shoulder lift may run
at 2.14152 rad/s, the pan joint's limit, instead of 0.30543 rad/s. A planned
move runs all joints in step, so the lift had paced most of the time the arm
spent moving. The elbow and the wrist keep their limits; the reason is in the
comment of `so_arm101_moveit_config/config/joint_limits.yaml`.

**What the logs say** (`TESTING_LEDGER.md`, entry of 2026-11-27, read from
the controller logs of the twin):

- The same session of 335 planned moves spends 233.3 s in those moves instead
  of 512.1 to 513.6 s: 2.2 times less. No move takes 3 s or more any longer;
  50 or 51 did.
- Nothing in the logs points to lost accuracy: the same 331 of 335 moves
  reach their goal, the same 4 are cancelled, no move is aborted for a
  tolerance, and Servo's position-limit warnings are fewer, not more.

**How far that goes.** It is a statement about the twin and about what the
controller reports. It is not a measurement of position error, and it says
nothing about the physical arm.

**Open.**

1. The physical arm at the new limit with the heaviest prop in the jaws:
   commanded against measured joint positions over one pick. The old limit
   was the speed the servo can still hold in that case.
2. The tier-1 twin tests run again, so that their result files can be set
   beside those of 2026-11-25 for where the gripper ends up.
3. The controller's goal tolerance: where it is set and what it is.
4. The lag of 0.011 rad behind the commanded path (0.003 rad before) is
   recorded in `joint_limits.yaml` only; its log is gone. It was measured with
   nothing in the jaws.

## 2026-11-29 — The voice model is warmed up with a clip: the first spoken command comes after 0.56 s, not 0.86 s

**The change.** Since commit `0b44ffe` (2026-11-26) the voice session sends the
server half a second of silence as a clip when it opens, and throws the answer
away. Before, the warm-up was the typed word "hello". A typed request does not
run the part of the model that hears, so the first spoken command paid for
that part.

**What the measurement says** (`TESTING_LEDGER.md`, entry of 2026-11-29, the
live voice test against the real Gemma 4): from the last word to the command,
0.45 s at the least, 0.46 s in the middle and 0.56 s at the most over five
commands. The 0.56 s is the first command after start; it was 0.86 s with the
typed warm-up.

**How far that goes.** One run, a synthetic voice, and nothing else running on
the machine. The first command is still the slowest of a session: its request
takes 0.24 s up to the command, the later ones 0.14 to 0.19 s.

**Open.**

1. Why the first request after the clip is still slower than the later ones.
   The commit measured 0.17 s for it on a bare server; through the whole voice
   session it is 0.24 s. Not looked into.
2. The same figures with the arm, the twin and the vision models running, and
   with a person's voice.

## 2026-11-29 — A streamed joint brakes before its target, and one factor scales all joints of a stream (commit `4d820e4`, entered late)

**The change.** The commit of 2026-11-26 that raised the shoulder lift's speed
also changed how mimic's streamed setpoints are turned into speeds
(`jog_velocity` and `jog_velocities` in `vla_pipeline/robot/moveit_arm.py`).
It had no entry here.

- **Braking.** A stream asked for full speed until one MoveIt Servo period
  before the target. Servo also limits acceleration, so the joint arrived too
  fast, ran past the target and came back. Now a joint is asked for the speed
  it can still stop from, braking with half of its `max_acceleration`
  (`STREAM_BRAKE`).
- **A margin under the speed limit.** The fastest joint of a stream is asked
  for 0.9 of its `max_velocity` (`STREAM_SPEED`): the arm's speed swings
  around what Servo commands, and asked for the limit itself it peaked above
  it.
- **One factor for all joints.** The margin is applied as one factor over all
  joints of a stream, as Servo scales a command that is over a limit, so the
  joints keep their proportions and arrive together. Limited joint by joint,
  mimic froze at a joint's end stop.

**Where the figures are.** `TESTING_LEDGER.md`, entry of 2026-11-29, under
"Not measured here": they are copied from the commit message and the code
comments, and none was measured again.

**What it means for the speed limits.** The elbow and the wrist keep their old
limits because streams use `joint_limits.yaml` as well, and what stops a
streamed joint before a self-collision is Servo's check, 10 times a second,
3 mm before contact; with the elbow at the pan's speed that check missed it in
1 of 5 runs (the comment in `joint_limits.yaml`).

**Open.** How long a 1 rad streamed step takes to settle now. Before the
change it was 1.7 to 5.5 s; the figure after it is not written down.

## 2026-11-29 — The documents brought in line with the code

Read against the code on this date and corrected: `README.md` and the
docstring of `vla_pipeline/main.py`.

- **From the two commits of 2026-11-26:** the voice latency figures and the
  warm-up; that streamed setpoints go through MoveIt Servo, with the braking
  and the margin; a "Joint speed" note with the shoulder lift's limit; the
  tests the README did not list (14 of the 34 files in `tests/sim`) and the
  eight pytest runs of `./run_sim_tests.sh`, which it gave as three.
- **Older, from the split into three processes (2026-11-16):** the README
  called the pipeline "one plain program" and named ROS nodes the pipeline no
  longer creates (`camera_client_mount`, `camera_client_arm`,
  `so101_arm_client`); the nodes are `perception`, `vla_arm` and
  `twin_console`. Its layout lacked `perception.py`, `console_main.py`,
  `ipc.py`, `wire.py` and `single_instance.py`. It said the launcher runs a
  first-time calibration; the launcher runs none.
- **Not changed:** `workshop/README.md`, `workshop/MONITOR.md`,
  `workshop/project/README.md` and the notebooks' text, which match the code.
