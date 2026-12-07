# Results

Every figure below is copied from the run's own output on this computer (AMD
Ryzen AI Max+ PRO 395, Radeon 8060S, 94 GiB memory, Ubuntu 24.04.5). Logs are
under `~/.cache/stack-memory-agent-test/logs/`.

## CaP-X: put the red cube on the green cube, 10 trials per setup

CaP-X is the code of
[github.com/capgym/cap-x](https://github.com/capgym/cap-x) at commit
`53e9966`, as AMD's Ryzers package (commit `1c7893b`) builds it into the image
`ryzerdocker:latest`. "CaP-X as shipped" and "CaP-X as released" below mean
that code, unchanged.
"Stacked" is the line "Task completed" of CaP-X's own `summaries.txt`.

<a id="repairs"></a>
### The four repairs in short, 6 December 2026

This section is the overview of what this workshop repaired; it was written
after the sections below, which hold the measurements. With CaP-X as shipped,
programs written by GPT-OSS-20B on this computer stacked the cube in 1 and 2
of 10 trials (SAM 3 finds the cubes). Four things in CaP-X lost the trials.
Each was measured on its own and then repaired. With all four repaired the
same writer stacked the cube in 10 of 10 trials, twice.

| Who writes the program | Repairs in place | Stacked, every ten-trial run of that kind |
|---|---|---|
| CaP-X's reference program | None | 4, 5, 5, 6, 8 and 9 of 10 |
| CaP-X's reference program | 1 | 5, 6 and 6 of 10 |
| CaP-X's reference program | 1 and 2 | 10 of 10, three times |
| CaP-X's reference program | 1, 2 and 4 | 10 of 10 |
| GPT-OSS-20B on this computer | None | 1 and 2 of 10 |
| GPT-OSS-20B on this computer | 1 and 2 | 6 and 3 of 10 |
| GPT-OSS-20B on this computer | 1, 2 and 3 | 9 and 10 of 10 |
| GPT-OSS-20B on this computer | 1, 2, 3 and 4 | 10 and 10 of 10 |

**Repair 1: the cube's position.**

- What was wrong: CaP-X takes the depth points under SAM 3's mask and lets
  open3d fit a box around them (`capx/integrations/franka/control.py:239-277`).
  The fitted box came out turned by 39 to 61 degrees against the upright
  cube. Its center lay 7 to 17 mm from the cube's center and changed when the
  points were moved by 0.001 mm. SAM 3 was not the cause: its mask lay on the
  cube and was the same, pixel for pixel, for the same picture. In addition
  the first picture of a trial shows both cubes 11.5 mm above where they
  rest, because CaP-X lets them fall after the reset without renewing its
  observation.
- What the repair does: it renews the camera picture, asks SAM 3 as CaP-X
  does, and takes the box along the axes of the robot's base around the same
  points. That box's center was within 1.5 mm of the cube's center in each
  direction, the same every time.
- Where it is: `base_box_object_pose` in `scripts/capx_stack_check_config.py`,
  given to a written program as `get_object_pose` by the class
  `FrankaControlApiWithFixes` in `scripts/capx_franka_api_with_fixes.py`.
  Tests: `tests/test_capx_base_box_pose.py` and
  `tests/test_capx_franka_api_with_fixes.py`. No file of CaP-X is edited; a
  run's settings file names the class.
- Measured effect: the position is right, and the reference program still
  completed no more trials (5, 6 and 6 of 10), because its trials were lost
  at the grasp.
- Reported to CaP-X: not yet.
- Measurements: [why the position is off](#cause-box-fit) and
  [the reference program with the new position](#repair-cube-position).

**Repair 2: the grasp.**

- What was wrong: CaP-X takes the grasp from its grasp planner, which asks
  Contact-GraspNet (`control.py:279-415`). In ten trials the grasp point was
  2 to 19 mm from the red cube's center in nine and 35 mm in one, and the
  gripper was tilted 6 to 31 degrees against straight down in nine and 66
  degrees in one. Of the reference program's 14 failed trials with the
  repaired cube position, 9 were lost at the grasp and 4 when the tilted hand
  turned back after the cube was set down.
- What the repair does: the gripper comes straight down at the center of
  repair 1, turned about the vertical so that the two fingers close on two
  opposite faces of the cube. This is the kind of grasp CaP-X's own setup
  with the simulator's values uses (`control_privileged.py:79-88`); here the
  center comes from the camera.
- Where it is: `top_grasp_pose` in `scripts/capx_stack_check_config.py`,
  given to a written program as `sample_grasp_pose` by the same class.
  Tests: `tests/test_capx_top_grasp_pose.py` and
  `tests/test_capx_franka_api_with_fixes.py`. No file of CaP-X is edited.
  Contact-GraspNet's server is still started by the settings file, but the
  grasp no longer comes from it.
- Measured effect: the reference program completed 31 of 31 trials (17 of 31
  with CaP-X's grasp planner on the same morning).
- Its limit: it fits an object that stands flat, is narrower than the open
  gripper and can be reached from above. It does not replace a grasp planner
  for other shapes.
- Reported to CaP-X: not yet.
- Measurements: [the straight-down grasp](#repair-grasp).

**Repair 3: one rule in the prompt.**

- What was wrong: CaP-X's prompt for the task has six "Key rules"; none says
  what to do after the cube is released. CaP-X's own reference program moves
  the gripper 0.1 m straight up at that point. The programs GPT-OSS-20B wrote
  went to the home pose instead, 23 of 32 of them straight from the release.
  `home_pose()` moves all seven joints at once, so the hand does not rise
  first: in the one run that measured it, that move knocked 6 of 7 well-placed
  cubes off the green cube.
- What the repair does: one line is added as the last of CaP-X's Key rules:
  "After releasing the cube, retract the gripper straight up (at least +0.1m
  in Z) before any other motion." It reaches CaP-X through the settings
  file's `prompt`, the place CaP-X provides for it
  (`capx/envs/tasks/base.py:106-110`).
- Where it is: `RETRACT_RULE` and `prompt_with_retract_rule` in
  `scripts/capx_stack_check_config.py`; as a change to CaP-X's own task file
  in `issues/capx-task-prompt-retract-after-release.patch`. Tests:
  `tests/test_capx_stack_check_config.py` and `tests/test_capx_prompt_patch.py`.
- Measured effect: 9 and 10 of 10 with the rule, 6 and 3 of 10 without it.
  All 22 programs of the first four runs with the rule moved the gripper up
  first, and no cube was knocked off.
- Reported to CaP-X: no report is open. A draft is in
  `issues/capx-task-prompt-retract-after-release.md`.
- Measurements: [what the hand does at each move](#cause-home-pose) and
  [the rule](#repair-prompt-rule).

**Repair 4: the question to the joint solver.**

- What was wrong: CaP-X's `goto_pose` asks its inverse-kinematics solver
  (the server that turns a point for the hand into angles for the arm's
  seven joints) once per point and hands it the previous answer. Given a
  previous answer, the solver moves a joint at most 0.435 or 0.522 rad away
  from it. When a point needed a larger step, the one answer left the hand
  beside the point: 15 of 60 points were 1 mm or more off, up to 57.6 mm.
  A far cube needs the arm stretched, which is a large step of the elbow, so
  far cubes are hit. The one lost trial of the 9-of-10 run shows the same
  signs (a cube 0.715 m from the robot's base, all joints at their target,
  the hand 27 mm beside the point); that trial itself was not measured with
  the solver's lines.
- What the repair does: `goto_pose` asks again, with CaP-X's own function
  for that (`solve_ik_with_convergence`), up to 15 times, until the answer no
  longer changes. When there is no previous answer it gives the solver the
  joints the arm holds, as CaP-X does for its LIBERO tasks.
- Where it is: `issues/capx-goto-pose-repeat-solver.patch`, a change to
  CaP-X's `capx/integrations/franka/control.py`. It is the only place where
  this workshop changes CaP-X itself. `scripts/capx_solver_patch_in_ryzers.sh`
  applies it inside a run's container when the run is started with the word
  `solver-patch`; the image stays as built. Tests:
  `tests/test_capx_solver_patch.py` and, inside the image,
  `scripts/capx_patched_goto_pose_check.py`.
- Measured effect: every answer of the solver put the hand on the point (0
  of 122 points off). Stacked: 10 and 10 of 10. No gain in stacked trials is
  claimed against the 9 and 10 of 10 before it; ten trials cannot show one.
- Reported to CaP-X: [issue 41](https://github.com/capgym/cap-x/issues/41).
- Measurements: [why the hand misses a point](#cause-solver) and
  [the repair](#repair-solver).

**How a run switches the repairs on.** From the workshop folder:

```bash
bash scripts/capx_cubes_gemini_writer_gemma_pictures.sh 10 918 gpt-oss-fixes solver-patch
```

The kind of run `gpt-oss-fixes` brings repairs 1 to 3; the word
`solver-patch` adds repair 4. The numbers are the trials and the time limit
in seconds.

**Found on the way and not repaired in CaP-X.** None of these is reported to
CaP-X's authors yet, and neither are repairs 1 and 2.

- The first picture of a trial is older than the simulator (the 11.5 mm
  above). This workshop's two functions renew the picture themselves; CaP-X
  is unchanged (`capx/envs/simulators/robosuite_cubes.py:112` and `:133-136`).
- CaP-X reads the cube's orientation from the simulator in the wrong order
  (x, y, z, w read as w, x, y, z; `robosuite_cubes.py:165-169`). The position
  is not affected.
- CaP-X keeps the best of SAM 3's masks whatever its score
  (`control.py:179-182`). One measurement of 4 December lay 0.32 m off;
  whether a low-scored mask caused it is not verified.
- CaP-X's motion to a point ends when the joints are together within
  0.02 rad of their target, with the hand still up to 7 mm from the point;
  the arm covers the rest while the gripper closes. No lost trial was traced
  to it.
- CaP-X keeps the solver's last answer from one trial to the next. With
  repair 4 each trial's first point was still reached in 20 of 20.
- The solver alone still misses 6 of 490 targets (hand turned 45 degrees,
  0.60 to 0.70 m from the robot's base). None occurred in the robot runs.

### Shipped settings that need a model from a hosted service

Not run with the local models of the tables below. The first settings file
was run later with a hosted program writer; see
[Several turns with picture comparison](#several-turns-with-picture-comparison-4-and-5-december-2026).

- `franka_robosuite_cube_stack_multiturn_vdm.yaml`,
  `franka_robosuite_cube_stack_multiturn_vdm_reduced_api.yaml`,
  `franka_robosuite_cube_stack_multiturn_vdm_reduced_api_skill_lib.yaml`: they
  set `use_img_differencing: true`, and CaP-X stops unless the model that
  compares the pictures is in its fixed list of hosted models
  (`capx/envs/trial.py:698-701`, list `VLM_MODELS` in
  `capx/llm/client.py:32-45`).
- `franka_robosuite_cube_stack_multiturn_vf.yaml`: it sets
  `use_visual_feedback: true`, and CaP-X sends pictures only to a
  program-writing model from that same list (`capx/envs/trial.py:233`). With
  GPT-OSS-20B no picture would be sent.

### Runs of 4 December 2026, from this workshop

Each run is 10 trials with the README's flags `--total-trials 10
--num-workers 1`. "Time" is the line "Elapsed time" of the same `summaries.txt`.
The log of each run is `~/.cache/stack-memory-agent-test/logs/<job>.log`.

CaP-X's own human-written reference program (`--use-oracle-code True`, no
language model):

| What finds the cubes | Settings file | Stacked | Time | Job |
|---|---|---|---|---|
| The simulator's own values | `franka_robosuite_cube_stack_privileged.yaml` | 10 of 10 | 50.83 s | `capx-privileged-reference-1796383111` |
| SAM 3 | `franka_robosuite_cube_stack.yaml` | 8 of 10 | 283.62 s | `capx-sam3-reference-1796383228` |
| OWLv2 and SAM 2 | `franka_robosuite_cube_stack_sam2.yaml` | 5 of 10 | 325.41 s | `capx-sam2-reference-1796383548` |

Added on 6 December 2026: the first row differs from the other two in more
than what finds the cubes. With the simulator's own values CaP-X also uses no
grasp planner (the grasp is the cube's center with the gripper straight down)
and gives fixed sides of 0.05 m for both cubes
(`capx/integrations/franka/control_privileged.py:79-88` and `:106-109`). See
[Why CaP-X's cube position is off](#why-cap-xs-cube-position-is-off-and-changes-although-sam-3-finds-the-cube-6-december-2026).

GPT-OSS-20B on this computer writes the program:

| What finds the cubes | Settings file | Stacked | Time | Job |
|---|---|---|---|---|
| The simulator's own values | `franka_robosuite_cube_stack_privileged.yaml` | 9 of 10 | 247.06 s | `capx-privileged-model-1796384980` |
| SAM 3 | `franka_robosuite_cube_stack.yaml` | 2 of 10 | 492.26 s | `capx-sam3-model-1796384461` |
| OWLv2 and SAM 2 | `franka_robosuite_cube_stack_sam2.yaml` | 1 of 10 | 516.96 s | `capx-sam2-model-1796383900` |
| SAM 3, several turns | `franka_robosuite_cube_stack_multiturn.yaml` | 2 of 10 | 717.42 s | `capx-multiturn-model-1796385257` |
| SAM 3, function set `FrankaControlApiReduced` | `franka_robosuite_cube_stack_reduced_api.yaml` | 5 of 10 | 859.27 s | `capx-reduced-api-model-1796386002` |
| SAM 3, function set `FrankaControlApiReducedExampleless` | `franka_robosuite_cube_stack_reduced_api_exampleless.yaml` | 1 of 10 | 947.45 s | `capx-reduced-api-exampleless-model-1796386889` |

The first four settings files give the model CaP-X's function set
`FrankaControlApi`. CaP-X also reports a "code generation success rate", the
share of the ten programs that ran without an error:

- 1.000 in each of the first four runs.
- 0.900 with `FrankaControlApiReduced`: one program stopped with an error.
- 0.300 with `FrankaControlApiReducedExampleless`: seven programs stopped with
  an error. The errors, from the run's log: two wrong array shapes
  (`IndexError`), one more wrong array shape (`ValueError`), two names the
  model used that do not exist (`NameError`: `get_object_pose`, `get`), one
  request that the SAM 3 server refused (HTTP status 422), and one "Failed to
  locate red cube" raised by the program itself.

### Earlier runs of the same setups, 3 and 4 December 2026

Run before this workshop existed, with the same image and the same commands.
Their folders are kept under
`third_party/Ryzers/packages/robotics/capx/outputs/earlier-runs-2026-12-03-04/`.
Whether two runs of one setup start from the same ten cube layouts is not
verified.

| Program by | What finds the cubes | Stacked then | Stacked now |
|---|---|---|---|
| Reference program | The simulator's own values | 10 of 10 | 10 of 10 |
| Reference program | SAM 3 | 5 of 10 | 8 of 10 |
| Reference program | OWLv2 and SAM 2 | 5 of 10 | 5 of 10 |
| GPT-OSS-20B | SAM 3 | 1 of 10 | 2 of 10 |
| GPT-OSS-20B | OWLv2 and SAM 2 | 3 of 10 | 1 of 10 |
| GPT-OSS-20B | SAM 3, several turns | 2 of 10 | 2 of 10 |

### Several turns with picture comparison, 4 and 5 December 2026

Settings file `franka_robosuite_cube_stack_multiturn_vdm.yaml`; SAM 3 finds
the cubes. What these runs mean is in [RESEARCH.md](RESEARCH.md), Finding 6.

- The programs are written by `gemini-3.1-flash-lite` on Google's free tier.
  The requests go through the relay `scripts/picture_request_relay.py`, which
  holds the key.
- The picture comparison is answered by Gemma 4 E4B on this computer
  (llama.cpp, thinking off). CaP-X accepts only a name from its fixed list
  for that model, so the option names `google/gemini-3.1-pro-preview` and
  gives the local server's address. CaP-X's `summaries.txt` therefore shows
  that name; the run's `record.txt` names the server that answered.
- Scripts: `scripts/capx_cubes_gemini_writer_gemma_pictures.sh` on the
  computer, `scripts/capx_cubes_gemini_writer_in_ryzers.sh` in the container.
  The logs of these runs are in `runs/<run folder>/` on this computer, not in
  the repository and not under `~/.cache/stack-memory-agent-test/logs/`.

| Run | Settings | Stacked | Average reward | Time | Run folder |
|---|---|---|---|---|---|
| 4 December, 20:10 | CaP-X's file unchanged; Gemma with 121 tokens per picture | 3 of 10 | 0.316 | 567.44 s | `capx-gemini-writer-gemma-pictures-20261204-201031` |
| 5 December, 09:05 | With the position check; Gemma with 576 tokens per picture; one trial, run first to time it | 1 of 1 | 1.000 | 150.99 s | `capx-position-check-20261205-090500` |
| 5 December, 09:07 | The same, ten trials | 9 of 10 | 0.911 | 859.23 s | `capx-position-check-20261205-090739` |

The position check (`scripts/capx_stack_check_config.py`, kind
`position-check`) writes a settings file from CaP-X's own when a run starts;
CaP-X is not edited. It adds seven lines to the first prompt that every
program must end with: they move the arm home, measure both cubes with
`get_object_pose` and print the height of the red cube's center above the
green cube's, their horizontal distance and the verdict STACKED (at least
0.02 m above and at most 0.04 m apart) or NOT STACKED. The prompt after each
turn tells the writer to answer "finish" only on the verdict STACKED.

In the ten trials of 5 December:

- CaP-X reports 3.7 programs per trial on average (3.9 on 4 December) and a
  "finish" answer in 9 trials (also 9 on 4 December, 6 of them with the cubes
  not stacked).
- 36 of the 37 programs end with the check lines unchanged. 12 programs
  stopped with an error: 6 "too many values to unpack", 4 "name 'np' is not
  defined", 2 "attempt to get argmax of an empty sequence" from the grasp
  sampler.
- Trial 2 failed: nine programs, no "finish", ended at the simulator's step
  limit.
- The relay logged 46 answered requests to Google and no refusal (4 December:
  48 answered, 3 refused and sent again).

The same check lines at the end of a fixed program, with no model asked
(`--use-oracle-code True`, kinds `measure` and `measure-beside`), 4 December
2026:

| Program | Stacked | Time | Run folder |
|---|---|---|---|
| CaP-X's reference program | 6 of 10 | 211.11 s | `capx-position-measure-20261204-222302` |
| CaP-X's reference program | 9 of 10 | 218.88 s | `capx-position-measure-20261204-223325` |
| The reference program changed to set the red cube down beside the green cube | 0 of 5 | 127.75 s | `capx-position-measure-beside-20261204-222656` |
| The same | 0 of 5 | 124.64 s | `capx-position-measure-beside-20261204-223712` |

The first and the third run of this table, with one further single trial of
the reference program (not stacked, `capx-position-measure-20261204-222147`),
gave the 16 trials from which the two limits were set. The second and the
fourth run, 15 trials, were made after that: the check's verdict was the same
as CaP-X's "task completed" in every one. What the check printed is in the
next section.

<a id="position-check-printed"></a>
### What the position check printed on fixed programs, 4 December 2026

The check prints one line at the end of a program, for example:

    STACK CHECK: the red cube center is 0.045 m above the green cube center; horizontal distance 0.015 m; verdict: STACKED

What it printed in the four runs of fixed programs in the table above and in
the one further single trial. "Stacked" is CaP-X's own "task completed",
which it takes from the simulator.

| Trials | What CaP-X reported | Red center above green center | Horizontal distance of the centers |
|---|---|---|---|
| 16 trials used to set the limits | 6 stacked | +0.040 to +0.052 m | 0.008 to 0.026 m |
| | 10 not stacked | −0.009 to −0.002 m | 0.060 to 0.223 m |
| 15 further trials, run after the limits were set | 9 stacked | +0.041 to +0.057 m | 0.002 to 0.015 m |
| | 6 not stacked | −0.010 to −0.007 m | 0.081 to 0.341 m |

- The limits: the verdict is STACKED when the red center is at least 0.02 m
  above the green center and the two centers are at most 0.04 m apart
  horizontally. Each limit lies about in the middle of the gap that the
  first 16 trials left.
- In the 15 further trials the verdict was the same as CaP-X's "task
  completed" every time.
- The ten trials of the changed program (five in each group of the table)
  all read −0.010 to −0.002 m, with the centers 0.060 to 0.216 m apart. That
  the red cube lay beside the green one in them is taken from the program
  and these distances; their videos were not looked at.
- A trial of a fixed program took about 17 seconds (the first of a run 27 to
  28).
- Not measured: what the check prints while the gripper still holds the red
  cube above the green cube (by its numbers it could call that STACKED), and
  what it prints when SAM 3 does not find a cube after the program (not seen
  in these 31 trials).

<a id="position-check-run-detail"></a>
### The runs with the position check, program by program, 5 December 2026

What the single programs did in the runs with the position check and a
program writer: the single trial of 09:05 and the ten trials of 09:07 (11
trials, 41 programs), and one further single trial with three rules added to
the prompt. The writer is Gemini 3.1 Flash-Lite, the pictures are described
by Gemma 4 E4B. These runs were made before the repairs of 6 December: the
cube position and the grasp are CaP-X's own.

**The ten trials.**

- Each of the nine "finish" answers followed a check line with the verdict
  STACKED, and CaP-X counted each of these trials as completed.
- In trials 3, 4 and 7 the first program stacked the cubes. The six other
  successful trials needed two to six programs.
- The single trial run first stacked on its fourth program, with 5 requests
  to Google.

**The one failed trial (2).** Nine programs, three of them stopped by an
error, the last one cut off by the simulator's step limit. Every check line
said NOT STACKED (centers 0.060 to 0.166 m apart) and the writer never
answered "finish". All 301 frames of the trial's video were looked at; the
programs are numbered 1 to 9:

- Programs 4 and 6 carried the red cube to the green cube and lost it there.
  In program 4 the red cube sat off-center on the green cube with the
  gripper open for four frames and came off in the frame in which the arm
  left for its home pose; SAM 3's position of the green cube was 0.046 m
  further on afterwards. In program 6 the red cube came off while the
  gripper opened.
- Programs 7 and 8 closed the gripper without taking the red cube along. The
  cube stayed on the table against the green cube (its measured position
  changed by less than 0.01 m) while the empty gripper went to the green
  cube and opened. Why the two grasps took no cube along was not determined.
- Program 8 measured the green cube after the grasp, with the arm in the
  camera's view: 0.040 to 0.043 m away from the readings before and after.
- What the writer's programs do differently from CaP-X's reference program:
  they place with the fixed orientation "gripper straight down" and not with
  the grasp's orientation, so the hand turns with the cube in it (by 63 and
  46 degrees in programs 4 and 6, of which 24 and 10 degrees are tilt,
  computed from the printed grasp orientations); they do not lift the cube
  after the grasp; they do not move up after opening the gripper. Whether
  these three differences cause the losses was not tested.

**Why programs stopped.** The 13 stopped programs of the 11 trials, read from
CaP-X's record of each trial:

| Programs | What stopped them | Where |
|---|---|---|
| 4 | `name 'np' is not defined` | The first program of trials 1, 2, 8 and 9 of the ten-trial run. Each stopped after `close_gripper`, with the gripper closed on the red cube |
| 2 | `sample_grasp_pose` found no grasp ("argmax of an empty sequence", `capx/integrations/franka/control.py:393`) | The second program of trials 2 and 9, each directly after an `np` error |
| 6 | "too many values to unpack": the program takes two values from `get_object_pose`, which returns three | Trials 1, 2, 5 and 6, first to fifth program |
| 1 | The simulator's step limit | Trial 2, ninth program |

- The `np` error comes from the check lines of this workshop. They begin
  with `import numpy as np` and stand at the program's end, and the writer
  then leaves the import out at the top. In the six runs with CaP-X's
  settings unchanged (20 trials, 56 programs, no check lines) no program
  stopped on `np` and none found no grasp.
- Tested without the robot: CaP-X's first prompt of the ten-trial run was
  sent to the writer 20 times as it was, and 20 times with one sentence
  added before the check lines ("every program you write must begin with the
  line import numpy as np as its very first line"), taking turns, with the
  settings CaP-X sends. Each returned program was parsed, not run.

  | First prompt | Programs | Use `np` before importing it | Begin with the import |
  |---|---|---|---|
  | As in the run of the morning | 20 | 10 | 3 |
  | With the sentence on the first line | 20 | 0 | 20 |

  The sentence is now in the first prompt of both kinds of run that have a
  writer (`FIRST_PROMPT_ADDITION` in `scripts/capx_stack_check_config.py`).
  The check lines keep their own import. The 40 requests took two minutes;
  Google refused 14 tries and the relay sent each again.
- Not shown by this test: a robot trial with the new sentence has not been
  run. Whether the two missing grasps go away with the `np` error is not
  tested either; they are counted with it here only because each followed
  one directly.
- The unpack error is the writer's own: with CaP-X's settings unchanged it
  stopped 8 of the 39 programs of the ten-trial run of 4 December. Nothing
  was changed for it.

**Three rules for moving the cube in the first prompt, one trial.** The kind
of run `position-check-rules` of the same script adds three rules to the
first prompt, the three steps named above for the failed trial 2: lift the
cube 0.2 m after the grasp, place with the grasp's orientation, move the
gripper 0.1 m up after opening it. All else is the run with the position
check.

- The trial stacked on its third program (CaP-X: 127.87 seconds; 4 requests
  to Google).
- All three programs hold the three steps.
- Programs 1 and 2 lost the red cube during the lift. In the trial's video
  the cube is in the closed gripper above the table in frames 20 and 74 and
  on the table in frames 21 and 76. The arm then went to the green cube with
  an empty gripper (check lines: centers 0.152 and 0.115 m apart). In the
  frames before the loss the cube sits turned between the fingers. Why it
  fell was not determined.
- Program 3 carried the cube over, set it down and moved up; the check read
  0.058 m above and 0.026 m apart.

Set beside the 11 trials without the rules, counted per program:

| | Without the rules | With the rules |
|---|---|---|
| Trials stacked | 10 of 11 | 1 of 1 |
| Programs | 41 | 3 |
| Stopped with an error or by the step limit | 13 | 0 |
| Ran to the check line | 28 | 3 |
| Of these, verdict STACKED | 10 | 1 |

- One trial decides nothing: three programs stand against 41.
- The three steps are not what the successful programs have in common. Of
  the ten programs that stacked without the rules, seven did not lift the
  cube after the grasp.
- Four programs without the rules already held all three steps (trial 1 of
  the ten-trial run, programs 2 to 5; the lift was 0.2 m once and 0.1 m
  three times). One stopped with an error, two left the centers 0.095 and
  0.085 m apart, one stacked. Together with the rules trial that is two
  stacks in six such programs that ran to the check; the other programs
  stacked in 9 of 25.
- So the results show no gain from the rules. They show that the writer
  follows them, and a loss the rules do not address: the cube falling out of
  the gripper during the lift.

Which program holds which step was read from its `goto_pose` calls by the
agent that wrote this section. A run of ten trials with the rules was not
made (the user's decision of 5 December 2026). The video and the frame
sheets are in `runs/capx-position-check-rules-20261205-105607/` on this
computer.

**The cube lost at the lift: looked for in the stored numbers, not found.**
For the 26 programs of the 11 trials without the rules that printed a grasp
and a check line, the grasp CaP-X chose was set beside what became of the
red cube:

| What became of the red cube | Programs | Tilt of the grasp against "straight down", median (range) | Grasp point from the cube's measured center, sideways / below, median |
|---|---|---|---|
| Stacked | 10 | 21.9° (4.2° to 23.5°) | 13 mm / 11 mm |
| Set down beside the green cube | 6 | 21.2° (2.5° to 24.4°) | 18 mm / 14 mm |
| Stayed where it was (moved less than 20 mm) | 4 | 17.4° (4.5° to 25.5°) | 14 mm / 12 mm |
| Ended somewhere else | 2 | 14.4° (9.0° to 14.4°) | 10 mm / 21 mm |
| Not stacked, no measurement of the cube before the grasp | 4 | 30.7° (21.6° to 38.1°) | – |

- The three programs of the trial with the rules had the same tilt (20.6°,
  21.2° and 21.2°); the first two lost the cube, the third stacked.
- Neither the tilt nor the place of the grasp on the cube separates the
  programs that stacked from those that left the cube behind. So the cube is
  also left behind without the rules (4 of these 26 programs), and the lift
  of the rules is not shown to be the cause.
- Not measured in these runs: where the fingers touch the cube when the
  gripper closes, and whether the arm arrives where the program sends it.
  Both were measured on 6 December for programs with one program per trial
  (the sections below); the runs with several turns were not repeated with
  the repairs that followed.

<a id="picture-model-tests"></a>
### The two picture models asked about saved pictures, 4 and 5 December 2026

Both tests ask a picture model about pictures that CaP-X saved in the runs
above and whose truth is known. No robot runs for them. What the results
mean is in [RESEARCH.md](RESEARCH.md#finding-6-a-picture-models-verdict-cannot-decide-when-the-stacking-is-finished), Finding 6. The scripts and
all answers are kept on this computer in `runs/picture-judge-20261204/` and
`runs/picture-compare-20261205/`, not in the repository.

<a id="picture-model-alone"></a>
**CaP-X's own request on the last pictures of the ten trials of 4 December.**
The request is the one a run sends: the writer's first prompt, CaP-X's
question (taken from its own source file), the picture before a program and
the picture after it. It was put on the last pair of pictures of each of the
ten trials, three times each. That makes 15 answers for the five trials that
ended with the red cube beside the green cube (4, 5, 8, 9 and 10; the
"beside" trials), 6 for the two trials with the cubes apart (1 and 3) and 9
for the three stacked trials (2, 6 and 7). An answer is a description; each
was read by the agent that wrote this section, not by a second judge.

| Model and request | Says "on top" for a cube lying beside (of 15) | Says "on top" for cubes apart (of 6) | Recognises a real stack (of 9) | Right answers (of 30) |
|---|---|---|---|---|
| Gemma 4 E4B, CaP-X's request, 121 tokens per picture (as in the run) | 13 | 0 | 8 | 16 |
| The same with 576 tokens per picture | 13 | 0 | 7 | 15 |
| 576 tokens, both pictures placed before the text | 6 | 3 | 6 | 18 |
| 576 tokens, pictures before the text, thinking on | 11 | 2 | 9 | 17 |
| 576 tokens, the current picture only, with a short question of our own | 11 | 2 | 9 | 17 |
| Gemini 3.1 Flash-Lite, CaP-X's request (asked on 5 December) | 9 | 0 | 9 | 21 |

- The question of our own asked whether the green cube's top face is
  covered, whether the red cube rests on the table or on the green cube, and
  for a last line "STACKED" or "NOT STACKED".
- Every variant of Gemma lands between 15 and 18 right answers of 30. Each
  change moves the errors: the pictures-first order halves the wrong "on
  top" for a cube lying beside, and starts calling cubes that are far apart
  "on top".
- The same picture gets different answers when asked again.
- Thinking costs time: about 14 seconds per answer against about 5.
- Gemini's nine wrong answers are all three answers for each of the beside
  trials 4, 5 and 9 ("placed on top of the green cube"). For the beside
  trials 8 and 10 it wrote "next to" or "adjacent" in all six.
- Gemini was first asked on 4 December, with 58 requests: the 30 of the
  table and one on each of the 28 earlier picture pairs of the trials.
  Google's daily limit of 500 requests for this model ended that test after
  34 requests: trials 1 to 6 in full and the first three picture pairs of
  trial 7. The row of the table is the repeat of 5 December on the last
  pairs, in which all 30 requests were answered. For the six trials asked in
  full on both days the verdicts were the same. The earlier picture pairs
  were not asked again (Gemini had answered 16 of the 28 before the limit),
  and no table counts them.

**Picture detail.**

- llama.cpp gives Gemma 4 between 40 and 280 tokens per picture unless told
  otherwise (`tools/mtmd/clip.cpp:1443`). CaP-X's picture of 512 by 512
  pixels then takes 121 tokens (measured: 123 prompt tokens with the two
  markers around a picture). The robot run of 4 December used this default.
- Google names 70, 140, 280, 560 and 1120 as the supported budgets. With 560
  (`--image-min-tokens 560 --image-max-tokens 560`) llama.cpp enlarges the
  picture to 1152 by 1152 pixels and it takes 576 tokens (measured: 578).
  All of a picture's tokens must fit into one batch, so the server needs
  `-ub 1024`; without it, it aborts on the first picture. The host script of
  this workshop now starts Gemma this way.
- The enlargement is interpolation and adds no detail. CaP-X renders 512 by
  512 pixels, fixed in its code
  (`capx/envs/simulators/robosuite_base.py:57-58`).

**What the picture itself shows.** The camera (`robot0_robotview`,
`robosuite_base.py:53`) looks down on the table at an angle. A red cube that
stands on the green cube hides it; a red cube beside it does not. Green
pixels visible in a trial's last picture, as a share of its first picture:

| What the last picture shows | Trials | Green pixels still visible |
|---|---|---|
| Red cube stacked on the green cube | 2, 6, 7 | 32 %, 50 %, 13 % |
| Red cube beside the green cube | 4, 5, 8, 9, 10 | 120 %, 101 %, 90 %, 94 %, 123 % |
| Cubes apart | 1, 3 | 101 %, 88 % |

**Google's guide for Gemma 4, set beside what CaP-X sends.**

- Sampling (temperature 1.0, top-p 0.95, top-k 64): met. The server reports
  these as its defaults, read from the model file, and CaP-X sends
  temperature 1.0.
- "Image content before the text": not met. CaP-X sends the writer's whole
  first prompt before the pictures: 388 words in trial 5, with the list of
  robot functions and the line "ONLY write the executable Python code". Then
  comes the question, then the two pictures (`capx/envs/trial.py:347-363`).
  The request is fixed in CaP-X's code; changing its order would need a
  program between CaP-X and the model server that rewrites each request.
- Thinking: a switch in the guide. It was off in the run.
- Token budget: see "Picture detail" above.
- The guide gives no advice on how to word a question about where objects
  are.

<a id="picture-models-compared"></a>
**A direct question about one picture, both models, 5 December.** "Is the
red cube on the green cube?" was asked of both models on 38 pictures whose
truth is known:

- the last picture of each of the ten trials of 4 December (truth: CaP-X's
  "task completed"; 3 stacked, 7 not);
- every picture that a program of the 11 trials of 5 December without the
  rules left after printing a check line (28 pictures; truth: the check's
  verdict; 10 stacked, 18 not).

All 38 were also looked at on one sheet, and each picture shows what its
truth says. Each picture was asked three times, which makes 114 answers per
model. The request was the picture followed by the question of our own
described above. Gemma 4 E4B ran on this computer as the host script starts
it: llama.cpp, thinking off, token budget 560. Gemini 3.1 Flash-Lite was
asked through Google's API with no setting of its own changed. Both got
temperature 1.0, as CaP-X sends it.

| Pictures | Answers | Gemma 4 E4B right | Gemini 3.1 Flash-Lite right |
|---|---|---|---|
| Stacked | 39 | 39 | 39 |
| Not stacked, 4 December (five beside, two apart) | 21 | 4 | 21 |
| Not stacked, 5 December, centers up to 0.10 m apart | 42 | 11 | 42 |
| Not stacked, 5 December, centers further apart | 12 | 11 | 12 |
| All | 114 | 65 | 114 |

- Gemma wrote STACKED in 88 of its 114 answers; 39 were due. It is right
  where the cubes are stacked or far apart. In 45 of its 49 wrong answers it
  wrote both that the top face of the green cube is visible and that the red
  cube rests on the green cube.
- Gemma answered right three times out of three for 19 of the 38 pictures
  and never for 13; Gemini answered right three times for all 38.
- Seven of Gemma's answers put the verdict at the end of a sentence's line
  and not on a line of its own. They are counted here by their last words.
  Counted strictly by the last line Gemma has 61 right, 46 wrong and 7
  without a verdict.
- The same question on the ten pictures of 4 December gave Gemma 17 of 30
  the day before and 13 of 30 this time.
- Seconds per answer, median and longest: Gemma 0.7 and 2.2, Gemini 1.3 and
  35.9. Over the 144 requests to Google of 5 December (these 114 and the 30
  with CaP-X's request) Google refused 49 tries with "too many requests"
  (HTTP 429) and left one without an answer for 30 seconds. The relay sent
  each again and all 144 were answered.
- The last pictures of the beside trials 4, 5 and 9 are among the 38. To
  CaP-X's request Gemini called the cube "on top" in all nine answers for
  them; asked the direct question about that one picture, it answered NOT
  STACKED in 9 of 9.

What these tests do not cover: one camera view, one wording of the direct
question, one compressed version of Gemma (`Q4_0`), Gemini with its default
settings, and no second judge for the descriptions.

### Where a trial of the reference program is lost, 5 December 2026

Question: at which step does a trial of CaP-X's reference program fail when
SAM 3 finds the cubes? A new kind of run, `measure-truth`
(`scripts/capx_stack_check_config.py`), runs the reference program unchanged
and prints, after eight of its steps and after the check, where the simulator
itself has both cubes and the gripper (the same values robosuite's success
check reads, `robosuite/environments/manipulation/stack.py:284-285`).
`scripts/capx_truth_report.py` reads the run's log and sets those values
beside what SAM 3 and the grasp planner printed. No model is asked; nothing of
CaP-X is edited. Not yet in RESEARCH.md.

| Run, 5 December | Kind | Completed | CaP-X's elapsed time | Run folder |
|---|---|---|---|---|
| 23:33:16 to 23:34:13 | `measure-truth`, one trial, run first to time it | 1 of 1 | 51.49 s | `capx-position-measure-truth-20261205-233316` |
| 23:35:07 to 23:38:41 | `measure-truth`, ten trials | 4 of 10 | 207.28 s | `capx-position-measure-truth-20261205-233507` |
| 23:40:19 to 23:43:58 | `measure` (the same program without truth lines), ten trials, as the control | 5 of 10 | 212.70 s | `capx-position-measure-20261205-234019` |

A first one-trial run (`capx-position-measure-truth-20261205-232512`) used an
earlier form of the helper that read CaP-X's observation instead of the
simulator. Its truth lines are wrong for that reason (see the first point
below) and are not used; the reader refuses them.

**How often the reference program completes the task.** Counted with the
reader over every run of the fixed reference program with the check lines:
on 4 December 0 of 1, 6 of 10, 9 of 10, 0 of 1 and 0 of 1 (15 of 23 trials);
on 5 December the three runs of the table (10 of 21). Together 25 of 44. The
two ten-trial runs without check lines further up gave 5 and 8 of 10. The 9
of 10 is the best of six ten-trial runs (4, 5, 5, 6, 8, 9), not the program's
rate. The start-up lines of the 9-of-10 run and of tonight's control are the
same, the image is the same (`ryzerdocker:latest`, built 3 December), and the
cubes start at other places in every run.

**The truth lines do not change a trial.** The helper only reads values
(`capx/envs/simulators/robosuite_cubes.py:195-219`), and the control without
them completed 5 of 10 where the run with them completed 4 of 10.

**What the ten trials with truth lines show** (distances in millimeters,
"sideways" is the horizontal distance, from the reader's report on
`runs/capx-position-measure-truth-20261205-233507/container.log`):

- CaP-X's observation is not the simulator's present state. When the grasp is
  chosen, the observation has both cubes 11 to 12 mm higher than they are, in
  all ten trials: CaP-X places the cubes 1 cm above the table and lets them
  fall with simulator steps that do not refresh the observation
  (`robosuite_cubes.py:112`, `:133-136`). The camera picture belongs to the
  same observation; the measurement of 6 December (next section) confirmed
  that the picture SAM 3 gets first shows the cubes before they settled.
- In the three points that follow, "SAM 3's" center and side are the center
  and sides of the box that CaP-X fits around the points under SAM 3's mask.
  The measurement of 6 December (next section) showed that the error and its
  changes come from that box fit, not from SAM 3's mask.
- SAM 3's center of a cube, at the start: 6 to 12 mm sideways and 14 to 24 mm
  above the true center, in every trial. For the green cube while the gripper
  holds the red cube: 8 to 12 mm sideways. No measurement was far off in this
  run. (In the one failed trial of the 9-of-10 run of 4 December that second
  measurement of the green cube lay 0.32 m from the first and 0.16 m higher,
  `runs/capx-position-measure-20261204-223325/container.log:557` and `:575`.)
- SAM 3's third side length, which the program takes as a cube's height: 36
  to 67 mm for the green cube (true 50), 31 to 49 mm for the red cube (true
  40). In the six trials in which the hand reached the place with the cube in
  it, the red cube's center was then 41 to 70 mm above the green cube's
  center; resting on the green cube it is 45 mm above. No trial was lost by
  the height.
- The grasp the planner chose: 2 to 19 mm sideways from the red cube's center
  in nine trials and 35 mm in one; tilted 6 to 31 degrees against straight
  down in nine trials and 66 degrees in one.
- The arm does not arrive where it is sent. At the grasp the gripper was 3 to
  20 mm sideways and between 15 mm below and 22 mm above the commanded point
  (85 mm away in the trial with the 66 degree grasp). After the lift it was up
  to 43 mm below the commanded height.

Where each of the six failed trials was lost:

| Trial | Lost | What the truth lines show |
|---|---|---|
| 1 | At the grasp | On its way the arm pushed the green cube 11 mm. The gripper stopped 13 mm sideways and 33 mm above the red cube's center, tilted 37 degrees, and closed on nothing. |
| 5 | At the grasp | The planner's grasp was 35 mm off the cube's center and tilted 66 degrees. The arm pushed the red cube 48 mm away before the gripper closed. |
| 10 | At the grasp | The gripper arrived 11 mm above the commanded point, 19 mm above the cube's center (22 mm when it had closed), and closed above the cube. |
| 7 | While carrying | The cube was grasped and lifted 184 mm. When the hand reached the place, the cube lay on the table 54 mm from where it had started. The gripper was tilted 34 degrees at the grasp. |
| 6 | At placing | The cube was let go 20 mm sideways from the green cube's center, slid to 26 mm when the gripper opened (the green cube's half side is 25 mm), and fell when the hand moved up. SAM 3's 12 mm error on the green cube is part of the 20 mm. |
| 2 | After stacking | The cube lay on the green cube, 6 to 8 mm off its center, and the simulator said "completed" after the gripper opened and after the hand moved up. At the end of the program it lay on the table. In between the only arm motion is `home_pose()` of this workshop's check lines; whether that motion hit the cube is not determined (the trial's video would show it). The hand's "move up" had ended 80 mm sideways of the cube, tilted 50 degrees. |

In this run the four completed trials had the gripper tilted 10 to 17 degrees
when it arrived at the grasp; four of the six failed trials had it tilted 30
to 47 degrees. That is one run of ten trials. The planned tilt, the only tilt
known for the other runs, does not separate completed from failed trials
there.

Not measured: how often the check's `home_pose()` costs a trial. Why the same
program completes 10 of 10 with the simulator's own cube positions was read
on 6 December: that setup takes neither the cube's place nor the grasp from
the camera (next section).

<a id="cause-box-fit"></a>
### Why CaP-X's cube position is off and changes although SAM 3 finds the cube, 6 December 2026

Question: where do the error and the changes of the cube position come from
that CaP-X computes with SAM 3?

How CaP-X gets the position (`capx/integrations/franka/control.py:156-182`
and `:239-277`): it asks SAM 3 for the object by name, keeps the mask with
the highest score, takes the depth picture's points under the mask, drops
outlying points (`remove_statistical_outlier`), lets open3d fit a box around
the rest (`get_oriented_bounding_box`) and returns the box's center,
orientation and sides.

How it was measured. A new kind of run, `measure-sam3`
(`scripts/capx_stack_check_config.py`), runs the reference program and writes
a record at four moments: the program's start with the picture CaP-X has
then, the start again with the picture renewed, the red cube lifted in the
hand (green cube only), and the end. A record holds the picture and depth
picture CaP-X gives to SAM 3, the best mask of three SAM 3 calls on that same
picture, CaP-X's own answer, and where the simulator has both cubes.
`scripts/capx_sam3_probe_report.py` repeats CaP-X's computation with one part
changed at a time; `scripts/capx_sam3_box_sensitivity.py` moves the points a
little and takes CaP-X's two steps apart. One trial was run
(`runs/capx-position-measure-sam3-20261206-001311`, exit status 0, task
completed); the outputs are `report-corrected.log`, `box-sensitivity-2.log`
and `box-sensitivity-3-start-fresh.log` in that folder. All numbers are
millimeters in the robot-base frame, as center minus the cube's true center
(x y z) and the box's three sides; the red cube's side is 40, the green
cube's 50.

**SAM 3 gives the same answer for the same picture.** In all seven cases
(two cubes at three moments, the green cube with the red one in the hand) the
three best masks were the same pixel for pixel. The best score was 0.742 to
0.941, the second-best mask's 0.051 to 0.071. A call took 2.04 to 2.15 s
(the very first 4.74 s).

**SAM 3's mask lies on the cube.** In the three pictures taken before the
cubes are stacked, every point of the mask lies on the named cube. The mask
holds 2,471 of the red cube's 2,673 picture points, 2,709 of the green
cube's 2,877, and 2,763 of 2,926 with the red cube in the hand; it misses a
strip of one to two pixels along the cube's outline. (A point counts as on
the cube when it is within 2 mm of it.)

**The points under the mask give the cube's center to 1.5 mm in each
direction.** A box along
the cube's own axes around the mask's points (the axes taken from the
simulator, nothing fitted, no point dropped):

| Picture | Center | Sides |
|---|---|---|
| Red cube, start | -0.3 -0.5 +1.4 | 40 40 39 |
| Green cube, start | -0.2 -0.6 +1.5 | 50 50 49 |
| Green cube, red cube in the hand | -0.3 -0.6 +0.8 | 50 50 50 |

**The center of CaP-X's box around those same points is 7 to 17 mm from the
cube's center.** The last
column is the angle between the box's third side, which the reference
program takes as the cube's height, and the vertical:

| Picture | Center | Sides | Angle |
|---|---|---|---|
| Red cube, start | +4.5 -0.7 +5.8 | 64 61 49 | 48 degrees |
| Green cube, start | +11.0 -5.3 +11.5 | 71 52 37 | 50 degrees |
| Green cube, red cube in the hand | +12.2 -3.1 +10.6 | 80 65 45 | 52 degrees |

CaP-X's own printed answers for these pictures, which come from one more
SAM 3 call, were +5.8 -0.6 +6.7 with sides 63 55 48, +11.0 -4.8 +10.9 with
73 55 39, and +12.1 -3.3 +10.7 with 80 65 44.

**The box fit is the step that changes.** The same points give the same box
again. With every point moved at random by 0.001 mm (five draws):

- the dropping of outlying points kept exactly the same points in every draw
  (2,390 of 2,471 for the red cube, 2,526 of 2,709 for the green cube);
- the box fit alone, around the points left after one dropping, gave for the
  red cube a center of x +4.5 to +7.3, z +5.8 to +8.9 and sides of 55 to 64,
  53 to 61 and 45 to 49; for the green cube y -5.7 to -3.0, z +11.5 to +13.3
  and sides of 71 to 81, 52 to 75 and 35 to 43; the angle was 41 to 50
  degrees.

With SAM 3's mask made one pixel smaller and one pixel larger all around, the
green cube's box went from center y -3.7 with sides 73 76 47 to y +0.9 with
sides 81 76 60.

**Why the fit behaves so.** open3d 0.20.0 describes the function as
"Computes the oriented bounding box based on the PCA of the convex hull": the
box's axes are the directions in which the corner points of the points'
outer shell are spread widest. Rebuilt by hand that way, the box had the
same sides as open3d's to 0.000 mm in all twelve fits of the start record.
Of the 2,390 and 2,526 points, 84 and 65 are such corner points. After a move
of 0.001 mm there were 62 to 101, and only 44 to 56 of them were the same
points as before: the cube's faces are flat, so which of their points stick
out is decided by the last digits. Their spread along the three axes was
18.4, 16.4 and 13.6 mm for the red cube and 24.2, 21.4 and 13.6 mm for the
green cube. A cube is equally wide along all its edges, so nothing in its
shape ties these axes to its edges (this sentence is reasoning, not a
measurement). The box comes out turned by 39 to 61 degrees against the
upright cube; a box turned like that around the upper face and two sides is
larger than the cube, and its center lies toward the camera and above the
cube's center.

**Without the fit the same points give the center to 1.5 mm in each
direction, the same every time.** A box along the robot base's axes around the points left after the
dropping gave +0.6 -0.4 +1.5 for the red cube and +1.1 -1.4 +1.5 for the
green cube, identical in all six fits; its vertical side was 38 and 49 (true
40 and 50). This was computed on the saved records only; no trial was run
with it (31 trials were run with it later that day, see
[The reference program with the cube position taken without the box fit](#the-reference-program-with-the-cube-position-taken-without-the-box-fit-6-december-2026)).
open3d's other fit, `get_minimal_oriented_bounding_box`, is no
remedy: for the red cube it gave -0.2 -0.3 +1.5 with sides 38 40 39 in five
fits and in one a box of side 0 that lies 0.65 m away; for the green cube it
gave +10.9 -5.6 +13.6 with sides 34 50 69.

**Two more things add to the error at certain moments.**

- The first picture of a trial is older than the simulator. It shows both
  cubes 11.5 mm above where they are (5,484 of its points lie on the cubes at
  the places the observation stored, 3,226 at the present places). CaP-X's
  answers for it were 6.6 and 8.7 mm above the cube in the picture, so about
  18 and 20 mm above the cube's present center. Cause as found on 5 December:
  CaP-X lets the cubes fall after the reset without renewing the observation.
- When the red cube stands on the green cube, the camera sees little of the
  green cube: SAM 3's mask held 75 points of its upper face and 1,430 of its
  sides, and the dropping removed 159 of the 1,506. CaP-X's answer was +17.0
  -8.5 +1.3 with sides 69 69 15; even the box along the base's axes was
  +15.8 -9.2 +1.1. This concerns the check lines of this workshop, which
  measure both cubes at the end.

**What this does not explain.**

- The one far-off measurement of 4 December (0.32 m) did not occur again. A
  fact of the code: CaP-X keeps the best of SAM 3's masks whatever its score
  (`control.py:179-182`; the server returns all 200 masks,
  `capx/serving/launch_sam3_server.py:268`). Whether a low-scored mask caused
  that measurement is not verified.
- How many more trials the reference program completes with a cube position
  that needs no fit is not measured. (Measured later on 6 December, next
  section: none more.) Three of the six failed trials of 5
  December were lost at the grasp. The grasp comes from the grasp planner,
  which gets SAM 3's mask (`control.py:310-334`) but not the box.
- The setup that completes 10 of 10 is not "the same program with exact cube
  positions". It differs in three things: the cube's place (the stored one,
  which at the start is the 11.5 mm too high), the grasp (the cube's center
  with the gripper straight down, no planner) and the sides (0.05 m for both
  cubes) (`control_privileged.py:79-88` and `:106-109`).

A fault found on the way, in CaP-X: the cube orientation in its observation
is wrong. robosuite stores a cube's quaternion as x, y, z, w
(`robosuite/environments/manipulation/stack.py:449-450` and `:457-458`) and
CaP-X reads it as w, x, y, z (`capx/envs/simulators/robosuite_cubes.py:165-169`).
The position is not affected.

<a id="repair-cube-position"></a>
### The reference program with the cube position taken without the box fit, 6 December 2026

Question: does CaP-X's reference program complete more trials when the cube
position no longer comes from open3d's fitted box?

What was changed. A new kind of run, `measure-truth-base-box`
(`scripts/capx_stack_check_config.py`), is the program of `measure-truth`
with one change: inside the program the name `get_object_pose` points at a
function of this workshop. That function does what CaP-X's does up to the
points left after the outlying ones are dropped (the same observation, the
same SAM 3 call, the mask with the highest score, CaP-X's own point function,
the same dropping). Then it takes the box along the axes of the robot's base
around those points: the center is the cube's position, the three sides are
the extent, the third the vertical one. Nothing of CaP-X is edited, no model
is asked, and CaP-X sets the name back before every program it runs
(`capx/envs/tasks/base.py:159-162`).

What the change can reach. The reference program uses the cube position in
one place only: where and how high the red cube is set down
(`capx/envs/tasks/franka/franka_pick_place.py:33-36`, with the sides measured
in `:20-21`). The grasp comes from CaP-X's grasp planner (`:24`), which was
not changed.

Checked before the trials. Run in the CaP-X image with open3d 0.20.0 on the
four saved records of the section above, the function gave the same numbers
as the computation there for all seven cube pictures
(`runs/capx-position-measure-sam3-20261206-001311/base-box-helper-on-records.log`):
for example +1.1 -0.7 +0.8 with sides 63 65 50 for the green cube while the
red one is in the hand, 2,575 of 2,763 points kept. (The two horizontal sides
are wider than the cube's 50 because the cube stands turned about the
vertical.)

| Run, 6 December | Trials | Completed | CaP-X's elapsed time | Run folder |
|---|---|---|---|---|
| 10:06:50 to 10:07:47 | 1, run first to time it | 0 of 1 | 51.41 s | `capx-position-measure-truth-base-box-20261206-100650` |
| 10:08:12 to 10:12:07 | 10 | 6 of 10 | 227.29 s | `capx-position-measure-truth-base-box-20261206-100812` |
| 10:12:16 to 10:17:00 | 10 | 6 of 10 | 273.60 s | `capx-position-measure-truth-base-box-20261206-101216` |
| 10:17:08 to 10:21:55 | 10 | 5 of 10 | 274.84 s | `capx-position-measure-truth-base-box-20261206-101708` |

All four ended with exit status 0, and every program ran without an error.
The figures below are from `scripts/capx_truth_report.py` on each run's
`container.log` (saved as `truth-report.txt` in each run folder); distances
are millimeters, "sideways" is the horizontal distance.

**Answer: no.** With the new cube position the reference program completed 17
of 31 trials (5, 6 and 6 of 10 in the ten-trial runs). With CaP-X's own cube
position it completed 4, 5, 5, 6, 8 and 9 of 10 in its six ten-trial runs
(25 of 44 trials over the runs with check lines; see "How often the reference
program completes the task" above). The new figures lie inside the old range.

**The cube position itself is now right.**

| | CaP-X's fitted box, ten trials of 5 December | Box along the base's axes, 31 trials of 6 December |
|---|---|---|
| Measured green cube center from the true one, red cube in the hand | 8 to 12 sideways, 3 below to 13 above | 0 to 1 sideways and 1 above in 30 trials; 6 sideways and 1 above in one |
| Measured vertical side, green cube (true 50) | 36 to 67 | 50 in all 31 |
| Measured vertical side, red cube (true 40) | 31 to 49 | 40 in all 31 |
| Height the program sets for placing, above the green cube's center (the red cube rests at 45) | 44 to 67 | 46 in all 31 |

At the program's start the new position is 0 to 1 mm sideways and 12 mm above
the cube's present center in all 31 trials. That is the cube as the first
picture shows it: that picture is from before the cubes settled (section
above). The program takes only the sides from that first measurement.

**Setting the cube down was not what lost trials, before or after.** In the
31 trials the red cube reached the place in the hand 21 times. All 21 times
it lay on the green cube when the gripper had opened, 1 to 25 mm sideways of
the green cube's center and 44 to 50 mm above it. In the ten trials of 5
December it reached the place 6 times and lay on the green cube all 6 times
(3 to 26 mm sideways).

**Where the 14 failed trials were lost:**

| Lost | Trials | What the truth lines show |
|---|---|---|
| At the grasp | 9 | The cube rose 1 mm where the program lifts 200 mm. In three of them the gripper closed on nothing or nearly (first finger at -0.02, 0.04 and 0.21, where 0 is shut). In six the first finger stopped at 0.51 to 0.66, inside the range of the completed trials (0.35 to 0.99), and the cube still stayed on the table; whether it slipped out as the hand lifted or was never between the fingers is not determined (the trials' videos would show it). |
| While carrying | 1 | The cube rose 115 mm and lay on the table 283 mm from the green cube when the hand reached the place. |
| When the hand moved up after the gripper opened | 4 | The cube lay on the green cube after the gripper opened (6, 12, 12 and 18 mm sideways) and on the table after the hand's next move. That move is the reference program's own last line, `goto_pose(post_place_pos, place_quat)`: 0.1 m up while the hand turns from the grasp's tilt to straight down. |

Of the 21 cubes that were set down, 17 stayed (81 %); on 5 December 4 of 6
stayed (one fell at the same move, one was gone at the program's end). The
two counts are too small to say whether the exact placing height makes the
hand's last move knock the cube off more often.

One thing seen in the four trials lost at that last move, not a cause: in two
of them the gripper had arrived at the grasp turned 13.7 and 23.9 degrees
away from the direction it was sent in (0.1 and 3.4 in the other two); in the
17 completed trials that angle was 0.0 to 2.6 degrees.

**The check lines at the end.** They measure with the same function. Their
verdict was the same as the simulator's "task completed" in all 31 trials.
The red cube's measured center was 0 to 2 mm sideways of the true one in 30
trials and 10 mm in one. The green cube's was 0 to 2 mm sideways when the red
cube did not lie on it and 1 to 16 mm when it did: the red cube then hides
most of the green one (section above).

**What follows.** The box fit is the cause of the wrong and changing cube
position, and it is repaired by this change. It is not the cause of the
reference program's failed trials. Those are lost at the grasp (9 of 14 here,
3 of 6 on 5 December), which comes from CaP-X's grasp planner, and at the
hand's last move after the cube is set down (4 of 14 here). Not measured:
the reference program with another grasp, and with another last move.
(Another grasp was measured later on 6 December, next section: 31 of 31.)

<a id="repair-grasp"></a>
### The reference program with a straight-down grasp instead of CaP-X's grasp planner, 6 December 2026

Question: does CaP-X's reference program complete the task when the grasp no
longer comes from CaP-X's grasp planner?

What was changed. A new kind of run, `measure-truth-top-grasp`
(`scripts/capx_stack_check_config.py`), is the program of
`measure-truth-base-box` with one line replaced: where the reference program
asks CaP-X's grasp planner (`sample_grasp_pose("red cube")`,
`capx/envs/tasks/franka/franka_pick_place.py:24`), it calls a function of
this workshop, `top_grasp_pose("red cube")`. That function

1. renews the camera picture, so that the cube is seen where it rests and not
   12 mm higher (the first picture of a trial is from before the cubes
   settled, sections above);
2. asks SAM 3 once and takes the center of the box along the base's axes
   around the cube's points as the grasp point (the cube position of the
   section above);
3. finds how far the cube is turned about the vertical: seen from above, the
   rectangle of smallest area around the cube's points, tried at every whole
   degree from 0 to 89; the hand is turned by that angle (between -44 and 45
   degrees), so that the two fingers close on two opposite faces;
4. returns that point with the gripper pointing straight down.

Every other line of the reference program is CaP-X's, its last move included.
Nothing of CaP-X is edited and no model is asked. The grasp is the kind
CaP-X's own setup with the simulator's values uses, the one that completes
10 of 10: the cube's center with the gripper straight down
(`capx/integrations/franka/control_privileged.py:79-88`). The difference is
that here the center comes from the camera.

| Run, 6 December | Trials | Completed | CaP-X's elapsed time | Run folder |
|---|---|---|---|---|
| 10:57:32 to 10:58:28 | 1, run first to time it | 1 of 1 | 49.44 s | `capx-position-measure-truth-top-grasp-20261206-105732` |
| 10:59:04 to 11:02:19 | 10 | 10 of 10 | 189.20 s | `capx-position-measure-truth-top-grasp-20261206-105904` |
| 11:02:25 to 11:05:42 | 10 | 10 of 10 | 191.53 s | `capx-position-measure-truth-top-grasp-20261206-110225` |
| 11:05:55 to 11:09:10 | 10 | 10 of 10 | 190.03 s | `capx-position-measure-truth-top-grasp-20261206-110555` |

All four ended with exit status 0, and every program ran without an error.
The figures are from `scripts/capx_truth_report.py` on each run's
`container.log` (saved as `truth-report.txt` in each run folder) and from the
line the new function prints for each grasp; distances are millimeters,
"sideways" is the horizontal distance.

**Answer: yes.** The reference program completed 31 of 31 trials: the
simulator said "task completed" at the end of every one. With CaP-X's grasp
planner it completed 17 of 31 on the same morning with the same cube position
(5, 6 and 6 of 10), and 4 to 9 of 10 in the six ten-trial runs before that.

| | CaP-X's grasp planner | Straight-down grasp, 31 trials |
|---|---|---|
| Grasp point from the red cube's true center | 2 to 19 sideways in nine trials, 35 in one (ten trials of 5 December) | 0 to 2 sideways, 1 to 2 above |
| Grasp tilted against straight down | 6 to 31 degrees in nine trials, 66 in one (the same ten trials) | 0.0 degrees in all 31 |
| Gripper from the point it was sent to, on arrival at the grasp | 3 to 20 sideways, 15 below to 22 above (the same ten trials) | 0 to 2 sideways, 1 to 7 above |
| Gripper turned away from the direction it was sent in, on arrival | 0.0 to 2.6 degrees in the 17 completed trials of this morning, 13.7 and 23.9 in two failed ones | 0.0 to 0.3 degrees |
| First finger after closing (1 open, 0 shut) | 0.35 to 0.99 in the 17 completed trials of this morning | 0.49 to 0.51 |
| Red cube's rise at the lift (the program lifts 200) | 1 in the 9 trials of this morning that were lost at the grasp | 174 to 196 |
| Red cube from the green cube's center when the gripper had opened | 1 to 25 sideways, 44 to 50 above (the 21 cubes of this morning that were set down) | 0 to 4 sideways, 45 above in all 31 |
| Cube still on the green cube after the hand's last move | 17 of 21 | 31 of 31 |

More from the 31 trials:

- The red cube seen from above measured 38 to 40 by 38 to 40 (true 40 by 40).
- The gripper did not push the red cube before it closed (0 in 30 trials, 1
  in one) and the arm did not push the green cube (0 in all 31).
- The measured green cube center with the red cube in the hand was 0 to 2
  sideways and 1 above the true one; the placing height the program set was
  46 above the green cube's center in all 31 (the red cube rests at 45).
- The verdict of the check lines at the end was the same as the simulator's
  "task completed" in all 31 trials.

**What this shows and what it does not.**

- The trials the reference program lost were lost to CaP-X's grasp planner
  and to what follows from its tilted grasps. With a grasp at the measured
  center, straight down, none was lost at the grasp, none while carrying and
  none at the hand's last move.
- The reference program's last move was not changed. It turns the hand to
  "straight down, not turned" while lifting 0.1 m. After a tilted grasp that
  turn swept the fingers past the cube (4 cubes knocked off this morning).
  After a straight-down grasp it only turns the hand about the vertical, by
  up to 45 degrees here, and no cube fell.
- The new function differs from the planner's line in three things at once:
  the grasp point, the tilt, and the renewed picture. Which of the three
  matters most was not taken apart.
- It holds for these two cubes: an object that stands flat, is narrower than
  the open gripper and can be reached from above. It is not a replacement for
  a grasp planner on other shapes.
- Not measured: a program written by a model with this grasp (the model would
  have to be given the function), and the setup with OWLv2 and SAM 2. (A
  model-written program was measured later on 6 December, next two sections:
  6 of 10 and 3 of 10 in the two ten-trial runs.)

### Programs written by GPT-OSS-20B with both repairs, 6 December 2026

Question: how often does a program written by GPT-OSS-20B on this computer
stack the cube when the cube position and the grasp are the repaired ones of
the two sections above?

What was changed. A new kind of run, `gpt-oss-fixes`:

- GPT-OSS-20B (`ggml-org/gpt-oss-20b-GGUF`, llama.cpp inside the container)
  writes one program per trial from CaP-X's own prompt, as in the run of 4
  December that stacked 2 of 10. No picture model, no relay, no hosted
  service.
- The program calls CaP-X's six function names. Two of them are answered by
  this workshop (`scripts/capx_franka_api_with_fixes.py`): `get_object_pose`
  gives the box along the robot base's axes, `sample_grasp_pose` gives the
  straight-down grasp at that box's center; both renew the camera picture
  first. The other four (`goto_pose`, `open_gripper`, `close_gripper`,
  `home_pose`) are CaP-X's.
- Nothing of CaP-X is edited. The settings file names a class of this
  workshop, and CaP-X imports it by that name
  (`capx/envs/configs/instantiate.py:54`).
- The writer's prompt is the same byte for byte: `initial_prompt.txt` of the
  ten-trial run and of the run of 4 December (`cmp` exit status 0, 3,434
  bytes). So the writer was told nothing about the repairs. (This holds for
  the four runs of this kind up to 12:11. From the run of 12:46 on, this kind
  of run adds one rule to CaP-X's prompt; see
  [One rule added to CaP-X's prompt](#one-rule-added-to-cap-xs-prompt-move-the-hand-up-after-releasing-the-cube-6-december-2026).)

| Run, 6 December | Trials | Stacked | Average reward | CaP-X's elapsed time | Run folder |
|---|---|---|---|---|---|
| 11:44:43 to 11:46:10 | 1, run first to time it | 1 of 1 | 1.000 | 71.50 s | `capx-gpt-oss-fixes-20261206-114443` |
| 11:46:37 to 11:54:16 | 10 | 6 of 10 | 0.600 | 448.34 s | `capx-gpt-oss-fixes-20261206-114637` |

Both ended with exit status 0. All eleven programs ran without an error. The
writer needed 20.8 to 41.3 s per program in the ten trials (the model
server's log).

**Answer: 1 of 1 and 6 of 10.** The same writer with CaP-X's own cube
position and grasp planner stacked 1 and 2 of 10 (3 and 4 December), and 9 of
10 with the simulator's own values. The reference program with the same two
repairs stacked 31 of 31.

**The eleven programs do the same thing.** Each asks for the grasp, goes
there with `z_approach=0.1`, closes the gripper, lifts 0.2 m, goes to the
place computed with the prompt's height formula, opens the gripper and goes
home. They differ in whether the green cube is measured before the grasp or
with the red cube in the hand, in whether the hand first moves sideways at
the lift height, and in whether it moves up before it goes home. None of
these separates stacked from lost trials: the lost trials 6 and 9 make the
same arm and gripper moves in the same order as the stacked trial 5.

**Where the four lost trials were lost** (from each trial's video and the
lines the two functions printed; these runs print no simulator values, so no
distance between the hand and the cube is measured):

| Trial | Lost | Red cube, forward of the robot's base | Hand turned | What the video shows |
|---|---|---|---|---|
| 2 | At the grasp | 0.733 m | 41 degrees | The fingers close at the cube's upper edge; the cube stays on the table. |
| 6 | At the grasp | 0.722 m | -26 degrees | The fingers close on the cube's upper part; the cube tips out when the hand lifts. |
| 9 | At the grasp | 0.739 m | -28 degrees | As trial 2. |
| 4 | At placing | 0.417 m | 32 degrees | The cube is grasped, lifted and carried. It is set down on the green cube's edge and lies beside it after the gripper has opened and the hand has left. |

**What separates the three trials lost at the grasp is where the cube lay,
not the program.**

- They are the three trials of the ten with the red cube farthest from the
  robot, 0.722 to 0.739 m forward of its base. In the six stacked trials it
  lay at 0.395 to 0.627 m.
- The grasp point was not sent higher there: its height was -0.1014 to
  -0.1015 m in the three lost trials and -0.1008 to -0.1021 m in the seven
  stacked ones.
- A far cube alone does not lose the trial: the one-trial run stacked a cube
  at 0.716 m with the hand turned 12 degrees, and the reference program
  stacked one at 0.727 m with the hand turned 10 degrees (the only one of its
  31 cubes beyond 0.70 m).
- No stacked trial so far, of the model's programs or of the reference
  program, had a cube that was both beyond 0.70 m and turned by more than 12
  degrees. All three lost ones were (26 to 41 degrees).

Not determined: why the fingers end too high there. Both the grasp point and
the motion to it are candidates. The motion is CaP-X's `goto_pose`, which
stops moving after 100 simulator steps whether or not the arm has arrived
(`capx/envs/simulators/robosuite_base.py:174-208`). The cause of trial 4's
loss is also not determined. Simulator values at the moment the gripper
closes would settle the first; these runs do not print them.

Added later on 6 December, after the runs of the next section, which print
those values:

- The three grasp losses did not occur again, so their cause is still not
  determined.
- The paragraph "The eleven programs do the same thing" holds for the three
  trials lost at the grasp. It missed what the next section measured: a
  program that goes home right after the gripper has opened can knock the
  cube off again. In this run the three programs that first moved the hand
  up (trials 1, 7 and 10) all stacked; all four lost trials went home at
  once, as did the stacked trials 3, 5 and 8.
- Trial 4 was probably lost that way and not at placing: its program goes
  home right after the gripper opens, and the video's frames show the red
  cube on the green cube until the hand leaves. This run printed no
  simulator values, so it is not measured.

<a id="cause-home-pose"></a>
### What the hand and the cube do at each move of a GPT-OSS-20B program, 6 December 2026

Question: why do the fingers end too high on a cube that lies far from the
robot and is turned (the three trials lost at the grasp in the section
above)?

What was changed. The same kind of run, `gpt-oss-fixes`, with two printed
lines after each call of CaP-X's four motion functions (`goto_pose`,
`open_gripper`, `close_gripper`, `home_pose`):

- how far each of the arm's seven joints is from where CaP-X sent it, and
  the point the hand was sent to;
- where the simulator itself has both cubes and the gripper, how far the
  gripper is open and whether the simulator says "task completed" (the truth
  line of the sections above).

The four functions are CaP-X's, called unchanged. The lines only read values;
no simulator step is made for them
(`capx/envs/simulators/robosuite_cubes.py:195-219`,
`robosuite/environments/base.py:392-406`). The writer's prompt is still
CaP-X's byte for byte in both runs (`cmp` exit status 0, 3,434 bytes).
`scripts/capx_call_report.py` reads a run's log and prints one row per call
(saved as `call-report.txt` in each run folder). Distances are millimeters,
"sideways" is the horizontal distance.

| Run, 6 December | Trials | Stacked | Average reward | CaP-X's elapsed time | Run folder |
|---|---|---|---|---|---|
| 12:09:33 to 12:10:54 | 1, run first to time it | 1 of 1 | 1.000 | 71.56 s | `capx-gpt-oss-fixes-20261206-120933` |
| 12:11:14 to 12:18:34 | 10 | 3 of 10 | 0.302 | 430.85 s | `capx-gpt-oss-fixes-20261206-121114` |

Both ended with exit status 0. All eleven programs ran without an error.

**How often this kind of run stacks the cube.** In its two ten-trial runs 6
of 10 and 3 of 10; in its two one-trial runs 1 of 1 each.

**The question is not answered: no grasp was lost in these eleven trials.**
No cube lay both as far away and as turned as the three lost ones (0.722 to
0.739 m forward of the robot's base, hand turned 26 to 41 degrees). The
nearest were a cube at 0.739 m with the hand turned 18 degrees and one at
0.674 m with -29 degrees; both were grasped. What the ten trials show about
the grasp:

| | Ten trials of 12:11 |
|---|---|
| Grasp point from the red cube's true center | 1 to 2 sideways, 0 to 1 above |
| Joints from their target when CaP-X's motion to the grasp ended, all seven together | 0.017 to 0.020 rad (CaP-X stops moving below 0.02) |
| Gripper from the point it was sent to at that moment | 0 to 2 sideways, 1 to 7 above |
| Joints from their target when the gripper had closed | 0.000 to 0.001 rad |
| Gripper from the red cube's true center when it had closed | 0 to 2 sideways, 1 to 3 above |
| First finger after closing (1 open, 0 shut) | 0.49 to 0.51 |
| Red cube's rise at the lift (the programs lift 200) | 171 to 195 |

So in these trials the grasp point was right and the arm reached it. One
thing the lines show that could matter for a far cube: CaP-X's motion ends as
soon as the joints are together within 0.02 rad of their target
(`capx/envs/simulators/robosuite_base.py:192-194`), with the hand still up to
7 mm above the point; the arm covers the rest while the gripper closes
(`_step_once` keeps sending the same target, `robosuite_base.py:122-129` and
`:140-143`). The gripper therefore starts to close while the hand is still
coming down. It cost no grasp here. Whether it cost the three of the section
above is not determined.

**What lost the seven trials: the program's last move, `home_pose()` right
after `open_gripper()`.** In all ten trials the red cube was grasped, lifted
and carried, and in all ten the simulator said "task completed" when the
gripper had opened. What followed:

| What the program does after the gripper has opened | Trials | Red cube when the gripper had opened, from the green cube's center | Still on the green cube at the end |
|---|---|---|---|
| Moves the hand 0.2 m straight up, then goes home | 4, 7 | 0 to 1 sideways, 45 above | 2 of 2 |
| Goes home at once | 1, 2, 3, 5, 8, 9, 10 | 1 to 7 sideways, 45 above | 1 of 7 (trial 2) |
| Goes home at once | 6 | 37 sideways, 41 above: already tipping | 0 of 1 |

- The six cubes that were set down well and then lost lay on the table at
  the end, 64 to 97 mm from the green cube's center. Each had been moved 65
  to 108 mm sideways, in a direction 2 to 61 degrees from the one the hand
  left in (2, 2, 15, 28, 40 and 61 degrees). The hand left 71 to 282 mm
  sideways while it rose 146 to 148 mm.
- When the gripper has opened, the gripper body is at the height of the red
  cube's center (1 mm below to 2 mm above it in the nine trials with a
  well-placed cube), so the fingers stand on both sides of the cube.
  `home_pose()` sends all seven joints to fixed values at once
  (`capx/integrations/franka/control.py:503-526`); the hand does not rise
  first. Which part of the hand touches the cube is not measured.
- In the one-trial run the program also went home at once. The cube stayed
  on the green cube but was pushed from 3 to 12 mm off its center.
- CaP-X's prompt neither asks for this move nor warns against it. Its goal
  ends with "then release it"; its rules name the lift after the grasp but
  nothing for after the release; `home_pose` is described as "Move the robot
  to a safe home pose". CaP-X's own reference program moves the hand 0.1 m
  up after the gripper opens and never calls `home_pose`
  (`capx/envs/tasks/franka/franka_pick_place.py:42-47`).
- The same was seen on 5 December in a program written by Gemini ("the arm
  left for its home pose from the placing height"; the third rule of
  `MOTION_RULES` in `scripts/capx_stack_check_config.py` was written for
  it). That rule is not part of this kind of run, which adds no text to
  CaP-X's prompt. (True for the four runs up to 12:11. After them one rule
  for this step was added to the prompt of this kind of run, next section.)

**Trial 6 was lost at placing, by a wrong position of the green cube.** The
program measured the green cube with the red cube in the hand. SAM 3's best
mask scored 0.441 and held 788 points (0.898 to 0.953 and 2,872 to 5,269
points in the run's ten other measurements of the green cube), and the box
around its points was 12 mm wide in the forward direction, so only a strip
of the cube was under the mask. The
measured center lay 24 mm from the true one, the red cube was let go 25 mm
off the green cube's center and had slid to 37 mm when the gripper had
opened. What hid the cube from the camera is not determined.

**Over all four runs of this kind** (the moves from each program's text; the
two runs of the section above printed no simulator values):

| What the program does after the gripper has opened | Programs | Stacked |
|---|---|---|
| Moves the hand up first | 5 (three at 11:46, two at 12:11) | 5 of 5 |
| Goes home at once | 17 | 6 of 17 |

Of the 11 lost programs that went home at once, 6 are measured as knocked
off by that move (12:11), 1 was lost at placing (12:11, trial 6), 3 were lost
at the grasp (11:46) and 1 probably by that move (11:46, trial 4).

**What this does not show.**

- Why the three far, turned cubes of 11:46 were not grasped.
- Why the move knocked off 6 of 7 well-placed cubes at 12:11 and at most 1 of
  5 in the two runs before (11:44 and 11:46: four stacked, trial 4 lost).
  The printed lines read values only and the cubes lie elsewhere in every
  run; with so few trials the difference may be chance. Not determined.
- How a program that moves the hand up first fares over more trials: five
  programs did so, all five stacked. (Measured later on 6 December, next
  section: eleven more programs did so, and no cube was knocked off.)

<a id="repair-prompt-rule"></a>
### One rule added to CaP-X's prompt: move the hand up after releasing the cube, 6 December 2026

Three questions: do CaP-X's own hand-written programs move the hand up after
they let go of the cube? Why do the programs GPT-OSS-20B writes leave that
step out? What is the repair in the place CaP-X itself provides for it?

**CaP-X's hand-written program moves the hand up; the written programs are
never told to.**

- CaP-X's reference program for this task ends with `open_gripper()`, the
  comment "Retract after placing" and a move 0.1 m straight up
  (`capx/envs/tasks/franka/franka_pick_place.py:42-47`). It never calls
  `home_pose`. In CaP-X's task files, settings files, documents and README,
  `home_pose()` occurs once: at the start of the example in
  `docs/adding-environments.md:78`.
- The writer does not see the reference program. It sees the task's prompt
  (`franka_pick_place.py:3-16`) and the functions' descriptions. The prompt
  has six "Key rules" (lines 8-13). They cover the cube's height, the
  quaternion for placing, the approach from above, the lift after the grasp
  ("at least +0.2m in Z"), the stacking height and "nothing dropped from a
  height". None says what to do after the release; the goal ends with "then
  release it".
- With the camera-based function set, in simulation only, CaP-X offers the
  writer `home_pose`, described as "Move the robot to a safe home pose"
  (`capx/integrations/franka/control.py:96-100` and `:503-505`). The function
  set for the simulator's own values does not offer it
  (`control_privileged.py:53`).
- What the saved programs of GPT-OSS-20B do after their last
  `open_gripper()`, counted from the program files:

| Runs | `home_pose` offered | Programs | End with `home_pose()` | `home_pose()` straight after the release | Stacked |
|---|---|---|---|---|---|
| 4 December, the simulator's own values | no | 10 | 0 (6 end at the release, 4 make one more move) | 0 | 9 |
| 4 December, SAM 3 | yes | 10 | 10 | 6 | 2 |
| 6 December, the four runs of this kind up to 12:11 | yes | 22 | 22 | 17 | 11 |

  So wherever `home_pose` is offered, every program ends with it, and 23 of
  32 go there straight from the release. `home_pose()` sends all seven joints
  to fixed values at once; the hand does not rise first (section above).

**The repair, in the place CaP-X provides.** CaP-X's rule for prompts is in
`capx/envs/tasks/base.py:106-110`: the task file's prompt is "the single
source of truth for the default task prompt", and a settings file sets
`prompt` "when they need to override the class default (e.g., multi-turn
variants that add extra instructions)". 127 of CaP-X's 171 settings files do
so.

- The kind of run `gpt-oss-fixes` now gives CaP-X, through the settings'
  `prompt`, CaP-X's own task prompt with one line added as the last of its
  Key rules: "- After releasing the cube, retract the gripper straight up (at
  least +0.1m in Z) before any other motion."
- The line has the form of CaP-X's rule for the lift. The 0.1 m is the
  reference program's (`post_place_pos[2] += 0.1`); the settings file is not
  written when the reference program no longer has that line, when the
  prompt has no list of Key rules, or when CaP-X's prompt already holds the
  rule (`scripts/capx_stack_check_config.py`, `RETRACT_RULE` and
  `prompt_with_retract_rule`).
- Nothing of CaP-X is edited, and no function is changed: `home_pose` and the
  other three motion functions are CaP-X's. In CaP-X itself the same repair
  is that one line in `PROMPT` of `franka_pick_place.py`.
- The prompt as sent (`initial_prompt.txt`) differs from the one of 12:11 in
  that line only (`diff`; 3,542 bytes against 3,434) and is the same in both
  runs below (`cmp` exit status 0).

| Run, 6 December | Trials | Stacked | Average reward | CaP-X's elapsed time | Run folder |
|---|---|---|---|---|---|
| 12:46:13 to 12:47:42 | 1, run first | 1 of 1 | 1.000 | 79.22 s | `capx-gpt-oss-fixes-20261206-124613` |
| 12:48:06 to 12:54:39 | 10 | 9 of 10 | 0.900 | 383.41 s | `capx-gpt-oss-fixes-20261206-124806` |

Both ended with exit status 0. All eleven programs ran without an error. The
figures below are from `scripts/capx_call_report.py` on each run's log
(`call-report.txt` in each run folder); distances are millimeters, "sideways"
is the horizontal distance.

**Answer: with the rule 1 of 1 and 9 of 10; without it 1 of 1 twice, 6 of 10
and 3 of 10.** That is one ten-trial run with the rule.

**All eleven programs follow the rule, and no cube was knocked off.**

| What the program does after the gripper has opened | Up to 12:11, no rule | From 12:46, with the rule |
|---|---|---|
| Moves the hand straight up, then goes home | 5 of 22 programs | 11 of 11 programs |
| Goes home at once | 17 of 22 | 0 of 11 |
| Cubes that lay on the green cube when the gripper had opened and still lay there at the end | 3 of 10 in the run of 12:11, the one ten-trial run that printed it | 10 of 10 |

- Each of the eleven programs sends the hand 0.1 m above the placing point
  with one `goto_pose` and then calls `home_pose()`.
- In the ten trials in which the cube was set down, it lay 1 to 17 sideways
  of the green cube's center and 45 above it when the gripper had opened, and
  at the same place to the millimeter after the hand had moved up and after
  it had gone home.
- After the move up the hand was 85 to 97 above the red cube's center: 0 to 6
  sideways of and 4 to 14 below the point it was sent to (CaP-X's motion ends
  when the joints are together within 0.02 rad of their target).

**What is still broken: the grasp of a cube that lies far from the robot.**
Trial 9 of the ten was lost at the grasp. The cube lay 0.715 m forward of the
robot's base, the hand was turned 22 degrees. The hand ended 27 sideways of
and 18 above the point it was sent to, the fingers closed (first finger at
0.49), and at the lift the cube stayed on the table (first finger then at
0.01, shut).

| Red cube, forward of the robot's base | Trials | Grasp point from the cube's true center | Hand from the point it was sent to, when CaP-X's motion ended | Hand from the cube's center when the gripper had closed | Cube from the green cube's center when set down |
|---|---|---|---|---|---|
| 0.463 to 0.633 m | 1, 2, 4, 6, 8, 10 | 1 to 2 sideways, 0 to 1 above | 1 to 4 sideways, 3 to 9 above | 1 to 4 sideways, 1 to 6 above | 1 to 7 sideways |
| 0.692 to 0.715 m | 3, 5, 7, 9 | 0 to 1 sideways, 0 to 1 above | 16 to 27 sideways, 15 to 18 above | 17 to 26 sideways, 13 to 19 above | 10 to 17 sideways (trials 3, 5, 7; trial 9 not grasped) |

- The grasp point was right for all ten cubes. For the four far cubes the
  hand did not arrive at it, and it was still that far away when the gripper
  had closed and all seven joints were within 0.001 rad of the values CaP-X
  had sent them to. So for these four points the joint values CaP-X computed
  do not put the hand on the point.
- This is the fault of the three lost trials of 11:46 (cubes at 0.722 to
  0.739 m, "the fingers close at the cube's upper edge"), now with measured
  values.
- Why is not determined. At 12:11 the hand reached three cubes equally far
  away (0.699, 0.704 and 0.739 m) to 1 sideways and 2 to 7 above. Read in
  the code, not measured: CaP-X computes the joint values with one
  inverse-kinematics call that is given the previous solution
  (`capx/integrations/franka/control.py:451-458`). The next measurement is
  to print where that solution puts the hand, beside the point asked for.
  (Measured later on 6 December, next section: that one call is the cause.)
- The three far cubes that were grasped sat off-center in the hand and were
  set down 10 to 17 off the green cube's center (the green cube's half side
  is 25).

**What this does not show.**

- How often the writer follows the rule over more than eleven programs.
- Whether the rule changes anything else in the programs; their moves before
  the release were not compared with the earlier programs' one by one.
- Other writers and CaP-X's other settings. The settings with several turns
  have a prompt of their own without Key rules
  (`env_configs/cube_stack/franka_robosuite_cube_stack_multiturn.yaml`); the
  kind `position-check-rules` of 5 December gives them an earlier wording of
  the same step (third rule of `MOTION_RULES`), left as it was measured.

<a id="cause-solver"></a>
### Why the hand misses a point: CaP-X asks its joint solver once, and one answer may not move a joint far enough, 6 December 2026

Question: when all joints are where CaP-X sent them and the hand is still 16
to 27 mm beside the point (the four far cubes of the section above), where
does the error come in?

**What CaP-X does** (read in its code; "solver" is its inverse-kinematics
server, which turns a point for the hand into values for the arm's seven
joints):

- `goto_pose` asks the solver once per point: once for the point above (with
  `z_approach`) and once for the point itself. In simulation it hands the
  solver the joint values of the solver's previous answer
  (`capx/integrations/franka/control.py:445-458` and `:477-485`). That
  previous answer is kept across `home_pose` and across trials
  (`control.py:86-87` and `:503-526`, `capx/envs/tasks/base.py:97-98`), so at
  the start of a trial it is the last point of the trial before, not where
  the arm stands.
- Given a previous answer, the server uses a solver with one more term: it
  pushes back when a joint is farther from the previous answer than its speed
  limit times 0.2 s (`capx/serving/launch_pyroki_server.py:297-314`,
  `capx/integrations/motion/pyroki_snippets/_solve_ik_vel_cost.py:16-28` and
  `:90-96`). The Panda's limits in the robot description the server loads are
  2.175 rad/s for joints 1 to 4 and 2.61 rad/s for joints 5 to 7 (printed
  from the image), so one answer can move a joint 0.435 or 0.522 rad.
- CaP-X's own motion planner asks that solver up to 15 times, each time with
  the last answer as the previous one, until the answer changes by less than
  0.001 (`launch_pyroki_server.py:96-113`). The same loop stands in
  `goto_pose`, commented out (`control.py:461-471` and `:488-498`).

**How it was measured.** The kind of run `gpt-oss-fixes` prints one more line
for each question `goto_pose` asks its solver
(`scripts/capx_franka_api_with_fixes.py`, lines starting with `IK`). CaP-X's
question is passed on as made and its answer is returned as it came. The line
holds:

- the point asked for, the previous answer and the answer;
- where the simulator's own model of the robot has the gripper with the arm
  at the answer's joint values (worked out on a scratch copy of the
  simulator's state; nothing moves);
- the same for two more questions to the same server, asked only for
  comparison: the question repeated the way CaP-X's planner repeats it, and
  the question without a previous answer.

The two extra questions took 0.01 to 0.058 s per line. Nothing of CaP-X is
edited; the prompt is the one of the section above.

| Run, 6 December | Trials | Stacked | Average reward | CaP-X's elapsed time | Run folder |
|---|---|---|---|---|---|
| 13:13:15 to 13:14:44 | 1, run first | 1 of 1 | 1.000 | 79.82 s | `capx-gpt-oss-fixes-20261206-131315` |
| 13:15:07 to 13:21:51 | 10 | 10 of 10 | 1.000 | 394.90 s | `capx-gpt-oss-fixes-20261206-131507` |

Both ended with exit status 0. All eleven programs ran without an error and
moved the hand up after the release. With the rule of the section above this
kind of run has now stacked 1 of 1 twice, 9 of 10 and 10 of 10.

**The line predicts where the hand ends.** In the one-trial run the line gave
(0.5316, 0.0540, -0.1009) for the grasp; when the gripper had closed, with
all joints within 0.001 rad of their target, the simulator had the gripper at
(0.532, 0.0541, -0.1005). In every answer that is on the point, the gripper
body stands 0.5 mm above the point; that constant is taken off below.

**Answer: the hand is off the point exactly when the one answer would have
had to move a joint farther than its limit.** The ten-trial run asked 60
questions, 59 of them with a previous answer (`ik-table.txt` and
`ik-step-check.txt` in the run folder; millimeters):

| CaP-X's one answer | Questions | Hand from the point asked for |
|---|---|---|
| Every joint's step below its limit | 27 | 0.0 beside in all 27 |
| Largest step at the limit (within 0.0005 rad) | 16 | 0.0 beside in all 16 |
| A step over the limit (by 0.009 to 0.371 rad) | 16 | 0.9 to 57.6 beside, up to 16.4 above or below; 1 mm or more in 15 |

| The same question | Hand on the point (below 1 mm) |
|---|---|
| Repeated the way CaP-X's planner repeats it | 59 of 59 (2 to 7 questions in 49; in the other 10 the joints were still changing by more than 0.001 after 15 questions, with the hand on the point) |
| Asked without a previous answer | 55 of 59 (the other 4: 1.1 to 6.5 beside, 4.5 to 11.3 below) |

- So joint values that put the hand on the point exist for all 59 points,
  within the joint ranges the server allows. The ranges, which the server
  narrows by 0.15 rad at both ends (`launch_pyroki_server.py:256-266`), are
  not what keeps the hand off.
- The solver's and the simulator's models of the robot agree: 43 answers put
  the simulator's gripper on the point to 0.0 mm.
- Asking without a previous answer is no remedy: in 4 of 59 it gave a worse
  answer than CaP-X's own. In the one that was printed in full, two joints
  stood at the ends of the allowed ranges.

**Which of a program's moves are hit** (ten trials, six questions each;
"off" is 1 mm or more):

| Question | Off | Hand from the point |
|---|---|---|
| Point above the grasp | 7 of 10 | 3.4 to 57.6 beside |
| Grasp point | 1 of 10 | 12.7 beside, 5.4 above |
| Lift after the grasp | 4 of 10 | 1.3 to 10.6 beside, 1.3 to 14.9 below |
| Point above the place | 3 of 10 | 2.9 to 27.7 beside |
| Place point | 0 of 10 | |
| Move up after the release | 0 of 10 | |

- The first question of a trial is the one most often off: its previous
  answer is the last point of the trial before. The second question, for
  the point itself, then starts from that answer and usually needs a small
  enough step to land on the point.
- The one grasp point that was off is the farthest cube of the run (trial 6,
  0.737 m forward of the robot's base; the nine others lay at 0.442 to
  0.670 m). Its point above was answered 57.6 beside: joint 4, the elbow,
  would have had to go from -2.53 to -1.27 rad and went to -1.72. From there
  the grasp point needed -1.08, and the answer went to -1.23. The hand then
  stood 13 beside and 8 above the point when the motion ended and 12 beside
  the cube's center when the gripper had closed (`call-report.txt`). The cube
  was still held and stacked, 11 off the green cube's center.
- A far cube needs the arm stretched, which is a large step of the elbow from
  where the trial before ended. That is why far cubes are hit, and why not
  every far cube is: it depends on the previous answer.
- When the point above is off, the hand does not come down straight onto the
  point: it comes from up to 58 beside (grasp) and 28 beside (place).

**What this does not show.**

- The four far cubes of 12:48 and the three lost ones of 11:46 were not
  measured with these lines. They show the same thing (joints at their
  target, hand beside the point), and this run's one far cube is measured.
- No repair was built or run. In CaP-X the repeated question is its own
  planner's loop; in this measurement it put the hand on the point in 59 of
  59. Whether trials are gained by it is not measured. (Built and run later
  on 6 December, next section: asking again was not enough on its own.)
- A detail of the commented-out loop in `goto_pose`: in the branch for the
  point above it asks for the point itself (`control.py:463`), so putting it
  back as it stands would not repeat the question for the point above.
- Apart from this, CaP-X's motion ends when the joints are together within
  0.02 rad of their target. For the nine cubes of this run whose grasp point
  was answered on the point, the hand was then still 2 to 6 mm above it
  (`call-report.txt`); the arm covers the rest while the gripper closes.

<a id="repair-solver"></a>
### The repair in CaP-X itself: the solver is asked again and is told where the arm stands, 6 December 2026

Question: does the hand reach the points it is sent to when CaP-X's
`goto_pose` asks its joint solver the way CaP-X's own planner does?

**What was changed.** One file of CaP-X,
`capx/integrations/franka/control.py`, in two steps. The change is the file
`issues/capx-goto-pose-repeat-solver.patch`. A run started with the word
`solver-patch` applies it to CaP-X inside the run's container, which Ryzers
removes after the run, so the image stays as built. Every run, with or
without the word, first checks that CaP-X's file is as released. This is the
only place where this workshop changes CaP-X itself.

1. **Ask again.** `goto_pose` calls CaP-X's own function for repeating the
   question, `solve_ik_with_convergence`
   (`capx/integrations/franka/common.py:66-98`), with up to 15 questions, in
   place of its single question. The path for the real robot is unchanged.
2. **Tell the solver where the arm stands.** When CaP-X has no previous
   answer (the first `goto_pose` of a run), it now gives the solver the joints
   its environment holds for the arm and the finger's opening in meters
   (`capx/envs/simulators/robosuite_base.py:74-79`, renewed at `:120` and
   `:185`, set at a reset in `robosuite_cubes.py:139-141`). CaP-X's function
   set for its LIBERO tasks starts the same way, from the observation
   (`capx/integrations/franka/libero_privileged.py:29`). The observation is
   not used here: the cube tasks' reset leaves it out of date
   (`robosuite_cubes.py:139-141`, CaP-X's own comment).

Tests: `tests/test_capx_solver_patch.py` (the patch as a text) and
`scripts/capx_patched_goto_pose_check.py` (eight tests of CaP-X's real,
patched function inside the image, started by
`scripts/capx_solver_patch_check.sh`).

**Step 1 alone did not cure it.** One robot trial with step 1 only (15:29):
the solver's answer was 1 mm or more off the point for 5 of the 6 points, 1.4
to 6.5 beside and 2.9 to 11.5 below (millimeters). CaP-X asked 2 or 3 times
per point and every answer had settled. In each of the five answers that
were off, joint 5 stood at -2.747 rad, and joint 6 stood at 3.60 rad in all
six; the check below counts both as ends of the ranges the solver allows. The
first question of the run had no previous answer. The cube was stacked all
the same.

**Why: the solver alone, without a robot.** `scripts/capx_solver_start_check.py`
runs in the image and asks CaP-X's own solver functions directly; no
simulator and no server is started. It asks for 490 targets a cube task can
need: the hand straight down above a point, 7 distances from the robot's base
(0.40 to 0.70 m), 5 places sideways (-0.20 to 0.20 m), 2 heights and 7 turns
of the hand about the vertical (-45 to 45 degrees). A target counts as missed
when the hand is 1 mm or more off or turned by 1 degree or more. Every one of
the 490 was reached by at least one way of asking. The logs are in
`runs/capx-solver-start-check-20261206-1601/`.

| How the first question of a run is asked | Missed | Largest miss |
|---|---|---|
| CaP-X as released: no previous answer, asked once | 38 of 490 (in 32 of them joints 5 and 6 at the ends of their ranges) | 70.7 sideways |
| Step 1: no previous answer, asked again | 38 of 490 | 70.9 sideways |
| Steps 1 and 2: given the arm's posture after the cube tasks' reset, asked again | 6 of 490 | 14.7 sideways, 3.0 in height, turned 7.9 degrees |
| Given the joints of `home_pose` instead, asked again | 66 of 490 | 70.8 sideways |

- Without a previous answer the server uses another solver function, which
  does not start from the arm's posture (read in the server's and pyroki's
  code in the image earlier on 6 December; not read again for this section).
  Asking again from such an answer stays in its posture, so step 1 changes
  nothing for a first question.
- The 6 targets still missed all have the hand turned 45 degrees and lie 0.60
  to 0.70 m from the base; the arm's last joint is at the end of its range
  there.
- The joints of `home_pose` are not where the arm stands after the cube
  tasks' reset, which turns the arm's last joint by half a turn
  (`robosuite_cubes.py:127`). Started from them, the solver missed 66.
- With the targets asked one after the other, each from the answer before
  (as within a trial): CaP-X as released missed 16 of 490, step 1 missed 6,
  both steps missed 6.

**Robot runs.** GPT-OSS-20B writes one program per trial, with this
workshop's cube position, straight-down grasp and the one prompt rule, as in
the sections above (kind `gpt-oss-fixes`); the last row is CaP-X's reference
program with the same cube position and grasp (kind
`measure-truth-top-grasp`).

| Run, 6 December | Program | Change to CaP-X | Trials | Stacked | Run folder |
|---|---|---|---|---|---|
| 15:29:51 to 15:31:07 | GPT-OSS-20B | step 1 | 1 | 1 of 1 | `capx-gpt-oss-fixes-solver-patch-20261206-152951` |
| 16:20:30 to 16:21:59 | GPT-OSS-20B | steps 1 and 2 | 1, run first | 1 of 1 | `capx-gpt-oss-fixes-solver-patch-20261206-162030` |
| 16:23:19 to 16:30:44 | GPT-OSS-20B | steps 1 and 2 | 10 | 10 of 10 | `capx-gpt-oss-fixes-solver-patch-20261206-162319` |
| 16:31:19 to 16:37:48 | GPT-OSS-20B | steps 1 and 2 | 10 | 10 of 10 | `capx-gpt-oss-fixes-solver-patch-20261206-163119` |
| 16:37:56 to 16:41:09 | Reference program | steps 1 and 2 | 10 | 10 of 10 | `capx-position-measure-truth-top-grasp-solver-patch-20261206-163756` |

All five ended with exit status 0 and inside their time limits (178 s for
one trial, 918 s for ten, 394 s for the reference program's ten). Each run
folder holds `solver-report.txt` and `call-report.txt` (the reference
program's holds `truth-report.txt`), written by the same scripts as the
figures of the sections above.

**Answer: yes. With both steps every answer of the solver put the hand on
the point.** "Off" is 1 mm or more; the first column is the last run with
CaP-X as released (section above).

| Question | 13:15, as released | 16:23, both steps | 16:31, both steps |
|---|---|---|---|
| Point above the grasp | 7 of 10 off | 0 of 11 | 0 of 10 |
| Grasp point | 1 of 10 | 0 of 10 | 0 of 10 |
| Lift after the grasp | 4 of 10 | 0 of 10 | 0 of 10 |
| Point above the place | 3 of 10 | 0 of 11 | 0 of 10 |
| Place point | 0 of 10 | 0 of 10 | 0 of 10 |
| Move up after the release | 0 of 10 | 0 of 10 | 0 of 10 |
| Each trial's first point | 7 of 10 | 0 of 10 | 0 of 10 |

- Questions per point: 1 as released; 1 to 15 with the repair. For 17 of the
  62 points at 16:23 and 13 of the 60 at 16:31, CaP-X used all 15 questions
  and the joints were still changing by more than 0.001; the hand was on the
  point in all of them. (The comparison questions of the section above showed
  the same for 10 of 59 points.)
- CaP-X's function asks 5 times when it is given no other number. After 5
  questions the hand would already have been on the point for every point
  for which the report holds that figure (42 of 62 at 16:23, all 60 at
  16:31).

**Where the arm stopped.** From `call-report.txt`; millimeters; "beside" is 2
mm or more sideways of the point the hand was sent to when CaP-X's motion
ended.

| | 13:15, as released | 16:23, both steps | 16:31, both steps |
|---|---|---|---|
| Motions to a point that ended by CaP-X's 100 steps and not by arriving | 0 of 40 | 0 of 62 | 0 of 60 |
| The same for `home_pose` | 0 of 17 | 0 of 15 | 1 of 18 |
| All joints together from their target when a motion to a point ended (CaP-X stops below 0.02 rad) | 0.0163 to 0.0197 | 0.0163 to 0.0198 | 0.0163 to 0.0194 |
| Hand beside the grasp point | 1 of 10 (13 sideways, 8 above) | 1 of 10 (8 sideways, 7 above) | 0 of 10 |
| Hand beside the point of the lift | 4 of 10 (up to 12 sideways, 17 below) | 0 of 10 | 0 of 10 |
| Hand beside the place point | 0 of 10 | 0 of 10 | 0 of 10 |
| Hand beside the point of the move up | 0 of 10 | 0 of 10 | 0 of 10 |
| Hand beside the point above the grasp, where the first of a call's two motions stops | not printed then | 3 of 11 (up to 3 sideways) | 1 of 10 (2 sideways) |
| Hand beside the point above the place, the same | not printed then | 10 of 11 (up to 7 sideways) | 9 of 10 (up to 5 sideways) |
| Farthest one joint travelled in one motion | not printed then | 3.58 rad | 3.58 rad |

- The one `home_pose` motion counted as ended by CaP-X's steps is the first
  call of trial 5 at 16:31. Its line printed 0.0200 rad, CaP-X's own limit,
  so four decimals cannot tell whether it stopped just below the limit or
  ran out of steps. `home_pose` sends fixed joint values and does not ask
  the solver (`capx/integrations/franka/control.py:503-526`), so the repair
  does not touch it. The other `home_pose` motions ended 0.0163 to 0.0198 rad
  from their target at 13:15 and 0.0165 to 0.0193 at 16:23.
- What is left beside a point is CaP-X's motion, not its solver: the motion
  ends when the joints are together within 0.02 rad of their target. At the
  two "points above" the hand is then still up to 7 mm away sideways, and
  the call's second motion starts from there.
- The one grasp of 16:23 that ended beside its point is trial 9. The solver's
  answer was on the point and the joints were 0.019 rad from their target,
  yet the hand stood 8 sideways of and 7 above the point. The distance
  between the two cubes' centers changed from 68 to 62 as the hand arrived,
  so a cube was moved, and the fingers closed at 0.61 (0.49 to 0.51 in the
  nine other trials). The grasp point itself lay 4 sideways of the cube's
  center (0 to 1 in the nine others); it comes from this workshop's grasp
  function, not from the solver. Why it was off is not determined. The cube
  was still grasped and stacked, 2 off the green cube's center.

**Stacked trials.** With both steps: 1 of 1, 10 of 10 and 10 of 10. The same
kind of run with CaP-X as released and the prompt rule: 1 of 1 twice, 9 of 10
and 10 of 10. The reference program: 10 of 10 with both steps, 31 of 31
without. No gain in stacked trials is claimed: ten trials cannot show one
against 9 and 10 of 10, and the cubes lie elsewhere in every run. In the
reference program's ten trials the gripper arrived 0 to 1 sideways of and 1
to 7 above the grasp point (0 to 2 and 1 to 7 in its 31 trials without the
change).

**What this does not show, and what is still open.**

- The 6 of 490 targets the solver still misses (hand turned 45 degrees, far
  from the base) did not occur as a miss in these runs: 0 of 122 answers were
  off. Turning the hand the other way for such a cube would be a change to
  this workshop's grasp; not built.
- CaP-X still keeps the solver's last answer from one trial to the next
  (others reported this in a comment on CaP-X issue 29). Step 2 only acts
  when there is no answer yet. With the question asked again, each trial's
  first point was on the point in 20 of 20.
- For a quarter of the points the answer was still changing when CaP-X
  stopped asking after 15 questions (30 of 122). The hand was on the point;
  whether the arm's posture matters there is not measured.
- The real robot's path in `goto_pose` is unchanged and was not run. No
  other task of CaP-X was run with the change.
- Whether the change raises the share of stacked trials for CaP-X as
  released, with its own cube position and grasp planner, is not measured.

## GaP (Graph-as-Policy)

Ryzers commit `1c7893b`, package `packages/robotics/gap`. Its `config.yaml`
pins GaP at commit `a7bdaf3`, the skills collection open-robot-skills at
`752dfbd` and SAM 3 at `b26a5f3`.

### The image and the package's own check, 4 December 2026

- Base image: the registry's tag
  `rocm/pytorch:rocm7.14_ubuntu24.04_py3.12_pytorch_release_2.12.0` points at
  the digest the package pins (`sha256:c38eeda8…`, `config.yaml:4`). The
  certificate base image used here begins with that image's 10 layers, in
  order, and adds 2 layers.
- Build: `ryzers build --name gap --init_image
  ryzers-base-company-certificates:rocm7.14 gap`. Exit status 0, 11 minutes
  47 seconds (13:39:24 to 13:51:11), image `gap:latest`, 84.9 GB. Job
  `gap-build-1796387964`.
- Check: `ryzers run --name gap` ended with "GaP / ROCm smoke test PASSED",
  exit status 0, in 41 seconds (13:51:28 to 13:52:09). PyTorch
  2.12.0+rocm7.14.0 names its device "AMD Radeon 8060S Graphics"; 184 of GaP's
  tests passed and 4 were skipped; the seven tool bundles started (`curve`,
  `gemini-er`, `geometry`, `grounding-dino`, `molmo`, `sam3`, `vlm`). Job
  `gap-check-1796388688`.
- The Ryzers package changes GaP while it builds the image
  (`apply_overrides.py`, `prepare_grocery.py`, `patch_skills.py`,
  `Dockerfile:61-72`): motion planning with cuRobo, which needs an NVIDIA
  card, is replaced by PyRoKI, and what the image cannot run is put into
  `/ryzers/open-robot-skills-unsupported` (it holds 13 skill folders and the
  `curobo` tool bundle). This is Ryzers as it ships; nothing of it is mine.

### What GaP asks of a model (read in the image, no model was called)

Picture questions while a graph runs (tool bundle `vlm`,
`/ryzers/open-robot-skills/tools/vlm/tools.py`):

- One request holds a short text and one picture: two object close-ups side by
  side (two tiles of 384 pixels) with the question "A or B?", or one close-up
  with a yes or no question
  (`examples/libero_quickstart/graph/scripts/target/perceive_dino_vlm.py:338-353`
  and `:421-458`).
- The answer may be up to 1,024 tokens, at temperature 0 (`tools.py:121-127`,
  `tools.py:196-208`).
- The server is set with `GAP_VLM_BASE_URL` and `GAP_VLM_MODEL`
  (`tools.py:184-188`). Both shipped graphs ask such questions.

Writing a graph (`gap generate`, `gap/agent/llm.py`):

- Text only; the writer sends no picture. Three of its four roles call
  functions through the OpenAI tools interface (`llm.py:343-344`, the `tools:`
  lists in `gap/agent/prompts/*.md`).
- GaP's own prompt for the bowl sentence is 50,742 characters for the
  coordinator and 57,309 characters for the largest subgraph writer checked
  (skill `transporting-objects`). Counted with the tokenizers of ten local
  models that is 12,645 to 14,160 tokens and 14,857 to 17,092 tokens.
- Each answer may be up to 20,480 tokens, and up to four requests are sent at
  the same time (`max_tokens` and `max_concurrent_requests`, GaP's defaults in
  `docs/source/authoring/llm-providers.md:137-138`).

### How often a shipped graph can be repeated

`gap run` has no option for a seed or for a number of trials. It makes the
simulator without a seed (`gap/cli/run.py:181-183`), and without a seed the
loader takes starting state 0 (`gap/envs/loader.py:163-166`). GaP's seeded
trials are in its trial runner (`gap/agent/parallel.py:590`), which
`gap benchmark` uses together with writing a new graph for each task. The
runs below confirm it for the soup-can graph: GaP's perception cache, whose key
is made from the camera pictures and the model's name, gave the same two keys
in all ten runs.

### GaP's two shipped graphs with Gemma 4 E4B on this computer, 4 December 2026

The commands are the README's `gap run <graph> --sim <suite>/<task>`, one call
per run, one run after the other (script
`scripts/gap_shipped_graph_in_ryzers.sh`). Counted is the line
`reward: … success=True|False` that GaP prints after a run. The soup-can graph
ran 10 times. The grocery graph was planned for 10 runs and stopped after 5 on
the user's order.

The picture questions were answered on this computer by Gemma 4 E4B
(`ggml-org/gemma-4-E4B-it-GGUF:Q4_0`, already in the Hugging Face cache),
served by llama.cpp's `llama-server` from the CaP-X image with a context of
8,192 tokens and one slot (script `scripts/gap_model_server_in_ryzers.sh`, job
`gap-model-server-1796390451`). GaP reaches it through its documented
settings `GAP_VLM_BASE_URL` and `GAP_VLM_MODEL`; no key is set. GaP's own
`gap check --probe` still prints "vlm: openrouter MISSING … no OpenRouter API
key" in that setup, while its tool line says `[tool] vlm: READY` and the
picture requests are answered.

Soup can into the basket, `examples/libero_quickstart/graph` on
`libero_object_all_variance/0`, job `gap-quickstart-1796390507`, results in
`third_party/Ryzers/packages/robotics/gap/outputs/quickstart-20261204-132148/`:

- `success=True` in 10 of 10 runs, reward 1.0000 each, a video of every run.
- Run 1 took 335.5 seconds. Runs 2 to 10 took 34.0 to 35.6 seconds each.
- All ten runs start from the same scene, and GaP as shipped keeps its
  perception answers: run 1 asked the picture model (2 perception steps,
  "cache MISS"), runs 2 to 10 replayed run 1's answers (2 "cache HIT" each).
  So the picture model was judged once, not ten times. The ten runs show that
  the grasp and the placing repeat; they are not ten independent trials.
- What Gemma answered in run 1: GaP's "A or B" rounds ended with one box for
  the soup can ("VLM tournament selected box 0"); to GaP's yes-or-no check of
  the close-up Gemma answered "NO. The image does not provide enough detail to
  confirm that the can contains alphabet soup.", and "NO" again after GaP's
  second try. GaP then went on with its "conservative exterior fallback", and
  the run ended with reward 1.0000. For the basket Gemma answered "YES. The
  object is a woven container designed to hold items."
- Picture requests, counted in the model server's log: 22 in run 1, none in
  runs 2 to 10. The model worked a median of 7.6 seconds on one request, 173
  seconds in all.

Grocery packing, `examples/grocery_packing_pyroki/packing_graph` on
`libero_object_packing/0`, job `gap-grocery-1796391280`, results in
`third_party/Ryzers/packages/robotics/gap/outputs/grocery-20261204-133440/`:

- `success=True` in 5 of 5 runs, reward 1.0000 each, a video of every run. The
  job was stopped from outside at the start of run 6, so its exit status is 1
  and it wrote no `summary.txt`; each run has its own log and exit file.
- The runs took 1,242.9, 1,030.0, 1,022.7, 1,037.3 and 1,050.1 seconds.
- Each run has 7 pick rounds. After each round GaP asks the picture model
  whether everything is packed; Gemma answered "NO" six times and then "YES"
  in every run.
- Here the picture model is asked in every run, because the scene changes
  while items are packed: 14 perception steps asked in run 1, and 12 asked
  with 2 replayed in each of runs 2 to 5. Picture requests from the server's
  log: 85 in run 1 and 70 in each later run. The model worked a median of 7.2
  to 7.6 seconds on one request (longest 22.7 seconds), 564 to 727 seconds per
  run.
- GaP's yes-or-no check of the close-up accepted 5 or 6 picks per run and
  rejected one per run; in four of the five runs GaP used its "conservative
  exterior fallback" once.

### The same two graphs with Gemini from Google, 4 December 2026

The rule "no hosted service" was lifted by the user for this one comparison.

Setup, and where it departs from the Ryzers README:

- The README sends picture questions to OpenRouter with a key in
  `OPENROUTER_API_KEY`. Here they go to Google's own OpenAI-compatible address
  `https://generativelanguage.googleapis.com/v1beta/openai`, with a key of
  Google's free tier kept in `~/.config/gemini/key`. No OpenRouter key exists
  on this computer. GaP is pointed there with its documented settings
  `GAP_VLM_BASE_URL`, `GAP_VLM_MODEL` and `GAP_VLM_API_KEY`.
- Model: `gemini-3.1-flash-lite`. GaP's default name is
  `gemini-3.1-flash-lite-preview` (`tools/vlm/tools.py:63`). Google's
  deprecations page lists that name with the shutdown date 25 May 2026 and the
  replacement `gemini-3.1-flash-lite`. A request under the old name was still
  answered on 4 December 2026 at 16:53 (HTTP 200), and Google's model list
  names both. Reported as
  [Ryzers issue 110](https://github.com/AMDResearch/Ryzers/issues/110).
- A relay of this workshop stands between GaP and Google
  (`scripts/picture_request_relay.py`, tests in
  `tests/test_picture_request_relay.py`). GaP tries a picture request three
  times and then ends the run (`tools/vlm/tools.py:121-123`, fixed values).
  Google's free tier refused many requests with HTTP 503 "high demand", so the
  user ordered that refused requests be sent again. The relay does only that;
  it changes no request and no answer, and GaP is not edited. This departs
  from the baseline's rule that nothing is retried, and it applies to the
  Gemini runs only.

Soup can, without the relay, job `gap-google-quickstart-1796396935`, results in
`quickstart-google-20261204-150855/`:

- `success=True` in 9 of 10 runs. Run 1 failed after 35.7 seconds with "vlm:
  backend unavailable after 3 attempts": Google had refused three tries in a
  row. In the whole job GaP logged 17 failed tries (15 with HTTP 503, 2
  without an answer in time).
- Run 2 succeeded in 433.0 seconds. Runs 3 to 10 replayed run 2's answers in
  34.8 to 35.2 seconds each.

Soup can, with the first version of the relay, job
`gap-google-relay-quickstart-1796397908`, results in
`quickstart-google-20261204-152508/`:

- `success=True` in 9 of 10 runs. Run 1 failed after 581.0 seconds. The relay
  sent all 23 refused tries again, but seven requests were taken by Google and
  never answered, and this version of the relay waited 100 seconds on each
  without sending it again. That was a defect of the relay; it now sends a
  request again after 30 seconds without an answer.
- Run 2 succeeded in 552.8 seconds. Runs 3 to 10 replayed its answers in 35.0
  to 35.9 seconds each.
- What Gemini answered in run 2: to the close-up check "YES. The object is a
  can featuring blue and yellow colors with text that appears to read
  "alphabet soup."", and for the basket "YES. The object is a woven container
  with a fabric liner, which is characteristic of a storage basket."

Grocery packing, with the repaired relay, job
`gap-google-relay-grocery-1796399582`, results in
`grocery-google-20261204-155302/`:

- `success=True` in 2 of 2 runs, in 1,910.2 and 1,641.4 seconds. Five runs
  were started; the job was stopped at the start of run 3 on the user's order,
  so its exit status is 1 and it wrote no `summary.txt`.
- Run 1: 85 requests answered; 62 tries were refused with HTTP 503 and 22 got
  no answer within 30 seconds, and all were sent again. Run 2: 70 answered, 25
  refused, 21 without an answer. Three requests ran out of the relay's 100
  seconds and were repeated by GaP itself. No picture question was lost, and
  no HTTP 429 (quota) appeared in any job.
- One answered request took a median of 10.0 seconds including its repeats
  (longest 81.7 seconds), 2,723 seconds over the 158 requests of the job.
- The course of a run was the same as with Gemma: 7 pick rounds, six "NO" and
  then "YES" to the all-packed question.

Gemma 4 E4B on this computer beside Gemini on Google's free tier:

| | Gemma 4 E4B, local | Gemini 3.1 Flash-Lite, Google free tier |
|---|---|---|
| Soup can | 10 of 10 | 9 of 10, in both attempts |
| Grocery packing | 5 of 5 | 2 of 2 |
| Soup-can run in which the model is asked | 335.5 s | 433.0 s and 552.8 s |
| Grocery run 1 | 1,242.9 s | 1,910.2 s |
| Grocery run 2 | 1,030.0 s | 1,641.4 s |
| Tries the service refused or left unanswered | none | 130 in the two grocery runs |

- Whenever the model was answered, the robot succeeded with either model. Both
  failed Gemini runs ended because Google did not answer, not because Gemini
  answered wrongly.
- The two models differed in one answer: on the close-up of the soup can Gemma
  said "NO" twice and GaP fell back to its cautious default; Gemini said "YES"
  and named the can. The run succeeded either way.
- Gemini's times are those of the free tier on that afternoon. A paid tier was
  not tested.

### Writing a graph for a bowl stacking task with Gemma 4 E4B, 4 December 2026

GaP ships no cube stacking task. The nearest shipped task is LIBERO's
`libero_90/17`, file
`KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl.bddl`. The
sentence given to GaP was the file name's: "stack the middle black bowl on the
back black bowl". A finding in the shipped file: its own `:language` line says
"stack the black bowl in the middle on the black bowl at the front", while its
goal is `(On akita_black_bowl_2 akita_black_bowl_3)`.

- Writer: Gemma 4 E4B on this computer, `llama-server` with four slots and
  262,144 tokens of context, which the server divided into 65,536 per slot
  (job `gap-writer-server-1796403239`). GaP was pointed at it with a settings
  file as its documentation describes for a local server
  (`docs/source/authoring/llm-providers.md`): `provider: openrouter`, the
  model's name, `endpoint: http://127.0.0.1:11434/v1`, no key.
- Command: `gap generate "<sentence>" --config writer.yaml --out
  outputs/bowl_stack` (script `scripts/gap_generate_graph_in_ryzers.sh`, job
  `gap-generate-bowl-1796403261`).
- Result: no valid graph. `gap generate` ended with exit status 1 after 1,105
  seconds and 22 requests to the writer. GaP had the whole graph written three
  times, which is its own limit, and rejected each on its own validation:
  first "node 'container_perception' has no outgoing edge or conditional",
  then "subgraph names skill 'transporting-objects' but no script node run",
  and last three errors, among them "input 'container_obb' … is unbound at
  call site 'transport_to_back_bowl'".
- The model was not short of room or speed: the first request held 14,119
  tokens and was answered with 2,919 tokens in 75 seconds, at about 43 tokens
  per second.
- So the 10 runs of a generated graph did not take place. Not tried: a larger
  local model as the writer, and Gemini as the writer. The Ryzers README's own
  example writes a graph with `google/gemini-3.1-pro-preview` through
  OpenRouter; Google's pricing page, read on 4 December 2026, lists no free
  tier for that model.
- What GaP left is in `outputs/bowl_stack/task_00/` (the rejected graph and
  every answer of the model under `agent_traces/`) and
  `outputs/bowl_stack-generate/generate.log`.
