# Research: what CaP-X and GaP can add to controlling a Franka arm

Written between 4 and 7 December 2026. The measured figures of this
workshop are in [RESULTS.md](RESULTS.md); this file sets them beside what
the two methods' own papers and documents say, and beside what other
papers report.

- **CaP-X** (Code-as-Policy): a language model writes a Python program that
  moves the arm. Its code is
  [github.com/capgym/cap-x](https://github.com/capgym/cap-x). "CaP-X as
  shipped" in this file means that code at commit `53e9966`, unchanged. It
  is the commit that AMD's Ryzers package
  ([packages/robotics/capx](https://github.com/AMDResearch/Ryzers/tree/main/packages/robotics/capx))
  builds into its image, so what this file finds wrong in CaP-X as shipped
  is in that package's image too
  ([the codebases](#the-codebases-the-repairs-apply-to)).
- **GaP** (Graph-as-Policy): language models write a graph of skills. The
  graph is checked, stored, and then run.
- **VLA** (vision-language-action model): a trained network that turns
  camera pictures and a sentence directly into arm motion. Examples named
  below: π0.5, MolmoAct2, SmolVLA.
- **VLM** (vision-language model, called "picture model" in this file): a
  model that takes a picture and a text and answers in text. Examples
  below: Gemma 4 E4B, Gemini 3.1 Flash-Lite.

<a id="models-evaluated"></a>
## Models evaluated

What works and what does not, in short. Every count is in
[RESULTS.md](RESULTS.md).

- **GPT-OSS-20B writes the robot program, on this computer.** With CaP-X as
  shipped its programs stacked the cube in 1 and 2 of 10 trials. With the
  four repairs they stacked it in 10 of 10, twice
  ([the problems and their fixes](#problems-and-fixes)).
- **SAM 3 (Segment Anything Model 3) finds the cubes, and finds them
  right.** Its mask lay on the cube and was the same, pixel for pixel, for
  the same picture. The wrong cube position came from the step after it
  ([the measurement](RESULTS.md#why-cap-xs-cube-position-is-off-and-changes-although-sam-3-finds-the-cube-6-december-2026)).
- **Contact-GraspNet, CaP-X's grasp planner, does not fit this task.** Its
  grasps were off the cube's center and tilted; the reference program lost
  most of its failed trials there. For the cubes a straight-down grasp takes
  its place ([the measurement](RESULTS.md#the-reference-program-with-a-straight-down-grasp-instead-of-cap-xs-grasp-planner-6-december-2026)).
- **OWLv2 with SAM 2**, CaP-X's other way to find the cubes, for which the
  Ryzers package adds the settings file, was measured as shipped only (1 and
  3 of 10 with GPT-OSS-20B) and not repaired.
- **A picture model as the judge of the stacking.** CaP-X's settings with
  several turns and a picture comparison (Gemini 3.1 Flash-Lite writing the
  programs, Gemma 4 E4B on this computer comparing the pictures) stacked 3
  of 10: the picture model's verdict could not decide when the stacking was
  finished. With a measured position check as the judge: 9 of 10
  ([Finding 6](#finding-6)).
- **Gemma 4 E4B against Gemini 3.1 Flash-Lite as the picture model.** Asked
  directly whether the red cube is on the green cube, Gemini was right in
  114 of 114 answers and Gemma in 65 of 114. To the request CaP-X itself
  sends in a run, Gemini was right in 21 of 30 answers and Gemma in 15 to
  16 of 30. Nearly all of Gemma's errors are one error: it says
  "stacked" when the red cube lies on the table near the green cube
  ([the comparison](#gemma-against-gemini)).
- **No VLA (vision-language-action model) is run here.** The arm is moved by
  the written program, SAM 3 and a joint solver. VLAs appear only as
  published figures ([Finding 4](#finding-4)).
- **GaP (Graph-as-Policy)**, the second method Ryzers ships for this arm, was
  measured as shipped: its two shipped graphs succeeded in 15 of 15 runs with
  a local picture model; writing a new graph with a small local model failed
  ([Other measured setups](#other-measured-setups)).

<a id="fixes"></a>
<a id="problems-and-fixes"></a>
## What we fixed, and what each fix gained in cube stacking

**The short answer.** CaP-X as shipped in
[github.com/capgym/cap-x](https://github.com/capgym/cap-x) (commit `53e9966`)
loses most cube stacking trials for four reasons. All four are in that
repository's own code. They are also in the image that AMD's Ryzers package
([packages/robotics/capx](https://github.com/AMDResearch/Ryzers/tree/main/packages/robotics/capx))
builds: the package takes that commit and changes none of the files
concerned ([the codebases](#the-codebases-the-repairs-apply-to)), and every
cube stacking trial of this workshop ran in that image. Three are faults in
CaP-X's functions: where the cube is taken to be, how the hand grasps it,
and how the arm is told to reach a point. One is a missing sentence in
CaP-X's prompt: what to do after the cube is let go. We repaired all four.
The repairs are in this workshop's folder; neither CaP-X's repository nor
the Ryzers package is changed by them. Repair 4 is reported to CaP-X
([issue 41](https://github.com/capgym/cap-x/issues/41)); nothing is reported
to Ryzers. With CaP-X as shipped, programs written by
GPT-OSS-20B, a small language model that runs on this computer, stacked the
cube in 3 of 20 trials (two runs of ten). With all four repairs they stacked
it in 20 of 20 (two runs of ten). CaP-X's own human-written reference
program went from 37 of 60 trials (six runs of ten) to 10 of 10.

**How to read the gains.** The repairs were added one on top of the other,
in the order they were found, and every step was measured in runs of ten
trials. Only repair 1 was also measured alone. "Gain" below therefore means
what that step added to the repairs before it, counted in stacked trials.
Ten trials per run show a large gain and cannot show a small one
([how to read the counts](#reading-the-counts)).

| | What was fixed | Where in [capgym/cap-x](https://github.com/capgym/cap-x) at commit `53e9966` | GPT-OSS-20B stacked, before → after | CaP-X's reference program stacked, before → after |
|---|---|---|---|---|
| [1](#fix-1) | The cube's position | `get_object_pose`, [control.py:139-277](https://github.com/capgym/cap-x/blob/53e9966/capx/integrations/franka/control.py#L139-L277) | 3 of 20 → 9 of 20 (repairs 1 and 2 were added together for this writer) | 37 of 60 → 17 of 30: no gain alone |
| [2](#fix-2) | The grasp | `sample_grasp_pose`, [control.py:279-415](https://github.com/capgym/cap-x/blob/53e9966/capx/integrations/franka/control.py#L279-L415) | (together with repair 1, above) | 17 of 30 → 30 of 30 |
| [3](#fix-3) | The prompt: what to do after the release | the prompt, [franka_pick_place.py:3-16](https://github.com/capgym/cap-x/blob/53e9966/capx/envs/tasks/franka/franka_pick_place.py#L3-L16) | 9 of 20 → 19 of 20 | not run: it already moves up after the release |
| [4](#fix-4) | The question to the joint solver | `goto_pose`, [control.py:417-501](https://github.com/capgym/cap-x/blob/53e9966/capx/integrations/franka/control.py#L417-L501) | 19 of 20 → 20 of 20: no gain claimed | 30 of 30 → 10 of 10: nothing left to gain |

The measurements behind every count, the code of each repair and its tests
are in `RESULTS.md`, [The four repairs in short](RESULTS.md#the-four-repairs-in-short-6-december-2026). What the
CaP-X paper and CaP-X's repository say about the same four things is in
[Finding 7](#finding-7). Whether the gap between the human program and the
language model's programs comes from back prompting is tested in
[its own section](#back-prompting).

### The codebases the repairs apply to

| Codebase | Version | What the repairs touch in it | Edited? |
|---|---|---|---|
| **CaP-X**, [capgym/cap-x](https://github.com/capgym/cap-x) | commit [`53e9966`](https://github.com/capgym/cap-x/commit/53e9966d7a8e2fa7494676772bccc35280f5c0ed), the one inside the Ryzers image (a merge of 9 April 2026) | Repair 1: `get_object_pose`, [control.py:139-277](https://github.com/capgym/cap-x/blob/53e9966/capx/integrations/franka/control.py#L139-L277). Repair 2: `sample_grasp_pose`, [control.py:279-415](https://github.com/capgym/cap-x/blob/53e9966/capx/integrations/franka/control.py#L279-L415). Repair 3: the task prompt, [franka_pick_place.py:3-16](https://github.com/capgym/cap-x/blob/53e9966/capx/envs/tasks/franka/franka_pick_place.py#L3-L16); a settings file may replace it ([base.py:106-110](https://github.com/capgym/cap-x/blob/53e9966/capx/envs/tasks/base.py#L106-L110)) and CaP-X adds the function descriptions after it ([base.py:139-151](https://github.com/capgym/cap-x/blob/53e9966/capx/envs/tasks/base.py#L139-L151)). Repair 4: `goto_pose`, [control.py:417-501](https://github.com/capgym/cap-x/blob/53e9966/capx/integrations/franka/control.py#L417-L501), and CaP-X's own repeat function `solve_ik_with_convergence`, [common.py:66-98](https://github.com/capgym/cap-x/blob/53e9966/capx/integrations/franka/common.py#L66-L98) | Repairs 1 to 3: no file is edited; a run's settings file hands CaP-X the replacements. Repair 4: one patch to `control.py`, applied only inside a run's container |
| **Open3D**, [isl-org/Open3D](https://github.com/isl-org/Open3D), a library for 3D data | the version in the image (not read here) | Repair 1: CaP-X calls its `get_oriented_bounding_box()` at `control.py:248`, and the box it returned was the wrong one | No |
| **Contact-GraspNet**, CaP-X's build [uynitsuj/contact_graspnet_pytorch](https://github.com/uynitsuj/contact_graspnet_pytorch) of NVIDIA's [NVlabs/contact_graspnet](https://github.com/NVlabs/contact_graspnet) | the build CaP-X uses | Repair 2: the grasp planner behind `sample_grasp_pose`, which takes its best-scored grasp (`control.py:393`) | No. Its server is still started; no grasp is asked from it |
| **PyRoKI**, [chungmin99/pyroki](https://github.com/chungmin99/pyroki), a kinematics solver | the version in the image (not read here) | Repair 4: the joint solver, which CaP-X serves from [launch_pyroki_server.py](https://github.com/capgym/cap-x/blob/53e9966/capx/serving/launch_pyroki_server.py) | No |
| **Ryzers**, [AMDResearch/Ryzers](https://github.com/AMDResearch/Ryzers) | commit `1c7893b`, still the newest of its `main` branch on 7 December 2026, with the same build file; package [packages/robotics/capx](https://github.com/AMDResearch/Ryzers/tree/main/packages/robotics/capx) | Builds the image that holds CaP-X: it clones `capgym/cap-x` and checks out commit `53e9966` (its `Dockerfile:66-67`). After that it adds one line to `capx/integrations/__init__.py`, changes one waiting time in `capx/envs/runner.py` and adds two files (`Dockerfile:151-179`). None of these is a file the repairs apply to. **So the image has all four faults**, and every cube stacking trial of this workshop ran in it. One of the two added files is the package's own settings file `franka_robosuite_cube_stack_sam2.yaml`: OWLv2 and SAM 2 find the cubes, the functions are CaP-X's same set. It was measured as shipped only: the reference program stacked 5 of 10 twice, GPT-OSS-20B 3 and 1 of 10. Which of the faults lose trials there was not measured. Nothing about the four faults is reported to Ryzers | No |
| **This workshop** | this folder | Where the repairs live: `scripts/capx_stack_check_config.py`, `scripts/capx_franka_api_with_fixes.py`, `scripts/capx_solver_patch_in_ryzers.sh` and the two patch files in `issues/` | – |

<a id="fix-1"></a>
### Repair 1: the cube's position

- **What it applies to.** CaP-X's `get_object_pose`
  ([control.py:139-277](https://github.com/capgym/cap-x/blob/53e9966/capx/integrations/franka/control.py#L139-L277)).
  SAM 3 (Segment Anything Model 3) gives a mask of the cube; CaP-X takes the
  depth points under it, drops outlying points (line 246) and lets Open3D fit
  a box around them with `get_oriented_bounding_box()` (line 248). The box's
  center and side lengths are the answer.
- **What was wrong.** The fitted box's center lay 7 to 17 mm from the cube's
  center, the box was turned by 39 to 61 degrees against the upright cube,
  and the center changed when the points were moved by 0.001 mm. SAM 3 was
  not the cause: its mask lay on the cube and was the same, pixel for pixel,
  for the same picture. Also, the first picture of a trial shows both cubes
  11.5 mm above where they rest, because CaP-X lets them fall after the reset
  without renewing its observation.
- **What we changed.** The camera picture is renewed, SAM 3 is asked as CaP-X
  asks it, and the box is taken along the axes of the robot's base around the
  same points.
- **Where our change is.** `base_box_object_pose` in
  `scripts/capx_stack_check_config.py`, handed to the written program under
  CaP-X's own name `get_object_pose` by the class `FrankaControlApiWithFixes`
  in `scripts/capx_franka_api_with_fixes.py`. No file of CaP-X is edited.
- **What it gained.** The position is right: the box's center is within 1.5
  mm of the cube's center in each direction, the same every time (before: 7
  to 17 mm off and changing). In stacked trials it gained nothing by itself:
  the reference program stacked 5, 6 and 6 of 10 against 4 to 9 of 10, because
  its trials were then lost at the grasp ([repair 2](#fix-2)).
- **Reported to CaP-X.** Not yet. Measurements:
  [why the position is off](RESULTS.md#why-cap-xs-cube-position-is-off-and-changes-although-sam-3-finds-the-cube-6-december-2026) and
  [the reference program with the new position](RESULTS.md#the-reference-program-with-the-cube-position-taken-without-the-box-fit-6-december-2026).

<a id="fix-2"></a>
### Repair 2: the grasp

- **What it applies to.** CaP-X's `sample_grasp_pose`
  ([control.py:279-415](https://github.com/capgym/cap-x/blob/53e9966/capx/integrations/franka/control.py#L279-L415)).
  It asks the grasp planner Contact-GraspNet and takes the best-scored grasp
  (line 393). CaP-X's own setup with the simulator's exact values grasps
  differently: at the cube's center with the hand straight down
  ([control_privileged.py:93-110](https://github.com/capgym/cap-x/blob/53e9966/capx/integrations/franka/control_privileged.py#L93-L110)).
- **What was wrong.** In ten trials the grasp point was 2 to 19 mm from the
  red cube's center in nine and 35 mm in one, and the gripper was tilted 6 to
  31 degrees against straight down in nine and 66 degrees in one. Of the
  reference program's 14 failed trials with repair 1 in place, 9 were lost at
  the grasp and 4 when the tilted hand turned back after the cube was set
  down.
- **What we changed.** The gripper comes straight down at the cube's center
  from repair 1, turned about the vertical so that the two fingers close on
  two opposite faces of the cube.
- **Where our change is.** `top_grasp_pose` in
  `scripts/capx_stack_check_config.py`, handed to the program as
  `sample_grasp_pose` by the same class. No file of CaP-X is edited.
  Contact-GraspNet's server is still started; no grasp is asked from it.
- **What it gained.** The reference program stacked 10 of 10 three times
  (30 of 30), against 5, 6 and 6 of 10 with repair 1 alone; on the same
  morning 31 of 31 trials with the straight-down grasp against 17 of 31 with
  the planner. Its limit: it fits an object that stands flat, is narrower than
  the open gripper and can be reached from above ([limits](#limits)).
- **Reported to CaP-X.** Not yet. Measurements:
  [the straight-down grasp](RESULTS.md#the-reference-program-with-a-straight-down-grasp-instead-of-cap-xs-grasp-planner-6-december-2026).

<a id="fix-3"></a>
### Repair 3: one sentence in the prompt

- **What it applies to.** The text CaP-X sends the program writer: `PROMPT`
  in
  [franka_pick_place.py:3-16](https://github.com/capgym/cap-x/blob/53e9966/capx/envs/tasks/franka/franka_pick_place.py#L3-L16),
  whose six "Key rules" are lines 8 to 13. A run's settings file may replace
  it with its own `prompt`
  ([base.py:106-110](https://github.com/capgym/cap-x/blob/53e9966/capx/envs/tasks/base.py#L106-L110)).
- **What was wrong.** None of the six rules says what to do after the cube is
  released. CaP-X's own human-written reference program, in the same file,
  moves the gripper 0.1 m straight up there
  ([lines 44-47](https://github.com/capgym/cap-x/blob/53e9966/capx/envs/tasks/franka/franka_pick_place.py#L44-L47)).
  The programs GPT-OSS-20B wrote went to the home pose instead, 23 of 32 of
  them straight from the release. `home_pose()` moves all seven joints at
  once, so the hand does not rise first: in the one run that measured it,
  that move knocked 6 of 7 well-placed cubes off the green cube.
- **What we changed.** One line was added as the last Key rule: "After
  releasing the cube, retract the gripper straight up (at least +0.1m in Z)
  before any other motion."
- **Where our change is.** `RETRACT_RULE` and `prompt_with_retract_rule` in
  `scripts/capx_stack_check_config.py`, handed to CaP-X through the settings
  file's `prompt`; as a change to CaP-X's own task file in
  `issues/capx-task-prompt-retract-after-release.patch`.
- **What it gained.** GPT-OSS-20B stacked 9 and 10 of 10 with the rule,
  against 6 and 3 of 10 without it. All 22 programs of the first four runs
  with the rule moved the gripper up first, and no cube was knocked off. The
  reference program needs no rule, because it already moves up.
- **Reported to CaP-X.** No report is open; a draft is in
  `issues/capx-task-prompt-retract-after-release.md`. The prompt in detail,
  and how it compares with CaP-X's other prompts and the paper:
  [the prompt](#prompt-in-detail) and [back prompting](#back-prompting).
  Measurements: [what the hand does at each move](RESULTS.md#what-the-hand-and-the-cube-do-at-each-move-of-a-gpt-oss-20b-program-6-december-2026)
  and [the rule](RESULTS.md#one-rule-added-to-cap-xs-prompt-move-the-hand-up-after-releasing-the-cube-6-december-2026).

<a id="fix-4"></a>
### Repair 4: the question to the joint solver

- **What it applies to.** CaP-X's `goto_pose`
  ([control.py:417-501](https://github.com/capgym/cap-x/blob/53e9966/capx/integrations/franka/control.py#L417-L501)).
  It asks the inverse-kinematics solver (PyRoKI, the program that turns a
  point for the hand into angles for the arm's seven joints) once per point
  and hands it the previous answer (lines 450-458 and 477-485). A loop that
  would ask again stands in the file commented out (lines 461-471 and
  488-498). CaP-X's own repeat function is
  [`solve_ik_with_convergence`](https://github.com/capgym/cap-x/blob/53e9966/capx/integrations/franka/common.py#L66-L98).
- **What was wrong.** Given a previous answer, the solver moves a joint at
  most 0.435 or 0.522 rad away from it. When a point needed a larger step, the
  one answer left the hand beside the point: 15 of 60 points were 1 mm or
  more off, up to 57.6 mm. A far cube needs the arm stretched, which is a
  large step of the elbow, so far cubes are missed.
- **What we changed.** `goto_pose` asks again with CaP-X's own function for
  that, up to 15 times, until the answer no longer changes. When there is no
  previous answer it gives the solver the joints the arm holds, as CaP-X does
  for its LIBERO tasks.
- **Where our change is.** `issues/capx-goto-pose-repeat-solver.patch`, a
  change to CaP-X's `control.py`; the only place where this workshop changes
  CaP-X itself. `scripts/capx_solver_patch_in_ryzers.sh` applies it inside a
  run's container when the run is started with the word `solver-patch`; the
  image stays as built.
- **What it gained.** Every answer of the solver put the hand on its point (0
  of 122 points off, against 15 of 60). Stacked: 10 and 10 of 10 against 9
  and 10 of 10 before it. No gain in stacked trials is claimed: ten trials
  cannot show one.
- **Reported to CaP-X.**
  [Issue 41](https://github.com/capgym/cap-x/issues/41). Measurements:
  [why the hand misses a point](RESULTS.md#why-the-hand-misses-a-point-cap-x-asks-its-joint-solver-once-and-one-answer-may-not-move-a-joint-far-enough-6-december-2026) and
  [the repair](RESULTS.md#the-repair-in-cap-x-itself-the-solver-is-asked-again-and-is-told-where-the-arm-stands-6-december-2026).

<a id="stacked-per-repair"></a>
### Stacked trials with each repair added in turn

This table is the workshop's ablation study (the same test repeated while
one part at a time is added or taken away). The repairs were added one
after the other, in the order they were found. Only the cube position was
also measured on its own. All runs were measured with SAM 3 finding the
cubes. Each cell lists every ten-trial run of that kind; the single trials
run first to time each kind are in `RESULTS.md`.

| Who writes the program | Repairs in place | Stacked |
|---|---|---:|
| CaP-X's human-written reference program | none | 4, 5, 5, 6, 8 and 9 of 10 |
| CaP-X's human-written reference program | cube position | 5, 6 and 6 of 10 |
| CaP-X's human-written reference program | cube position, grasp | 10 of 10, three times |
| CaP-X's human-written reference program | cube position, grasp, solver question | 10 of 10 |
| GPT-OSS-20B on this computer | none | 1 and 2 of 10 |
| GPT-OSS-20B on this computer | cube position, grasp | 6 and 3 of 10 |
| GPT-OSS-20B on this computer | cube position, grasp, prompt rule | 9 and 10 of 10 |
| GPT-OSS-20B on this computer | cube position, grasp, prompt rule, solver question | 10 and 10 of 10 |

<a id="reading-the-counts"></a>
### How to read the counts of stacked trials

The count of every ten-trial run is in the table above and in `RESULTS.md`,
[The four repairs in short](RESULTS.md#the-four-repairs-in-short-6-december-2026).

- Twenty trials stacked out of twenty is two runs, not a success rate. The
  runs are too few to say how often a trial fails.
- For the same reason no gain in stacked trials is claimed for the solver
  repair: ten trials cannot show one against 9 and 10 of 10.
- The CaP-X paper's figures for the same task, 100 trials each, are set
  beside these counts in [Finding 4](#finding-4).

<a id="prompt-in-detail"></a>
### The prompt: what it holds, what it leaves out, and how the rule was added

**What CaP-X sends the program writer** (read from the prompt CaP-X saved
for the run of 6 December 2026, 16:31): one system line ("You are a
helpful assistant that generates Python code to directly solve the
task."), then one text with the goal ("Pick up the red cube and gently
stack it on top of the green cube, then release it."), a list of "Key
rules", the line "Write ONLY executable Python code", and under "APIs:"
the signature and the description of each of the six functions. It is
text only; no picture is sent.

**What the shipped prompt leaves out.** Its six rules
(`capx/envs/tasks/franka/franka_pick_place.py:8-13`) name the cube's
side length, the orientation for placing, the approach from above, the
lift after the grasp, the stacking height and the controlled descent.
None says what to do after the release. CaP-X's own reference program,
in the same file, moves the gripper 0.1 m straight up at that point
(lines 44 to 47).

**What the missing rule did.** Where `home_pose` is offered, all 32 saved
programs by GPT-OSS-20B ended with it, 23 of them straight from the
release. `home_pose()` moves all seven joints at once, so the hand does
not rise first: in the one run that measured it, that move knocked 6 of
7 well-placed cubes off the green cube.

**The fix.** One line is added as the last of the Key rules: "After
releasing the cube, retract the gripper straight up (at least +0.1m in
Z) before any other motion." It reaches CaP-X through the settings
file's `prompt`, the place CaP-X provides for a task prompt of one's own
(`capx/envs/tasks/base.py:106-110`). All 22 programs of the first four
runs with the rule moved the gripper up first, and no cube was knocked
off.

**Reported?** No report on the rule is open at CaP-X. A draft of one, with
the change to CaP-X's task file as a patch, is in this workshop's folder
`issues/`.

**A second gap in the prompt, read and not fixed.** CaP-X's two settings
files for cube stacking with its low-level functions
(`franka_robosuite_cube_stack_reduced_api.yaml` and
`franka_robosuite_cube_stack_reduced_api_exampleless.yaml`; the paper's
settings S3 and S4) take the same prompt; each says "prompt is inherited
from FrankaPickPlaceCodeEnv class default". The first two rules of that
prompt name `get_object_pose` and `sample_grasp_pose`. The low-level
function set offers neither: the two files that define it
(`capx/integrations/franka/control_reduced.py` and
`control_reduced_exampleless.py`) do not hold these names. So in these
settings the prompt tells the writer about functions it cannot call.
Read on 6 December 2026 in a copy of CaP-X at commit `acac62f`; the image
in use here holds commit `53e9966`. Measured here as shipped on 4
December 2026 with the set without usage examples: 1 of 10 stacked, and
seven of the ten programs stopped with an error, one of them because it
called `get_object_pose`
([the runs](RESULTS.md#runs-of-4-december-2026-from-this-workshop)).
How many trials this gap costs was not measured, and nothing was changed
for it.

<a id="back-prompting"></a>
### Is the gap to the human program due to back prompting? CaP-X's prompts and the paper, set beside our fixes

**The hypothesis.** The large gap between CaP-X's human-written program and
the programs a language model writes comes from back prompting. The human
could try a program, read what went wrong and try again. The model writes one
program and has no second try. Here "back prompting" means giving the model
the result of its program (the text the program printed and its errors, or a
description of the pictures) so that it can write again. The paper calls
these settings M1 to M3.

**What was read (7 December 2026).** The paper (arXiv 2603.22435, version 2),
as text from its PDF: page 27 (Figure 17), appendix D, appendix H.4 with its
Table 5 and appendix K.1; every passage quoted below was looked up again in
that text. CaP-X's repository at commit `53e9966`: the task files for cube
stacking and cube restacking, and `base.py`. No other published source of
CaP-X's prompts was found, so the paper and the repository are the only
sources of prompts here. Whether the prompts in the repository are the ones
the paper's runs used is not known ([Finding 7](#finding-7)).

**1. The human baseline is a feedback loop that ran before the test.** The
paper (appendix K.1): the authors wrote one script per task and per setting
and "iterated through normal trial-and-error—reading execution traces, fixing
bugs, and updating the script—until the program achieved high reliability.
Human-written code uses the same primitives as the model; what differs is the
iterative refinement loop performed offline by a human." Cube stacking took
"a few hours". The paper names the comparison itself as one "between static,
single-turn code iterated on extensively by an experienced human and an
interactive agent capable of online monitoring and recovery at deployment
time". This agrees with the hypothesis.

**2. Feedback at run time helps some models a great deal and this model
hardly at all.** Cube stacking, percent of 100 trials stacked (the paper's
Figure 17, page 27, read from the PDF; the full table is in
[Finding 4](#finding-4)):

| Who writes the program | S1: simulator's exact cube positions, one try | S2: cubes found by perception, one try | M1: S2 plus the text the program printed | M3: S2 plus a description of the pictures |
|---|---|---|---|---|
| Human expert | 98 | 73 | – | – |
| Gemini-3-Pro | 97 | 37 | 67 | 87 |
| GPT-5.2 | 95 | 45 | 69 | 73 |
| GPT-OSS-120B | 98 | 48 | 51 | 83 |
| **GPT-OSS-20B** | 83 | 29 | **30** | **51** |

Text feedback (M1) changed the result for cube stacking by between -8 points
(GPT-5.1, 48 to 40; o4-mini, 58 to 50) and +31 points (Claude Haiku 4.5, 10
to 41); for GPT-OSS-20B by +1. The paper's text says feedback of the printed
output "consistently improves performance across all models" and, further
on, "in most models"; for this one task two of the twelve models lost. With a description of the pictures (M3) Gemini-3-Pro (87)
passes the human program (73). The paper has no figure for the human program
with feedback. So for large models back prompting does close the gap; for
GPT-OSS-20B it does not, with text feedback.

**3. The gap is widest where the model gets no feedback and the human had
it.** With the simulator's exact positions (S1) the human program stacks 98 %
and GPT-OSS-20B 83 %: 15 points apart. With the cubes found by perception
(S2) it is 73 % against 29 %: 44 points. Both are one try, with no back
prompting at run time. The human script of each setting was iterated in that
setting (appendix K.1: "for each task and each tier"), so it can hold what
its author found out about how perception and the functions behave; the
model has to guess it. In this workshop, with CaP-X as shipped, the same gap appeared: the
reference program stacked 37 of 60 trials (62 %) and GPT-OSS-20B 3 of 20
(15 %).

**4. What CaP-X's prompt carries of what the human program does.** The six
Key rules of the cube stacking prompt
([franka_pick_place.py:8-13](https://github.com/capgym/cap-x/blob/53e9966/capx/envs/tasks/franka/franka_pick_place.py#L8-L13))
set beside the human-written reference program in the same file:

| CaP-X's prompt says | The reference program does |
|---|---|
| The extent is the full side length; use `extent[2]/2` (line 8) | Takes the extents (lines 20-21) and uses half of each (line 36) |
| For placing, reuse the grasp quaternion (line 9) | `goto_pose(place_pos, pick_quat, ...)` (line 41) |
| Always use `z_approach=0.1` (line 10) | Lines 25 and 41 |
| After grasping, lift at least +0.2 m (line 11) | `post_pick_pos[2] += 0.2` (lines 27-30) |
| The stacking height formula (line 12) | Line 36 |
| Nothing is dropped from a height; descend with `z_approach` (line 13) | Lines 25 and 41 |
| **Nothing** | **Moves the gripper +0.1 m up after the release (lines 44-47)** |

Every step of the reference program but one is in the prompt as a rule. The
step the program has after the release is not. The cube restacking task is
the same: its prompt
([franka_cube_restack.py:3-9](https://github.com/capgym/cap-x/blob/53e9966/capx/envs/tasks/franka/franka_cube_restack.py#L3-L9))
has a goal, one sentence on using the cubes' extents for the placing height
and no list of rules, and its reference program also has "# Retract after
placing" (line 50), which the prompt does not mention. Repair 3 adds the
missing step to the cube stacking prompt, so that the model is told what the
reference program already does.

**5. The authors added to prompts after seeing models fail, and a prompt for
debugging did not help.** Appendix D: because "open source models" compiled
poorly, "we added API usage examples in the docstring"; for cube stacking
GPT-OSS-20B stacked 9 % with the examples (S3) and 4 % without (S4). Appendix
H.4: a prompt that tells the model to verify and debug "did not empirically
improve success rate": cube stacking 98 and 100 of 100, seven-task average
68.29 and 65.43 %. Telling the model to check its work did not replace what
the human found by running the program.

**6. This workshop's counts, step by step**
([the table](#stacked-per-repair)). With CaP-X as shipped the reference
program stacked 4 to 9 of 10 and GPT-OSS-20B 1 and 2. With repairs 1 and 2
(functions that serve both writers) the reference program stacked 10 of 10
and GPT-OSS-20B 6 and 3. With repair 3, one sentence of the prompt,
GPT-OSS-20B stacked 9 and 10. The part of the gap that belonged to the writer
closed when the step that the reference program has and the prompt lacked was
put in the prompt. No back prompting at run time was used in these runs.

**Verdict.**

- **In its literal form** (back prompting at run time closes the gap):
  supported for large models, not for GPT-OSS-20B with text feedback (+1
  point; +22 with a description of the pictures).
- **In the form the paper itself states** (the human's advantage is iteration
  during development): supported by the paper's own statement and by the
  counts here. The reference program, the product of such iteration, has a
  step the prompt lacks. Repairs 1, 2 and 4 fix functions for every writer,
  and repair 3 puts that step in the prompt. In effect the four repairs are a
  development-time iteration done once for this task, by us. That the
  paper's authors found the same faults is not shown.
- **Not tested.** GPT-OSS-20B with back prompting and the four repairs; the
  human program with feedback (the paper leaves those cells empty); other
  tasks; whether the paper's runs used the prompt in the repository. Every
  count here is of runs of ten trials.

### Found on the way and not fixed

These are listed with their places in CaP-X's code at the end of
[The four repairs in short](RESULTS.md#the-four-repairs-in-short-6-december-2026). None was reported to
CaP-X's authors.

- The first picture of a trial is older than the simulator: it shows both
  cubes 11.5 mm above where they rest. This workshop's cube position and
  grasp renew the picture themselves.
- CaP-X reads the cube's orientation from the simulator in the wrong
  order. The position is not affected.
- CaP-X keeps the best of SAM 3's masks whatever its score.
- CaP-X's motion to a point ends with the hand still up to 7 mm from it.
  No lost trial was traced to this.
- CaP-X keeps the solver's last answer from one trial to the next.

<a id="limits"></a>
### Limits that this workshop measured

- One task in one simulator. No other CaP-X task and no real robot was run
  with the repairs.
- The straight-down grasp fits an object that stands flat, is narrower than
  the open gripper and can be reached from above. It does not replace a grasp
  planner for other shapes.
- Asked on its own for 490 targets a cube task can need, the solver still
  misses 6 (the hand turned 45 degrees, 0.60 to 0.70 m from the robot's
  base). None occurred in the robot runs.
- With several turns, a picture model's verdict could not decide when the
  stacking was finished ([Finding 6](#finding-6)).

What else the four repairs do not show is listed at the end of
[Finding 7](#finding-7).

## Main conclusion

> **For stacking cubes, GaP as it ships adds nothing today. What GaP adds
> is for a different kind of job: the same pick-and-place task repeated
> many times with objects in changing places, run from a stored graph that
> no longer needs the model that wrote it.**

Three facts carry this:

1. **GaP ships no stacking.** Its first version is limited to
   pick-and-place into a container ([Finding 1](#finding-1)).
2. **What GaP ships works here; writing a new graph did not.** Its two
   shipped graphs succeeded in 15 of 15 runs with a local picture model.
   The local model wrote no valid graph for a bowl stacking task
   ([Finding 2](#finding-2)).
3. **Cube stacking is already served by writing code.** Published methods
   of that kind report 98 % on the same simulator task, with large hosted
   models ([Finding 4](#finding-4)). Here, with four repairs to CaP-X as
   shipped, programs written by the small local model GPT-OSS-20B stacked
   10 of 10 twice, with one program per trial and no hosted model
   ([Finding 7](#finding-7)).

On 4 December 2026 the user reported that a parallel agent session had
concluded that GaP adds no value for stacking, and decided that cube
stacking on the Franka arm goes on with CaP-X. That session's reasoning
for the conclusion is not in its record; the three facts above are what
this file can show for it.

## How this file was made

- Run on this computer: everything in [RESULTS.md](RESULTS.md).
- Read in full on 4 December 2026, in a copy of GaP at commit `a7bdaf3`
  (the commit the Ryzers package pins): `docs/source/getting-started/overview.md`,
  `docs/source/developers/roadmap.md`, `docs/source/examples/index.md`,
  `real-franka-pick-place.md`, `steered-policy.md`, `collect-and-train.md`,
  `docs/source/real-robots/connectors.md` and `safety.md`,
  `docs/robosuite-connector.md`; the Ryzers package's `README.md` and the
  list in its `patch_skills.py:22-39`. File and line numbers below refer to
  these.
- Opened on 4 December 2026, the text version of each paper: GaP
  ([arXiv 2607.05369](https://arxiv.org/abs/2607.05369)), CaP-X
  ([arXiv 2603.22435](https://arxiv.org/abs/2603.22435)), RoboAuto
  ([arXiv 2610.36533](https://arxiv.org/abs/2610.36533)), a meta-analysis
  of manipulation benchmarks
  ([arXiv 2611.37509](https://arxiv.org/abs/2611.37509)) and a study of
  harness design ([arXiv 2611.34778](https://arxiv.org/abs/2611.34778)).
  Only the passages and tables quoted below were read, not the whole
  papers. Charts were not read.
- Read again on 6 December 2026, this time with its charts: the CaP-X
  paper, version 2 of 2 July 2026, 58 pages. Read in full: the main
  text, appendices A to E, F.1, H.4, H.5, I.3 and K. Read in parts or
  searched only: appendices F.2, G, H.1 to H.3, I.1, I.2 and J. Its
  Figure 17 (page 27) gives the result of every model in every test
  setting; see "The CaP-X paper's own figures for cube stacking" in
  [Finding 4](#finding-4).
- Read on 7 December 2026 for [the back prompting section](#back-prompting)
  and [the four repairs](#fixes): the paper's page 27 and appendices D, H.4
  and K.1 as text from the PDF; CaP-X's task files for cube stacking and
  restacking at commit `53e9966`, with every line number cited there, and
  `control_privileged.py` lines 85 to 115 (which corrected the citation in
  Finding 7 from lines 79 to 88 to lines 93 to 110). The links to CaP-X's
  files in these two sections point at that commit.
- Read on the evening of 6 December 2026 for [Finding 7](#finding-7),
  each as the text of the whole page (`pdftotext -layout`, one file per
  page): pages 3, 17, 27, 34, 40 to 43, 46, 48 to 51, 54 and 56 to 58 of
  the same PDF. Every page number in Finding 7 is one of these. Also
  read: CaP-X's code in a copy of its repository at commit `acac62f` (the
  files named in Finding 7; the image in use here holds commit
  `53e9966`), the history of its cube stacking task file, and three
  threads of its repository: issues 25 and 29 and pull request 26. These
  threads are other people's reports. They are quoted as such; none of
  their figures was reproduced here.
- Read on 4 December 2026 for [Finding 6](#finding-6): Google's pages for
  Gemma 4 on [best practices](https://gemma.ai/get-started/best-practices/),
  [prompt formatting](https://gemma.ai/get-started/prompt-formatting/) and
  [image understanding](https://gemma.ai/get-started/capabilities/image/);
  CaP-X's code at commit `53e9966` and llama.cpp's at commit `ff067f7`
  (the commits in use here).
- Three answers of the parallel session were read. Each of its figures
  used here was looked up in its source; what could not be found is in
  [Not verified, not found](#not-verified-not-found).

<a id="finding-1"></a>
## Finding 1: GaP's first version is pick-and-place into a container; stacking is not in it

- GaP's roadmap draws the line of version 1 at "language → verified
  pick-and-place graphs on LIBERO and real Franka/UR hardware"
  (`roadmap.md:3-5`). LIBERO is a set of simulated tabletop tasks.
- Cut from version 1 and "planned to return": repairing a graph from
  failed runs, learned grasp planners, two-arm work, rehearsal in the
  Isaac simulator, and everything that is not pick-and-place: turning a
  stove knob, inserting a plug, tasks of many stages (`roadmap.md:30-50`).
- No skill description mentions stacking: the word "stack" is in none of
  the 33 `SKILL.md` files of the skills collection at commit `752dfbd`.
- GaP has a connector to robosuite, the simulator of CaP-X's cube
  stacking task, and its page names "Stack" among the tasks it serves.
  But "the host benchmark remains responsible for constructing its task"
  (`docs/robosuite-connector.md:23-25`, `:55-57`), GaP ships no example
  that does so, and the command `gap run --sim` reaches only the LIBERO
  suites (`docs/source/running/environments.md:62-64`). Running GaP on
  CaP-X's cube task would need code of our own. That is no longer "as
  shipped".
- The nearest shipped task is LIBERO's bowl stacking, for which a graph
  has to be written first ([Finding 2](#finding-2)).

<a id="finding-2"></a>
## Finding 2: measured here, GaP's shipped graphs are reliable with a small local model; writing a graph is not

From [RESULTS.md](RESULTS.md), all on this computer:

| What | Result |
|---|---|
| Soup can into the basket, shipped graph, Gemma 4 E4B local | 10 of 10 |
| Grocery packing (seven pick rounds), shipped graph, Gemma 4 E4B local | 5 of 5 |
| The same two graphs with Gemini 3.1 Flash-Lite, Google free tier | 9 of 10 twice, and 2 of 2 |
| `gap generate` for "stack the middle black bowl on the back black bowl", writer Gemma 4 E4B local | no valid graph after GaP's three attempts, 1,105 s |

What the figures do and do not show:

- The ten soup-can runs are one scene. `gap run` starts every run from
  the same starting state, and GaP replays the picture model's answers
  from the first run. The grasp and the placing repeated ten times; the
  picture model was judged once.
- In that one judgement Gemma was wrong and Gemini right. To GaP's
  yes-or-no check of the close-up Gemma answered "NO" twice, Gemini
  "YES". The simulator's own record names the held object
  `alphabet_soup` (line 91 of `run_02.log`, `run_06.log` and `run_08.log`
  in `outputs/quickstart-20261204-132148/`), so "YES" was the right
  answer. GaP went on with its cautious default and the run succeeded
  either way.
- Both failed Gemini runs ended because Google did not answer.
- A grocery run took 1,023 to 1,243 seconds for seven pick rounds, that
  is about two and a half to three minutes per round.
- Gemma 4 E4B (`ggml-org/gemma-4-E4B-it-GGUF:Q4_0`) on the Radeon
  answered one picture question in a median of about 7.5 seconds. With
  Gemini from Google's free tier a grocery run took 1.5 times as long
  (1,910 against 1,243 seconds), because Google refused or left
  unanswered 130 tries in two runs.
- GaP's README and documentation at the pinned commit give no success
  percentage for these graphs. Its own bar for claiming one is
  `gap benchmark --gate` with a pooled success rate of at least 0.90
  (`docs/source/benchmarks/benchmarking.md:136`).
- The GaP paper wrote its graphs with a hosted model: "For GaP and CaP-X,
  we use Gemini-3.1-Flash-Lite for LLM agents and VLM" (section 5.2). The
  Ryzers README's example uses `google/gemini-3.1-pro-preview`
  (`README.md:109-112`). Neither was tried here as the writer.

<a id="finding-3"></a>
## Finding 3: what the language model does in each method

- **Neither method replaces the motion.** In both, ordinary code finds
  the object (SAM 3, Grounding DINO), chooses a grasp and solves the
  inverse kinematics (joint angles computed from a target position).
- **CaP-X replaces the engineer who writes the robot program.** The model
  writes the program for every trial, so every trial depends on the
  writer and on the prompt it gets. Measured here with SAM 3 finding the
  cubes: with CaP-X as shipped the local GPT-OSS-20B stacked 1 and 2 of
  10 where CaP-X's human-written program stacked 4 to 9 of 10; with the
  four repairs both stacked 10 of 10
  ([the table](#stacked-per-repair)).
- **GaP replaces hand-built task graphs.** The language model writes the
  graph once. While a graph runs, GaP asks only a picture model, to pick
  the target among detected boxes and to confirm a close-up. No file
  under `gap/runtime`, `gap/connector` or `gap/envs` imports the graph
  writer `gap.agent` (searched at commit `a7bdaf3`).
- **GaP's own argument against CaP-X** (`overview.md:67-80`): free-form
  Python from one agent is unstructured for repeated execution, "the
  context window grows, constraints are hard to obey", while a typed
  graph routes data explicitly and can be validated before it runs.

<a id="finding-4"></a>
## Finding 4: published figures; neither method leads overall

Cube stacking in robosuite, the task of this workshop:

| Source | Who writes the program | Cube stack |
|---|---|---|
| CaP-X paper, Table 4, simulation, 100 trials | Human expert | 73 % |
| CaP-X paper, Table 4 | Qwen 2.5 Coder 7B | 4 % |
| CaP-X paper, Table 4 | The same model after the paper's training (CaP-RL) | 44 % |
| CaP-X paper, Table 4, real Franka, 25 trials | Human expert / Qwen / Qwen after training | 84 % / 12 % / 76 % |
| RoboAuto paper, Table 11, 100 test scenes | RoboAuto / ASPIRE / CaP-Agent0 / RHO | 98 / 99 / 98 / 98 % |
| This workshop, 10 trials per run, SAM 3 finds the cubes, CaP-X as shipped | CaP-X's reference program / GPT-OSS-20B local | 4 to 9 of 10 in six runs / 1 and 2 of 10 |
| This workshop, the same with the four repairs ([every run](#stacked-per-repair)) | CaP-X's reference program / GPT-OSS-20B local | 10 of 10 / 10 of 10, twice |

CaP-Agent0 is CaP-X's own agent with several turns, a skill library and
several hosted models in parallel. RoboAuto's Table 11 comes from a
search over programs with 45 rollouts on 15 training scenes before the
test (its Table 2). Under which setting it ran CaP-Agent0 was not read.

Ten trials place a method only roughly
([how to read the counts](#reading-the-counts)).

### The CaP-X paper's own figures for cube stacking (read on 6 December 2026)

The paper's Figure 17 (page 27, "Complete Evaluation Matrix") gives the
share of stacked trials for every model in every test setting, 100
trials per cell. The numbers are text in the PDF
(`pdftotext -layout -f 27 -l 27`); each row holds 49 values, seven tasks
times seven settings, and the columns below follow that order. The human
row agrees with the paper's Table 4 (Cube Lift 93 %, Cube Stack 73 %,
Spill Wipe 100 %).

| Who writes the program | S1 | S2 | S3 | S4 | M1 | M2 | M3 |
|---|---|---|---|---|---|---|---|
| Human expert (the paper's authors) | 98 | 73 | 73 | 73 | – | – | – |
| Gemini-3-Pro | 97 | 37 | 47 | 41 | 67 | 58 | 87 |
| Claude Opus 4.5 | 99 | 25 | 39 | 18 | 37 | 15 | 75 |
| GPT-5.2 | 95 | 45 | 22 | 29 | 69 | 34 | 73 |
| GPT-5.1 | 97 | 48 | 8 | 5 | 40 | 31 | 66 |
| o1 | 90 | 48 | 21 | 9 | 53 | 47 | 75 |
| o4-mini | 98 | 58 | 19 | 17 | 50 | 44 | 75 |
| Claude Haiku 4.5 | 95 | 10 | 0 | 10 | 41 | 34 | 60 |
| GPT-OSS-120B | 98 | 48 | 28 | 9 | 51 | – | 83 |
| **GPT-OSS-20B** | **83** | **29** | 9 | 4 | 30 | – | 51 |
| Qwen3 235B | 95 | 15 | 9 | 0 | 31 | – | 63 |
| Kimi K2 | 60 | 30 | 2 | 5 | 31 | – | 64 |
| DeepSeek V3.1 | 77 | 33 | 7 | 13 | 44 | – | 74 |

The settings (the paper's Table 1):

- **S1**: one program per trial, CaP-X's high-level functions, cube
  positions taken from the simulator.
- **S2**: the same with the cubes found by perception models. This is
  the setting of this workshop's runs with one program per trial.
- **S3, S4**: low-level functions, with and without usage examples.
- **M1 to M3**: several programs per trial. After each program the
  writer gets the printed output and errors (M1), also the camera
  picture (M2), or a picture model's description of what changed (M3).
- CaP-Agent0 (low-level functions, several turns, a skill library, nine
  parallel requests to three hosted models) reaches 98 % on cube
  stacking (the paper's Table 5).

Set beside this workshop's counts for the two settings measured in both
(ten trials per run, from [RESULTS.md](RESULTS.md)):

| Setting | Paper, human program | Here, CaP-X's reference program | Paper, GPT-OSS-20B | Here, GPT-OSS-20B |
|---|---|---|---|---|
| Cube positions from the simulator (S1) | 98 % | 10 of 10 | 83 % | 9 of 10 |
| Cubes found with SAM 3, CaP-X as shipped (S2) | 73 % | 4 to 9 of 10 in six runs | 29 % | 1 and 2 of 10 |

The paper has no figure for CaP-X with repairs. This workshop's counts
with them are in
[Stacked trials with each repair added in turn](#stacked-per-repair).

What the paper says, and does not say, about these figures:

- The human programs are not first attempts. Seven of the authors wrote
  one program per task and setting and repeated "normal trial-and-error
  … until the program achieved high reliability" (appendix K.1); cube
  stacking took "a few hours".
- For the step from S1 to S2 the paper names "compounding perception
  and control errors" that "can cause otherwise correct programs to fail
  during execution" (section 5). It does not break them down.

So CaP-X as shipped behaves here as the paper reports it, for the human
program and for GPT-OSS-20B, within what ten trials can show. What the
paper says about each of the four causes repaired here is in
[Finding 7](#finding-7).

GaP against other methods, the GaP paper's Table 1 (simulation, 100 task
instances per cell; the numbers were read from the text version of the
table, in the order of its heading):

| Method | LIBERO object | LIBERO-Pro object swap | Grocery order, objects moved within 20 × 20 cm | basket swap | permutation | all mixed | Packing, fixed | Packing, varied |
|---|---|---|---|---|---|---|---|---|
| CaP-X | – | 0.22 | 0.07 | 0.05 | 0.11 | 0.10 | 0.01 | 0.01 |
| π0.5 | 0.96 | 0.24 | 0.78 | 0.15 | 0.20 | 0.20 | 0.17 | 0.18 |
| MolmoAct2 | 0.97 | 0.43 | 0.90 | 0.26 | 0.10 | 0.20 | 0.18 | 0.18 |
| TipTop | 0.22 | 0.22 | 0.29 | 0.24 | 0.31 | 0.24 | 0.34 | 0.46 |
| π0.5 with GaP | 0.85 | 0.60 | 0.79 | 0.32 | 0.50 | 0.39 | 0.67 | 0.66 |
| MolmoAct2 with GaP | 0.70 | 0.62 | 0.84 | 0.58 | 0.39 | 0.66 | 0.59 | 0.59 |
| GaP | 0.95 | 0.95 | 0.95 | 0.97 | 0.93 | 0.97 | 0.99 | 0.98 |

TipTop is a system for task-and-motion planning. On a real Franka arm
(the paper's Table 2): grocery orders 25 of 25 for GaP against 8 of 25
for TipTop, packing 28 of 30 against 10 of 30, making popcorn 18 of 20
against 0 of 20.

How far these figures carry:

- They are the authors' own, on benchmarks the authors made. The paper
  says of its CaP-X row: "this is not a fair comparison as GaP is
  designed for Variational Automation where environment geometry is
  known" (section 5.2).
- The paper's limits, in its own words: "execution reliability is not yet
  at industry levels", execution times are "well below industry standards
  of 500 units per hour (7 seconds per instance)", and the benchmarks
  "focus on quasi-static pick-and-place operations" (section 6).
- CaP-X against a VLA under changed conditions (CaP-X paper, Table 2,
  LIBERO-PRO): with moved objects CaP-Agent0 reaches 0.22, 0.26 and 0.12
  on the object, goal and spatial suites, π0.5 0.17, 0.38 and 0.20. With
  a reworded task CaP-Agent0 reaches 0.18, 0.17 and 0.14, π0.5 0.01, 0.00
  and 0.01. So the code agent is clearly ahead only on rewording.
- Human-written programs average 88.5 % in CaP-X's single-turn test
  (CaP-X paper, Takeaway 1); the paper states that no model matches them
  there.
- Speed (CaP-X paper, Table 9 and the text below it): one round of code
  writing took 6.8 to 23.8 seconds with Gemini-3-Pro; a VLA takes about
  73 to 167 milliseconds per step. The paper itself calls the direct
  comparison misleading, because one program holds a whole sequence.
- Across benchmarks (the meta-analysis, 44 policies on one scale): first
  place goes to a VLA, WALL-OSS-1.0-lite; six of the eight best are
  world-action models; an agent built on a language model with no robot
  training, GPT-6-Astra, ranks sixth.
- Combining the two (the harness study, its summary table): on
  LIBERO-PRO, π0.5 alone reached 58.6; with a language model writing the
  code around it 82.2, 89.3 and 95.4, depending on the language model.
  On standard LIBERO, where π0.5 alone already reaches 97.2, nothing was
  gained (96.6, 97.5, 96.1). The largest gain the study states is 42.8
  points (its abstract; in its table of gains that figure stands for
  the benchmark VLABench with the strongest of three language models).

<a id="finding-5"></a>
## Finding 5: what GaP can add on a Franka arm

GaP's paper names its target "Variational Automation": between fixed
automation, which repeats identical motions, and a general-purpose robot.
The cell, the robot and the cameras are known; the objects differ in
shape and lie in different places (`overview.md:18-27`, `:52-66`). Its
examples: "sort packages, make coffee, build sandwiches"
(`overview.md:31-34`).

| Use | What GaP gives | Evidence | Can it run on this computer |
|---|---|---|---|
| **Clear the table / pack everything** | A graph with a loop: find the next item, grasp, place, ask a picture model "is everything packed?", repeat | Measured here: 5 of 5 runs, seven pick rounds each. Paper, real Franka: 28 of 30 | **Yes, it did**, with every model local |
| **Pick the described item among look-alikes in changing places** | Detection, then a picture model chooses and confirms the target; the motion is plain inverse kinematics | Measured here: 10 of 10 on one scene. Paper Table 1: 0.93 to 0.97 where π0.5 has 0.15 to 0.78 | Yes for the one shipped scene. The paper's varied scenes need `gap benchmark`, which writes a graph per task; not run |
| **A stored program that needs no language model** | The graph is a folder (`workflow.json`, scripts, checks) that can be read, compared and versioned. Runs 2 to 10 of the soup can took 34 to 36 s with no model request at all | Measured here | Yes |
| **A graph that places the arm above the right object and then hands over to a VLA** | "Steered policy": the graph does the finding and the approach, the VLA does the grasp | Paper Table 1: π0.5 rises from 0.24 to 0.60 and from 0.17 to 0.67. Same direction as the harness study above | Not as documented: the example asks for a CUDA graphics processor and a π0.5 server (`steered-policy.md:3-8`). This computer has no NVIDIA card. Whether it runs in the Ryzers image is not verified |
| **A graph as the teacher of a VLA** | A reliable graph runs many varied episodes; the simulator marks each as success or failure; the successful ones become a training set that maps "1:1 onto a LeRobot dataset" (`collect-and-train.md:9-14`, `:58-63`, `:78-83`) | Documented, with a shipped script. No figure published | Not verified. The page asks for CUDA (`:3-7`), but the graph it uses by default is the soup-can graph that ran here 10 of 10 |
| **The same graph on a real Franka arm** | A shipped example: every Jello box into a bucket, in a loop (`real-franka-pick-place.md:3-8`) | Paper Table 2 | Needs a real Franka Panda with a Robotiq gripper and a ZED camera (`:10-16`). None is known to be here |

In the paper but not in the shipped version 1, so not available to run:

- **Self-learning.** GaP rehearses a graph in simulation and rewrites it
  from the failures. Paper: making popcorn rose to 94 % in simulation,
  and cycle time fell by up to 57 % with no loss of success rate
  (sections 5.5 and 5.6). Cut from version 1 (`roadmap.md:30-32`,
  `:43-46`).
- **Two Franka arms lifting and flipping a crate together.** Paper: 143
  of 150 against 148 of 150 for a hand-engineered graph (section 5.8).
  Two-arm work is cut (`roadmap.md:41-42`).
- **Making popcorn**: turn a stove knob, move a pan, turn the knob back.
  Tasks that are not pick-and-place are cut (`roadmap.md:47-50`). The
  Ryzers README shows one generated step of it, a pan placed on a stove.
- **Inserting USB-C plugs**, on a UR5 arm with force sensing: 121 of 130
  (section 5.7).

What GaP does not give on a real arm, by its own documents:

- Its checks after each step compare with the simulator's state. On a
  real robot there is none, so "your graph's postconditions are simply
  not checked on hardware" (`connectors.md:90-95`). The real Franka
  example has "no automatic success check"
  (`real-franka-pick-place.md:142-146`).
- "No force/torque limiting, no speed scaling, no collision detection on
  real hardware"; moves by direct inverse kinematics have "no collision
  awareness" (`safety.md:102-107`).
- In the Ryzers image the planner that avoids collisions (cuRobo, which
  needs an NVIDIA card) is replaced: "It has no collision-aware planner"
  (Ryzers `README.md:84-85`), and ten skill folders are set aside
  (`patch_skills.py:22-39`).

<a id="finding-6"></a>
## Finding 6: a picture model's verdict cannot decide when the stacking is finished

In CaP-X's settings with several turns, a picture model describes what
each program changed, and the program writer decides from that
description whether the task is finished. Measured here, the description
was wrong too often for that: the writer finished five of ten trials
while the red cube lay beside the green cube. Gemini 3.1 Flash-Lite reads
the pictures far better than Gemma 4 E4B, but to the request CaP-X sends
it errs as well. A measured position check took the description's place;
with it 9 of 10 trials stacked and none was finished wrongly.

The record of every test named here is in `RESULTS.md`:
[the runs](RESULTS.md#several-turns-with-picture-comparison-4-and-5-december-2026),
[the picture models' answers](RESULTS.md#the-two-picture-models-asked-about-saved-pictures-4-and-5-december-2026),
[what the position check printed](RESULTS.md#what-the-position-check-printed-on-fixed-programs-4-december-2026) and
[the run with the check, program by program](RESULTS.md#the-runs-with-the-position-check-program-by-program-5-december-2026).

### The run with CaP-X's settings unchanged, 4 December 2026

CaP-X's settings file `franka_robosuite_cube_stack_multiturn_vdm.yaml`
was used as it ships. In these settings the program writer never gets a
picture. After each program CaP-X sends the picture from before and the
picture from after to a picture model, and hands that model's
description to the writer as text. The writer then answers "finish" or
writes another program (`capx/envs/trial.py:553-599`).

Gemini 3.1 Flash-Lite (Google's free tier) wrote the programs, Gemma 4
E4B on this computer described the pictures, SAM 3 found the cubes. 3 of
10 trials stacked. Of the seven others:

- In five the writer answered "finish" while the red cube lay on the
  table beside the green cube, touching it or close to it.
- In one the writer finished with the cubes far apart, and one ran until
  the simulator's step limit.

<a id="gemma-against-gemini"></a>
### Gemma 4 E4B against Gemini 3.1 Flash-Lite on the saved pictures

Both picture models were asked about pictures that CaP-X saved in this
workshop's runs and whose truth is known. Every picture was asked three
times. Both tests are complete: every request was answered.

| What the model was asked | Pictures | Gemma 4 E4B, on this computer | Gemini 3.1 Flash-Lite, at Google |
|---|---|---|---|
| **A direct question about one picture**: is the red cube on the green cube? (5 December) | 38 pictures, 114 answers per model | **65 of 114 right** | **114 of 114 right** |
| **CaP-X's own request**, the one a run sends: describe what changed between the picture before a program and the picture after it (Gemma on 4 December, Gemini on 5 December) | The last two pictures of each of the ten trials of 4 December, 30 answers per model | **16 of 30 right** with the picture detail of the run (121 tokens per picture), 15 of 30 with more detail (576 tokens) | **21 of 30 right** |

- **Both recognise a real stack.** To the direct question each was right in
  39 of 39 answers. To CaP-X's request Gemma was right in 8 and 7 of 9,
  Gemini in 9 of 9.
- **They differ on a red cube that lies on the table near the green
  cube.** Asked directly about the pictures of 5 December in which the
  cubes are not stacked and their centers are at most 0.10 m apart, Gemma
  was right in 11 of 42 answers, Gemini in 42 of 42. For the seven
  trials of 4 December that did not stack (five with the cube beside,
  two with the cubes apart) Gemma was right in 4 of 21, Gemini in 21 of
  21. To CaP-X's request Gemma said "on top" in 13 of 15 answers for a
  cube lying beside, Gemini in 9 of 15.
- **Gemma makes one error, over and over.** It wrote STACKED in 88 of its
  114 direct answers where 39 were due. It is right where the cubes are
  stacked or far apart (11 of 12 for centers more than 0.10 m apart).
- **With Gemini the request decides, not the picture.** To CaP-X's request
  it called the cube "on top" in all three answers for three of the five
  trials in which it lay beside. Asked the direct question about the last
  picture of these same three trials, it answered NOT STACKED in 9 of 9.
- **Time and availability** (direct question). Gemma, which runs on this
  computer, answered in 0.7 seconds (median; longest 2.2). Gemini
  answered in 1.3 seconds (median; longest 35.9), and Google refused 49
  tries during the 144 requests of 5 December; a relay of this workshop
  sent each again, and all were answered.

How the answers were counted: a direct answer by its verdict STACKED or
NOT STACKED (seven of Gemma's answers by their last words; counted
strictly by the last line Gemma has 61 right). An answer to CaP-X's
request is a description; it was read by the agent that wrote this
finding, not by a second judge.

### The picture shows the difference, and no change to the request made Gemma see it

- **The picture is sufficient.** The camera looks down on the table at
  an angle. A red cube that stands on the green cube hides it; a red
  cube beside it does not. Counted in the last picture of each trial of
  4 December, 13 to 50 % of the green pixels of the trial's first
  picture were still visible in the three stacked trials, and 88 to
  123 % in the seven others.
- **Four changes to the request were tried on Gemma**, each on the same
  30 picture pairs: more picture detail (576 instead of 121 tokens per
  picture), both pictures before the text as Google's guide for Gemma 4
  advises, thinking switched on, and a short question of our own about
  the current picture only. Every variant gave 15 to 18 right answers
  of 30. Each change moved the errors: with the pictures first Gemma
  said "on top" for a cube lying beside in 6 of 15 answers instead of
  13, and for cubes far apart in 3 of 6 instead of 0.
- **The same picture got different answers when asked again.** To the
  direct question Gemma was right three times out of three for 19 of
  the 38 pictures and never for 13.
- **CaP-X's request is fixed in its code**
  (`capx/envs/trial.py:347-363`): the writer's whole first prompt, then
  the question, then the two pictures. Changing it would need a program
  between CaP-X and the model server that rewrites each request.

### The replacement: a measured position check

Seven lines are added to the end of every program. They move the arm to
its home pose, out of the camera's view, ask CaP-X's `get_object_pose`
(SAM 3 and the depth camera) where both cubes are, and print one line,
for example:

    STACK CHECK: the red cube center is 0.045 m above the green cube center; horizontal distance 0.015 m; verdict: STACKED

- The verdict is STACKED when the red center is at least 0.02 m above
  the green center and the two centers are at most 0.04 m apart
  horizontally. Both limits were set from 16 trials of two fixed
  programs, with no model asked: CaP-X's reference program, and a copy
  of it changed to set the red cube down on the table next to the green
  cube.
- In 15 further trials of the same two programs the verdict was the
  same as CaP-X's own "task completed" every time.
- For a run with a program writer, the first prompt tells the writer to
  end every program with these lines, and the prompt after each turn
  tells it to answer "finish" only on the verdict STACKED. No file of
  CaP-X is edited. The picture description still reaches the writer,
  because CaP-X builds that part of the question itself.

The run of 5 December 2026 with the check, set beside the run of 4
December. Writer, picture model and task were the same:

| | 4 December, CaP-X's settings unchanged | 5 December, with the position check |
|---|---|---|
| Stacked (CaP-X's "task completed") | 3 of 10 | 9 of 10 |
| "Finish" answers while the cubes were not stacked | 6 | 0 |
| Programs per trial, average | 3.9 | 3.7 |
| Time for the ten trials | 567.44 s | 859.23 s |

- Each of the nine "finish" answers followed a check line with the
  verdict STACKED. In the one failed trial every check line said NOT
  STACKED, and the writer never answered "finish".
- The writer kept the check lines: 36 of the 37 programs end with them
  unchanged.
- 12 of the 37 programs stopped with an error before the check line.
  Four of these errors came from the check lines themselves: they
  import numpy at the program's end, and the writer then left the
  import out at the top. A sentence added to the first prompt removed
  that in a test of 20 programs without the robot
  ([the programs one by one](RESULTS.md#the-runs-with-the-position-check-program-by-program-5-december-2026)).
- What the comparison of the two days does not separate: besides the
  check, Gemma's picture detail differed (121 tokens per picture on 4
  December, 576 on 5 December), and whether the two runs start from the
  same ten cube layouts is not verified. It is one run of ten trials.
- These runs were made before the four repairs of
  [Finding 7](#finding-7) and were not repeated with them.

### What follows

- For the question "is the red cube on the green cube?" Gemini 3.1
  Flash-Lite is clearly the better picture model.
- Neither can be the judge inside CaP-X as it ships, because a run sends
  CaP-X's own request, and to that request Gemini too calls a cube lying
  beside "on top". This workshop therefore decides "finished" from a
  measurement of the two cubes.
- The CaP-X paper met the same fault: "one failure case was inaccurate
  verification of task completion". Its remedy, a prompt that tells the
  writer to verify and debug, "did not empirically improve success
  rate": without and with that prompt, cube stacking 98 and 100 of 100,
  the average over seven tasks 68.29 and 65.43 % (appendix H.4, Table 5,
  page 48, whose two rows are named "3M" and "3M + debug"). The pages
  read here report no attempt to decide by a measurement of the cubes.

Not covered: one camera view, one wording of the direct question, one
compressed version of Gemma (`Q4_0`), Gemini with its default settings,
and no second judge for the descriptions. Further open points are under
[Not verified, not found](#not-verified-not-found).

<a id="finding-7"></a>
## Finding 7: four causes of the failed stacking, each set beside the CaP-X paper and CaP-X's repository

On 6 December 2026 this workshop measured four things in CaP-X as shipped
that lose cube stacking trials, and repaired each. What was wrong, what
was done and what it gained is in
[the four repairs](#fixes); the measurements
are in [RESULTS.md](RESULTS.md). This finding says what the paper and
CaP-X's own repository say about the same four things. Page numbers are
those of the paper's PDF (version 2), read as named in "How this file
was made".

**1. The cube's position.**

- The paper names "standard vision libraries like OpenCV … and Open3D"
  among the perception functions (section 2.1, page 3). It gives no
  figure for how exact an object position is.
- A program by Gemini-3-Pro that the paper prints in full (appendix I.1,
  "Stack These as High as You Can", pages 49 to 50) takes the object's
  center from the fitted box
  (`get_oriented_bounding_box_from_3d_points`), but its top and bottom
  height from the points themselves, the 98th and the 2nd percentile of
  their heights, with the comment "to filter outliers". So the paper's
  strongest writer did not take the height from the box either.
- Another report on CaP-X's repository,
  [issue 25](https://github.com/capgym/cap-x/issues/25) (open, with
  [pull request 26](https://github.com/capgym/cap-x/pull/26), open): with
  video recording off, CaP-X hands the perception functions the camera
  picture of the reset for the whole trial; its author reports 0 of 20
  for the restack task's reference program with recording off and 9 to
  14 of 20 with it on. This is not the setting of this workshop's runs:
  CaP-X's cube stacking settings file has `record_video: true`, and every
  trial here saved a video. What was measured here is a different stale
  picture: the first picture of a trial shows both cubes 11.5 mm above
  where they rest, because the cubes fall after the reset and the
  observation is not renewed. This workshop's cube position and grasp
  renew the picture themselves. Whether pull request 26 would cure that
  as well was not tested.

**2. The grasp.**

- The paper says so itself. Appendix F.2.3 (page 34): the grasp
  planner's "learned scoring lacks awareness of the broader task
  setting", and for a tabletop scene "a top-down approach strategy is
  inherently more reliable than side-approaches, regardless of their raw
  grasp scores". Its agent with a skill library (CaP-Agent0) wrote itself
  a function for it, `select_top_down_grasp` (appendix H.1, page 46),
  and the program of appendix I.1 calls it (page 50).
- Appendix J (page 56), on the LIBERO-PRO tasks: "many grasps generated
  on desired objects will be at an angle, this, when combined with the
  lack of collision-aware motion planning often results in other objects
  in the scene being knocked over during execution".
- CaP-X's high-level function `sample_grasp_pose`, the one the cube
  stacking prompt offers, takes the best-scored grasp
  (`capx/integrations/franka/control.py:279-415`) and has no such
  filter. CaP-X's own setup with the simulator's values does not ask the
  planner at all: it grasps at the cube's center with the hand straight
  down ([`control_privileged.py:93-110`](https://github.com/capgym/cap-x/blob/53e9966/capx/integrations/franka/control_privileged.py#L93-L110)), which is the grasp this
  workshop's repair makes from the camera.
- A follow-up comment on
  [CaP-X issue 29](https://github.com/capgym/cap-x/issues/29) reports
  that the grasp planner's server is never put into evaluation mode and
  draws random numbers without a seed, so that "for the same depth and
  mask the chosen grasp moves by about 5 mm between calls, which flips
  roughly a quarter of Stack oracle outcomes from run to run". Not
  reproduced here; it would fit the 4 to 9 of 10 of the same fixed
  program in six runs.

**3. The step after the release.**

- The prompt is a fixed text in CaP-X's task file
  (`capx/envs/tasks/franka/franka_pick_place.py:3-16`). That file has one
  commit in CaP-X's history, the release (`823fcc5`, 24 March 2026). The
  pages of the paper read here do not say who wrote the task prompts or
  how.
- The paper's human programs were improved by trial and error until
  they were reliable (appendix K.1, pages 57 to 58; quoted in
  [Finding 4](#finding-4)). Whether the reference program shipped in the
  task file is such a script is not said; the reporter of issue 29 asks
  CaP-X's authors just that. The shipped reference program moves the
  hand 0.1 m up after the release. The prompt's six rules name every
  other step of that program and not this one.
- The words "retract" and "home_pose" are nowhere in the paper. Its one
  printed program for this task (appendix E, a model after the paper's
  training, in setting S1) ends at `open_gripper()`.
- Two programs by Gemini-3-Pro that the paper prints in full, written
  with the low-level functions for other stacking tasks, both move the
  hand up after the release: "# Move to Post-Place (Lift Up)" (appendix
  I.1, page 51) and "# Move back up" (appendix I.2, page 54). The paper
  does not remark on the step.
- No report on this is open at CaP-X. A draft, with the one rule as a
  change to the task file, is in this workshop's folder `issues/`
  ([the prompt in detail](#prompt-in-detail)).

**4. The joint solver.**

- The paper: agents "call motion planners or inverse kinematics solvers
  such as PyRoki", which "can handle collision checking, reachability
  constraints, and action-space transformations, allowing agents to
  reason in a task-oriented Cartesian space while delegating execution
  feasibility to the controller" (section 2.1, page 3). Under future
  work it names "relying solely on inverse kinematics solutions that may
  be suboptimal when directly interpolated to in joint space" (appendix
  A, page 17).
- The three low-level `solve_ik` functions printed in appendix G (pages
  40 to 43) ask the solver up to 15 times, each time from the answer
  before, and stop when two answers agree to 0.001. The released
  low-level function set does the same through
  `solve_ik_with_convergence` (`capx/integrations/franka/common.py:66-98`).
  The released high-level `goto_pose`, the one the cube stacking prompt
  offers, asks once; the loop stands there commented out
  (`control.py:459-471` and `:486-498`). This workshop's repair makes
  `goto_pose` call that function.
- Measured here: asking again was not enough on its own. Asked for 490
  targets without a robot, the solver missed 38 as released, 38 when
  asked again, and 6 when it was also given the arm's joints for the
  first question. CaP-X's function set for its LIBERO tasks starts that
  way (`capx/integrations/franka/libero_privileged.py:29`).
- A comment on [CaP-X issue 29](https://github.com/capgym/cap-x/issues/29)
  reports a related fault: CaP-X keeps the solver's last answer from one
  trial to the next, so that a trial's first motion starts from the
  previous trial's last posture. Its author reports 31 of 100 for the
  Peg Insertion reference program as released and 100 of 100 with that
  answer cleared at every reset; for Cube Stack the same change gave 52
  to 54 of 100 against 49. This workshop's change does not clear the
  answer between trials. In its 20 trials the first target of every
  trial was reached all the same.
- Reported to CaP-X as
  [issue 41](https://github.com/capgym/cap-x/issues/41), with the change
  as a diff (`issues/capx-goto-pose-repeat-solver.md`).

**How the published 73 % for the human program holds up elsewhere.** The
same comment on issue 29 reports, for the cube stacking reference
program with the cubes found by SAM 3 (the paper's 73 %), 49 of 100
with the released defaults and 46 to 58 of 100 with other settings,
477 of 900 together. This workshop's six runs of ten trials gave 4 to 9
of 10, 37 of 60 together. Both lie below the paper's figure; neither
report knows the settings of the paper's runs (that comment asks
CaP-X's authors for them).

**Speed.** The paper's Table 9 (page 58; Gemini-3-Pro, cube stacking, 20
trials): with one program per trial and the cubes found by perception
models, 9.6 s to write the program and 20.0 s for the whole trial. Here,
with GPT-OSS-20B on this computer, ten such trials took 383 to 448 s by
CaP-X's own count in the four runs of 6 December made before the solver
repair, that is 38 to 45 s per trial.

**What this finding does not show.**

- What the repairs themselves do not cover is listed under
  [Limits that this workshop measured](#limits).
- The repairs were measured in the order they were found, each on top of
  the ones before. What each would gain alone was measured only for the
  cube position (nothing).
- The figures quoted from issues 25 and 29 are their reporters'. None
  was reproduced here. As read on 6 December 2026, both issues were open;
  issue 25 had no comment, the three comments on issue 29 were its
  reporter's own, and on pull request 26 a contributor of CaP-X had
  asked a colleague to look at it.
- Whether the paper's own runs used the released prompt, the released
  `goto_pose` and the released grasp settings is not known.

<a id="other-measured-setups"></a>
## Other measured setups

The setups measured beside the repaired cube stacking: CaP-X as Ryzers
ships it, CaP-X with several turns and a picture comparison, and GaP's
two shipped graphs. All details, logs and counting rules are in
[RESULTS.md](RESULTS.md).

**CaP-X as shipped**, red cube on green cube, 10 trials per setup, 4 December
2026 ([the runs](RESULTS.md#runs-of-4-december-2026-from-this-workshop)):

| Who writes the program | What finds the cubes | Stacked |
|---|---|---:|
| CaP-X's human-written reference program | The simulator's own values | 10 of 10 |
| CaP-X's human-written reference program | SAM 3 | 8 of 10 |
| CaP-X's human-written reference program | OWLv2 and SAM 2 | 5 of 10 |
| GPT-OSS-20B, local | The simulator's own values | 9 of 10 |
| GPT-OSS-20B, local | SAM 3 | 2 of 10 |
| GPT-OSS-20B, local | OWLv2 and SAM 2 | 1 of 10 |
| GPT-OSS-20B, local | SAM 3, several turns | 2 of 10 |
| GPT-OSS-20B, local | SAM 3, function set `FrankaControlApiReduced` | 5 of 10 |
| GPT-OSS-20B, local | SAM 3, function set `FrankaControlApiReducedExampleless` | 1 of 10 |

In those runs GPT-OSS-20B wrote the ten programs of one run at 36 to 57
tokens per second, and ten trials took 247 to 717 seconds per setup, by
CaP-X's own count.

**CaP-X with several turns and a picture comparison**, 4 and 5 December
([the runs](RESULTS.md#several-turns-with-picture-comparison-4-and-5-december-2026)):
with Gemini 3.1 Flash-Lite writing and Gemma 4 E4B on this computer comparing
the pictures, 3 of 10; with a measured position check added to every
program, 9 of 10 ([Finding 6](#finding-6)).

**GaP, its two shipped graphs**, 4 December
([the runs](RESULTS.md#gap-graph-as-policy)): with Gemma 4 E4B on this
computer as the picture model, the soup-can graph succeeded in 10 of 10
runs and the grocery graph in 5 of 5; with Gemini 3.1 Flash-Lite from
Google's free tier, in 9 of 10 twice and in 2 of 2. Writing a new graph
with Gemma 4 E4B gave no valid graph. The table, and what these counts do
and do not show, are in [Finding 2](#finding-2).

How to run these setups, from the workshop folder:

```bash
# one of CaP-X's shipped settings files, 10 trials; add the word "reference"
# to run CaP-X's own human-written program instead of a model's
cd third_party/Ryzers
cp ../../scripts/capx_stack_cubes_in_ryzers.sh llamacpp_cache/
../../.venv-ryzers/bin/ryzers run --name ryzerdocker \
  "bash /root/.cache/capx_stack_cubes_in_ryzers.sh franka_robosuite_cube_stack_sam2.yaml"

# GaP: the picture model's server, in one terminal (it stays in the foreground)
cp ../../scripts/gap_model_server_in_ryzers.sh llamacpp_cache/
../../.venv-ryzers/bin/ryzers run --name ryzerdocker \
  "bash /root/.cache/gap_model_server_in_ryzers.sh ggml-org/gemma-4-E4B-it-GGUF:Q4_0 8192 1"

# GaP: a shipped graph, in a second terminal ("quickstart" is the soup can,
# "grocery" the grocery packing; the number is how many runs)
cp ../../scripts/gap_*.sh ../../scripts/picture_request_relay.py packages/robotics/gap/outputs/
../../.venv-ryzers/bin/ryzers run --name gap \
  "bash /ryzers/graph-as-policy/outputs/gap_shipped_graph_in_ryzers.sh local quickstart 10"

# GaP: writing a graph; the server needs four slots (262144 4 in place of 8192 1)
../../.venv-ryzers/bin/ryzers run --name gap \
  "bash /ryzers/graph-as-policy/outputs/gap_generate_graph_in_ryzers.sh bowl_stack stack the middle black bowl on the back black bowl"
```

Measured durations: the soup-can graph takes about 5.5 minutes for the first
run and 35 seconds for each later one; one grocery run takes 17 to 21
minutes; writing the graph took 18 minutes and ended without a valid graph.

<a id="baseline-rules"></a>
### Rules of the baseline

The workshop began on 4 December 2026 as a baseline: CaP-X and GaP exactly as
Ryzers ships them. The tables above were measured under these rules:

- Every command comes from the Ryzers README of the package, or from the
  method's own documentation at the commit Ryzers pins.
- No file of CaP-X, GaP or Ryzers is edited. No program, prompt, graph or grasp
  logic is added.
- A failure is reported as it is. Nothing is retried, tuned or worked around.
- Every model runs on this computer. No hosted service is used.

Two things differ from the READMEs in every run:

1. The base image carries the company's certificates (the README's chapter
   [Environment](README.md#environment)).
2. A model server on this computer stands where the READMEs name OpenRouter, a
   hosted service. For CaP-X this is the README's own section "Local LLM:
   llama.cpp". For GaP it is GaP's documented settings `GAP_VLM_BASE_URL` and
   `GAP_VLM_MODEL` for the picture questions and `endpoint:` for the graph
   writer.

One comparison leaves the rules, on the user's order: GaP's two shipped graphs
were also run with Gemini as the picture model. Three things differ there:

3. A hosted model is used: `gemini-3.1-flash-lite` at Google's own address
   with a key of Google's free tier, not OpenRouter as in the README.
4. The model's name is set, because Google lists GaP's default name
   `gemini-3.1-flash-lite-preview` as shut down
   ([Ryzers issue 110](https://github.com/AMDResearch/Ryzers/issues/110)).
5. A relay of this workshop sends a picture request again when Google refuses
   it or does not answer. GaP itself is not edited.

The CaP-X runs made since the evening of 4 December 2026 leave the rules too,
on the user's order. `RESULTS.md` marks each of them, and none changes a
figure of the baseline tables:

6. CaP-X's settings with several turns and picture comparison were run with
   `gemini-3.1-flash-lite` on Google's free tier as the program writer,
   through the same relay; the picture comparison was answered by Gemma 4
   E4B on this computer.
7. Things of this workshop are added to CaP-X's runs: lines that measure, a
   cube position and a grasp under CaP-X's own function names, and one rule
   in the prompt. They reach CaP-X through a settings file written when a
   run starts and through a module of this workshop that the settings file
   names; no file of CaP-X is edited for them.
8. One file of CaP-X is changed for the runs with the solver repair
   (`issues/capx-goto-pose-repeat-solver.patch`). The change is applied
   inside the run's container, which Ryzers removes after the run. The image
   stays as built, and every run first checks that.

## What follows for this workshop

- **Cube stacking with CaP-X works on this computer with a small local
  model.** With the four repairs of [Finding 7](#finding-7), programs
  written by GPT-OSS-20B stacked 10 of 10 in two runs, one program per
  trial, with no hosted model and no search over programs. With CaP-X as
  shipped the same model stacked 1 and 2 of 10.
- **What was missing was not a stronger writer.** Three of the four
  causes lie in CaP-X's functions and one in its prompt. The paper names
  two of them itself (straight-down grasps are more reliable; the solver
  loop of its low-level functions), and other people have reported
  related faults on CaP-X's repository.
- **With several turns, "finished" rests on a measurement, not on a
  picture model's description** ([Finding 6](#finding-6)). Every program
  ends with the position check, and the writer may finish only on its
  verdict. Gemini 3.1 Flash-Lite reads the pictures far better than
  Gemma 4 E4B, but to CaP-X's own request it errs too, so the check
  stays with either model.
- **The runs with several turns were not repeated with the four
  repairs.** In the one run with the position check 9 of 10 trials
  stacked, and a third of the writer's programs stopped with an error
  ([the programs one by one](RESULTS.md#the-runs-with-the-position-check-program-by-program-5-december-2026)).
- **Open at CaP-X, as read on 6 December 2026:** the solver change is
  reported ([issue 41](https://github.com/capgym/cap-x/issues/41)) and
  was not answered; no report on the prompt rule is open; the other
  faults found on the way (the box fit, the stale first picture, the
  cube orientation read in the wrong order) have no report.
- **GaP stays in this workshop as a measured baseline.** If it is used
  further, its strengths point to packing and sorting jobs, to steering
  a VLA, and to producing training episodes, not to stacking.
- **The one open test that would settle "GaP for stacking"** is
  `gap generate` on the bowl stacking task with the writer the paper
  used, Gemini 3.1 Flash-Lite. Its duration has not been measured; with
  Gemma it took 1,105 seconds for 22 requests.

<a id="not-verified-not-found"></a>
## Not verified, not found

- "About 27.7 %" for the best model in CaP-X's single-turn test, given by
  the parallel session: not found in the text of the paper (its per-model
  results are in charts). Not used above.
- Under which CaP-X setting, and with which models, the RoboAuto paper
  ran CaP-Agent0 for its 98 % on cube stacking; and whether the cube
  positions came from the simulator or from a perception model.
- Whether `examples/collect_and_train` and `examples/steered_policy` run
  in the Ryzers image on this computer. Their pages ask for CUDA.
- GaP's varied scenes (moved objects, swapped basket) were not run here;
  the 15 of 15 are two fixed scenes.
- Whether a stronger writer produces a valid graph for bowl stacking.
- The GaP paper's Table 1 was read from text; the assignment of numbers
  to columns follows the order of the table's heading and was not
  checked against the typeset table.
- No figure in this file comes from a real robot of ours. There is none
  in this workshop.
- For [Finding 6](#finding-6):
  - Whether a picture rendered larger than 512 by 512 pixels changes
    Gemma's answers. Only the enlarged 512 by 512 picture was tested.
  - The budget 1120: the server aborted with its default batch size, and
    no larger one was tried.
  - At which resolution Gemini reads a picture.
  - Google's limit of requests per minute for Gemini 3.1 Flash-Lite on
    the free tier. Its page names none; in the comparison of the two
    picture models 49 tries were refused.
  - Three requests left untested: thinking with CaP-X's order unchanged,
    the question of our own with thinking, and the guide's detection
    format ("detect red cube and green cube", answered with boxes).
  - The answers were read by one reader. A second judge with a written
    rubric did not grade them.
  - How much the 9 of 10 with the position check varies from run to
    run. It was run once; a repeat was not run (the user's decision of
    5 December 2026).
  - How much of the step from 3 to 9 of 10 is due to the position check
    alone. Gemma's token budget per picture changed between the two
    runs as well.
  - What the check prints while the gripper still holds the red cube
    above the green cube. That case was not measured; by its numbers
    the check could call it STACKED.
  - What the check prints when SAM 3 does not find a cube after the
    program. Not seen in the 31 trials.
  - What was not determined about the single programs of the runs with
    several turns (the stopped programs, the failed trial, the cube
    lost at the lift) is listed with them in
    [RESULTS.md](RESULTS.md#the-runs-with-the-position-check-program-by-program-5-december-2026). Those runs were
    not repeated with the four repairs.
