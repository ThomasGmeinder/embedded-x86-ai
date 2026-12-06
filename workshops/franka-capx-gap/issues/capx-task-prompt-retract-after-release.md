# Issue for capgym/cap-x: the cube stacking prompt has no rule for the step after the release

Status: filed on 6 December 2026, 13:49, on the user's word, as
https://github.com/capgym/cap-x/issues/40 by `ThomasGmeinder`. The text
below the line is the text as filed (read back from GitHub and compared). No
pull request was opened, on the user's word; the issue carries the change as
a diff.

The proposed change is the file next to this one,
`capx-task-prompt-retract-after-release.patch` (one added line).

Checked before writing, on 6 December 2026:

- The patch applies cleanly (`git apply --check`) to CaP-X's `main` (`acac62f`,
  23 November 2026) and to `53e9966`, the commit in the image the runs used.
  The task file is the same at both commits.
- CaP-X's prompt with the patch applied is, character for character, the
  task prompt this workshop's four runs with the rule sent (compared with the
  saved `initial_prompt.txt` of each of their 22 trials;
  `tests/test_capx_prompt_patch.py` keeps the patch and the rule of the runs
  the same).
- No issue or pull request of capgym/cap-x names this step (searched for
  "retract", "home_pose", "knock", "prompt" and "stack", open and closed). The
  nearest is issue 29, about the same prompt naming functions that the
  reduced function set does not offer.
- The counts below were made again from the saved program files and trial
  folders, not copied from earlier notes.

What is below the line is the text of the issue.

---

## Title

Cube Stack prompt has no rule for the step after the release: written programs call `home_pose()` from the placing height and knock the cube off

## Summary

The reference program for cube stacking retracts the gripper 0.1 m straight
up after it opens the gripper. The prompt that a language model gets for the
same task never says so: its goal ends with "then release it", and none of
its six "Key rules" covers what follows the release. Where `home_pose` is
offered, most programs written by a model go from `open_gripper()` straight
to `home_pose()`, and that move pushes the cube off the cube below it.

One more Key rule fixes this in our runs (patch at the end).

## Where this is in the code

All paths and lines at `main` (`acac62f`); the same at `53e9966`.

- The prompt: `PROMPT` in `capx/envs/tasks/franka/franka_pick_place.py`,
  lines 3-16. Goal, line 5: "Pick up the red cube and gently stack it on top
  of the green cube, then release it." Key rules, lines 8-13: the extent, the
  quaternion for placing, `z_approach=0.1`, the lift after the grasp ("at
  least +0.2m in Z"), the stacking height, "Nothing should be dropped from a
  height".
- The reference program in the same file, lines 42-47:

  ```python
  open_gripper()

  # Retract after placing
  post_place_pos = place_pos.copy()
  post_place_pos[2] += 0.1
  goto_pose(post_place_pos, place_quat)
  ```

  It never calls `home_pose`. The model does not see this program.
- `home_pose` is offered to the model only with `FrankaControlApi` in
  simulation (`capx/integrations/franka/control.py:96-100`). Its description
  is "Move the robot to a safe home pose." (`control.py:503-505`). It sends
  all seven joints to fixed values with one call
  (`control.py:514-525`); the hand does not rise first.
- `FrankaControlPrivilegedApi` does not offer `home_pose`
  (`control_privileged.py:53`, commented out).

## What the written programs do

Program writer: GPT-OSS-20B (`gpt-oss-20b`, run locally with llama.cpp), one
program per trial, robosuite `Stack`, CaP-X at `53e9966` as built by the
AMDResearch/Ryzers package. That build differs from `53e9966` in four places,
none of them in the files named above: a longer wait for the perception
servers in `capx/envs/runner.py`, one added function-set registration in
`capx/integrations/__init__.py`, an added Molmo server launcher, and the
added settings file of the third row below. "Stacked" is CaP-X's own "task
completed". Counted from the saved `code.py` of every trial: what the program
calls after its last `open_gripper()`.

CaP-X's prompt, functions and settings as released:

| Settings file | `home_pose` offered | Programs | `home_pose()` straight after the release | Another move first, then `home_pose()` | Stacked |
|---|---|---|---|---|---|
| `franka_robosuite_cube_stack_privileged.yaml` | no | 10 | 0 (6 end at the release, 4 make one more move) | 0 | 9 of 10 |
| `franka_robosuite_cube_stack.yaml` (SAM 3) | yes | 10 | 6, stacked 0 of 6 | 4, stacked 2 of 4 | 2 of 10 |
| the same task with OWLv2 and SAM 2 finding the cubes (`franka_robosuite_cube_stack_sam2.yaml`, a settings file of the AMDResearch/Ryzers package, not of this repository) | yes | 10 | 9, stacked 1 of 9 | 1, stacked 0 of 1 | 1 of 10 |

All three runs sent CaP-X's task prompt unchanged. In the two runs with
`home_pose` offered, other things also lose trials (the cube position and the
grasp), so these rows show what the programs do, not what the move costs.

To see what the move costs we took those other two causes out: the cube
position is taken from the SAM 3 mask without the oriented box fit, and the
grasp is straight down at that position. The prompt, the four motion
functions and everything else are CaP-X's. Four runs with CaP-X's prompt as
released, then four runs with the one rule added (each kind: two runs of one
trial and two runs of ten):

| Prompt | Programs | `home_pose()` straight after the release | Another move first, then `home_pose()` | Stacked |
|---|---|---|---|---|
| As released | 22 | 17, stacked 6 of 17 | 5, stacked 5 of 5 | 11 of 22 (1 of 1, 6 of 10, 1 of 1, 3 of 10) |
| With the rule | 22 | 0 | 22, stacked 21 of 22 | 21 of 22 (1 of 1, 9 of 10, 1 of 1, 10 of 10) |

Over all 42 programs written with `home_pose` offered and the prompt as
released, 32 call `home_pose()` straight after the release; 7 of those 32
stacked the cube, against 7 of the 10 that moved first.

What the simulator's own state shows (read after every motion call;
millimeters):

- Prompt as released, one run of ten: in all ten trials the simulator said
  "task completed" when the gripper had opened. Seven programs then called
  `home_pose()` with the cube set down well (1 to 7 beside the green cube's
  center); six of those seven cubes lay on the table at the end, 64 to 97 from
  the green cube's center. The two programs that moved up first kept the
  cube. The tenth cube had been set down 37 beside the center and was already
  tipping.
- With the rule, a run of one trial and a run of ten: ten of the eleven cubes
  were set down, and all ten lay at the same place to the millimeter after
  the move up and after `home_pose()`. The eleventh was lost at the grasp.
- When the gripper has opened, the gripper body is at the height of the red
  cube's center, so the fingers stand on both sides of the cube.

## Why we think the model does this

The model is told to lift after the grasp but nothing about the step after
the release, and it is offered a function described as moving the robot to a
"safe" home pose. Every one of the 42 programs written with `home_pose`
offered and the prompt as released calls it after the release. The reference
program shows that the authors intended a retract; the prompt does not pass
that on. This is our reading; the code and the paper state no reason.

The paper's Figure 17 gives GPT-OSS-20B 83 % with the simulator's cube
positions (S1) and 29 % with perception (S2) on this task, and section 5
names "compounding perception and control errors" for that step. Our counts
for the same model are 9 of 10 and 2 of 10. `home_pose` is offered in S2 and
not in S1, so this step can be a part of that gap for this task. How large a
part on CaP-X as released we have not measured (see below).

## Proposed change

One line, the seventh Key rule, in the form of the rule for the lift, with
the height the reference program uses:

```diff
--- a/capx/envs/tasks/franka/franka_pick_place.py
+++ b/capx/envs/tasks/franka/franka_pick_place.py
@@ -11,6 +11,7 @@ Key rules:
 - After grasping, lift the cube to a safe height (at least +0.2m in Z) before moving laterally to the placement location.
 - The stacking height formula is: place_z = green_center_z + green_extent[2]/2 + red_extent[2]/2
 - Nothing should be dropped from a height. Always approach with z_approach for controlled descent.
+- After releasing the cube, retract the gripper straight up (at least +0.1m in Z) before any other motion.
 
 Write ONLY executable Python code (no code fences). Import numpy if needed.
 """
```

The diff applies cleanly (`git apply --check`) to `main` at `acac62f` and to
`53e9966`.

The task file is the place `capx/envs/tasks/base.py:107-108` names as "the
single source of truth for the default task prompt". We measured the rule
through the settings' `prompt` override, with nothing of CaP-X edited; the
text the model received is the same as with this patch. Until the task file
is changed, the same works for anyone without touching CaP-X: set `prompt` in
a copy of the settings file to the task prompt with this line added.

## What this does not show

- The rule was measured with our replacements for the cube position and the
  grasp in place, not on CaP-X as released. On CaP-X as released those two
  also lose trials (the reference program, which retracts, stacked 4 to 9 of
  10 in our six runs with SAM 3), so a run of ten trials there would not
  separate this step from them.
- One model (GPT-OSS-20B), 22 programs with the rule, 10 trials per run and
  different cube layouts in every run.
- The patch changes the prompt of the four settings files in
  `env_configs/cube_stack/` that have no prompt of their own
  (`franka_robosuite_cube_stack.yaml`, `..._privileged.yaml`,
  `..._reduced_api.yaml`, `..._reduced_api_exampleless.yaml`). We ran it with
  `FrankaControlApi` only.
- The multi-turn settings files of this task set a prompt of their own that
  has no Key rules and no word about this step; the patch does not reach
  them. Not measured.
- `capx/envs/tasks/franka/franka_cube_restack.py` has the same shape: its
  reference program retracts (lines 50-53), its prompt has no rule for it.
  Not measured.
- Which part of the hand touches the cube during `home_pose()` is not
  measured.
