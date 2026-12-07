# CaP-X programs: written by a human and written by a language model

CaP-X (Code-as-Policy,
[github.com/capgym/cap-x](https://github.com/capgym/cap-x)) moves the robot
by running a Python program. "CaP-X as shipped" below means that
repository's code at commit `53e9966`, unchanged. It is also the code that
AMD's Ryzers package
([packages/robotics/capx](https://github.com/AMDResearch/Ryzers/tree/main/packages/robotics/capx))
builds into the image the trials below ran in. The program may call six
functions that CaP-X provides:

| Function | What it does |
|---|---|
| `get_object_pose(name, return_bbox_extent)` | Finds the named object in the camera picture; returns its position, an orientation and, when asked, its side lengths |
| `sample_grasp_pose(name)` | Returns a position and orientation at which the gripper can grasp the object |
| `goto_pose(position, quaternion_wxyz, z_approach)` | Moves the gripper there; with `z_approach` it first arrives that many meters before the point (above it, for a gripper that points down) and then moves to it |
| `open_gripper()`, `close_gripper()` | Open and close the gripper |
| `home_pose()` | Moves the arm to a fixed pose (CaP-X's description: "a safe home pose"). Offered only by the camera-based function set, in simulation |

The task in every example: a simulated Franka Panda arm puts the red cube on
the green cube.

A program comes from one of two places:

- **A human wrote it.** CaP-X ships one fixed program per task in the task's
  file (it calls it `ORACLE_CODE`). The option `--use-oracle-code True` runs
  it; no language model is asked.
- **A language model writes it,** new for every trial. The model gets a
  prompt: the goal, a list of "Key rules" and the descriptions of the
  functions. It does not get the human's program. The goal and the Key
  rules are a fixed text in the same task file as the human's program
  (it calls it `PROMPT`); that file has one commit in CaP-X's history,
  its release of 24 March 2026 (`823fcc5`).

Every program below is copied character for character, either from CaP-X's
source (commit `53e9966`) or from the file `code.py` that CaP-X saved for
that trial. One exception: in two comments of L3 the model wrote a narrow
no-break space between a number and "m"; it is an ordinary space here. The
saved files are under
`third_party/Ryzers/packages/robotics/capx/outputs/` (not in git). All counts
are from [RESULTS.md](RESULTS.md).

## The differences at a glance

| | Human (CaP-X's reference program) | Language model |
|---|---|---|
| What the writer knows | The robot and the task | Only the prompt |
| Text | The same in every trial | New in every trial; the steps come in the same order, the details vary |
| After the cube is released | Moves the gripper 0.1 m straight up. Never calls `home_pose` | Does what the prompt says, and the prompt says nothing: the program ends at the release (where `home_pose` is not offered, L1) or sends the arm home at once (where it is offered, L2) |
| Calls the human does not make | None | Often `open_gripper()` before the grasp and `home_pose()` at the start |
| Python errors | The text is fixed | 0 of the 33 programs by GPT-OSS-20B of 6 December; 12 of the 37 programs by Gemini 3.1 Flash-Lite of 5 December |
| Cube stacked, CaP-X as shipped, cubes found with SAM 3 | 4 to 9 of 10 (six runs of ten trials) | 1 and 2 of 10 (GPT-OSS-20B) |
| Cube stacked, CaP-X as shipped, cubes taken from the simulator | 10 of 10 | 9 of 10 (GPT-OSS-20B) |
| Cube stacked, with this workshop's cube position and grasp | 31 of 31 | 6 of 10 and 3 of 10 (GPT-OSS-20B) |
| The same, with one rule added to the prompt (L3) | not needed | 9 and 10 of 10 (GPT-OSS-20B) |
| The same, with CaP-X's `goto_pose` changed to ask its joint solver again, starting from the arm's joints | 10 of 10 | 10 and 10 of 10 (GPT-OSS-20B) |

## Programs written by a human

### H1. CaP-X's reference program for this task

Source: `capx/envs/tasks/franka/franka_pick_place.py`, lines 17 to 48.

```python
import numpy as np

_, _, green_ext = get_object_pose("green cube", return_bbox_extent=True)
_, _, red_ext = get_object_pose("red cube", return_bbox_extent=True)

# Sample a grasp pose for the red cube and pick it up
pick_pos, pick_quat = sample_grasp_pose("red cube")
goto_pose(pick_pos, pick_quat, z_approach=0.1)
close_gripper()
# Lift the red cube after grasping
post_pick_pos = pick_pos.copy()
post_pick_pos[2] += 0.2
goto_pose(post_pick_pos, pick_quat)

# Compute placement pose on top of the green cube
green_pos, _, _ = get_object_pose("green cube", return_bbox_extent=False)

place_pos = green_pos.copy()
place_pos[2] = green_pos[2] + green_ext[2]/2 + red_ext[2]/2
# Use down orientation for placement
place_quat = np.array([0.0, 0.0, 1.0, 0.0])

# Approach and place the red cube on the green cube
goto_pose(place_pos, pick_quat, z_approach=0.1)
open_gripper()

# Retract after placing
post_place_pos = place_pos.copy()
post_place_pos[2] += 0.1
goto_pose(post_place_pos, place_quat)
```

What to notice:

- **The last four lines.** After the release the gripper goes 0.1 m straight
  up. The program never calls `home_pose`.
- The green cube is measured twice: its side lengths at the start, its
  position again while the red cube is in the gripper.
- It makes no call that is not needed: no `open_gripper()` before the grasp
  (the gripper starts open), no `home_pose()`.

The prompt that a language model gets for this same task is in the same file,
lines 3 to 16. Its six Key rules name the lift after the grasp, the approach
from above, the quaternion to use and the height formula. None of them names
the step of the last four lines.

### H2. CaP-X's reference program for the restack task

Source: `capx/envs/tasks/franka/franka_cube_restack.py`, lines 10 to 54. This
workshop has not run this task; the program is here as a second example of
how the human writes.

```python
import numpy as np

_, _, green_ext = get_object_pose("green cube", return_bbox_extent=True)
_, _, red_ext = get_object_pose("red cube", return_bbox_extent=True)


# Sample a grasp pose for the green cube and pick it up
pick_pos, pick_quat = sample_grasp_pose("green cube")
goto_pose(pick_pos, pick_quat, z_approach=0.1)
close_gripper()
# Lift the green cube after grasping
post_pick_pos = pick_pos.copy()
post_pick_pos[0] -= 0.15
post_pick_pos[2] += 0.1
goto_pose(post_pick_pos, pick_quat)
open_gripper()

# Sample a grasp pose for the red cube and pick it up
pick_pos, pick_quat = sample_grasp_pose("red cube")
goto_pose(pick_pos, pick_quat, z_approach=0.1)
close_gripper()
# Lift the red cube after grasping
post_pick_pos = pick_pos.copy()
post_pick_pos[0] -= 0.15
post_pick_pos[2] += 0.3
goto_pose(post_pick_pos, pick_quat)

# Compute placement pose on top of the green cube
green_pos, _, _ = get_object_pose("green cube", return_bbox_extent=False)

place_pos = green_pos.copy()
place_pos[2] = green_pos[2] + green_ext[2] + red_ext[2]
# Use down orientation for placement
place_quat = np.array([0.0, 0.0, 1.0, 0.0])

# Approach and place the red cube on the green cube
goto_pose(place_pos, pick_quat, z_approach=0.1)
open_gripper()

# Retract after placing
post_place_pos = place_pos.copy()
post_place_pos[2] += 0.1
goto_pose(post_place_pos, place_quat)
```

What to notice: it ends with the same four lines as H1. Again no `home_pose`.

## Programs written by a language model

### L1. GPT-OSS-20B, CaP-X as shipped, `home_pose` not offered: the program ends at the release

- Writer: GPT-OSS-20B on this computer (llama.cpp), one program per trial.
- Settings: CaP-X's `franka_robosuite_cube_stack_privileged.yaml`, unchanged.
  The functions take the cubes from the simulator, and this function set does
  not offer `home_pose`.
- Run of 4 December 2026, trial 2 of 10. This trial: stacked. The run: 9 of
  10.
- File: `gpt-oss-20b/franka_robosuite_cube_stack_privileged/trial_02_sandboxrc_0_reward_1.000_taskcompleted_1/code.py`

```python
# Code block 0
import numpy as np

# Ensure gripper is open before starting
open_gripper()

# Retrieve positions and extents of the red and green cubes
red_pos, _, red_bbox = get_object_pose("red cube", return_bbox_extent=True)
green_pos, _, green_bbox = get_object_pose("green cube", return_bbox_extent=True)

# Sample a grasp pose for the red cube
grasp_pos, grasp_quat = sample_grasp_pose("red cube")

# Approach the red cube for grasping
goto_pose(grasp_pos, grasp_quat, z_approach=0.1)

# Close the gripper to grasp the red cube
close_gripper()

# Lift the cube to a safe height (+0.2 m in Z)
lift_pos = grasp_pos + np.array([0, 0, 0.2])
goto_pose(lift_pos, grasp_quat)

# Calculate the placement height (stacking on top of the green cube)
place_z = green_pos[2] + green_bbox[2] / 2 + red_bbox[2] / 2
place_pos = np.array([green_pos[0], green_pos[1], place_z])

# Approach the placement location
goto_pose(place_pos, grasp_quat, z_approach=0.1)

# Release the red cube
open_gripper()
```

What to notice:

- The program follows the Key rules almost word for word: `z_approach=0.1`,
  "+0.2 m in Z", the height formula.
- It stops where the prompt's goal stops ("then release it"). The human's
  retract is missing. 6 of the 10 programs of this run end like this; the
  other 4 make one more move.
- With nothing else to call, leaving the gripper around the cube does no
  harm.

### L2. GPT-OSS-20B, `home_pose` offered, no rule for after the release: the arm goes home and takes the cube along

- Writer: GPT-OSS-20B on this computer, one program per trial.
- Settings: CaP-X's prompt, unchanged. The cube position and the grasp are
  this workshop's repaired ones. CaP-X's camera-based function set offers
  `home_pose`, described to the model as "Move the robot to a safe home
  pose".
- Run of 6 December 2026, 12:11, trial 1 of 10
  (`runs/capx-gpt-oss-fixes-20261206-121114`). This trial: lost. The run: 3
  of 10.
- File: `gpt-oss-20b/earlier-runs-20261206-114613-franka_cube_stack_gpt_oss_fixes/trial_01_sandboxrc_0_reward_0.004_taskcompleted_0/code.py`

```python
# Code block 0
import numpy as np

# Get positions and extents of the cubes
red_pos, _, red_extent = get_object_pose("red cube", return_bbox_extent=True)
green_pos, _, green_extent = get_object_pose("green cube", return_bbox_extent=True)

# Half-height of each cube
red_half_h = red_extent[2] / 2.0
green_half_h = green_extent[2] / 2.0

# Sample a grasp pose for the red cube
grasp_pos, grasp_quat = sample_grasp_pose("red cube")

# Open the gripper before approaching
open_gripper()

# Approach the red cube from above (z_approach = 0.1 m)
goto_pose(grasp_pos, grasp_quat, z_approach=0.1)

# Grasp the cube
close_gripper()

# Lift the cube to a safe height (+0.2 m)
lift_pos = grasp_pos + np.array([0.0, 0.0, 0.2])
goto_pose(lift_pos, grasp_quat)

# Compute the placement position on top of the green cube
place_z = green_pos[2] + green_half_h + red_half_h
place_pos = np.array([green_pos[0], green_pos[1], place_z])

# Approach the placement position from above
goto_pose(place_pos, grasp_quat, z_approach=0.1)

# Release the cube
open_gripper()

# Return to the home pose
home_pose()
```

What to notice:

- Up to `open_gripper()` the program is right. When the gripper had opened,
  the simulator had the red cube 1 mm beside the green cube's center and 45 mm
  above it, and said "task completed".
- **The last line loses the trial.** `home_pose()` sends all seven joints to
  fixed values at once, with the fingers still on both sides of the cube.
  After it the red cube lay on the table, 68 mm from the green cube's center.
- Wherever `home_pose` is offered, all 32 saved programs of GPT-OSS-20B
  without the rule of L3 end with it; 23 of them call it straight after the
  release.

### L3. GPT-OSS-20B, the same setup with one rule added to the prompt: the gripper moves up first

- Writer and functions as in L2.
- Prompt: CaP-X's, with one line added as the last Key rule: "- After
  releasing the cube, retract the gripper straight up (at least +0.1m in Z)
  before any other motion." It is given to CaP-X through the settings file,
  which is CaP-X's own way to change a prompt; nothing of CaP-X is edited.
- Run of 6 December 2026, 12:48, trial 1 of 10
  (`runs/capx-gpt-oss-fixes-20261206-124806`). This trial: stacked. The run:
  9 of 10.
- File: `gpt-oss-20b/franka_cube_stack_gpt_oss_fixes/trial_01_sandboxrc_0_reward_1.000_taskcompleted_1/code.py`

```python
# Code block 0
import numpy as np

# Get poses and extents for the red and green cubes
red_pos, _, red_extent = get_object_pose('red cube', return_bbox_extent=True)
green_pos, _, green_extent = get_object_pose('green cube', return_bbox_extent=True)

# Sample a reliable grasp pose for the red cube
grasp_pos, grasp_quat = sample_grasp_pose('red cube')

# 1. Approach the red cube from above
goto_pose(grasp_pos, grasp_quat, z_approach=0.1)

# 2. Close the gripper to grasp the cube
close_gripper()

# 3. Lift the cube to a safe height (at least 0.2 m above grasp position)
lift_pos = grasp_pos + np.array([0.0, 0.0, 0.2])
goto_pose(lift_pos, grasp_quat)

# 4. Compute placement pose on top of the green cube
place_z = green_pos[2] + green_extent[2] / 2.0 + red_extent[2] / 2.0
place_pos = np.array([green_pos[0], green_pos[1], place_z])

# 5. Approach the placement pose from above
goto_pose(place_pos, grasp_quat, z_approach=0.1)

# 6. Release the cube
open_gripper()

# 7. Retract the gripper straight up at least 0.1 m
retract_pos = place_pos + np.array([0.0, 0.0, 0.1])
goto_pose(retract_pos, grasp_quat)

# 8. Return to a safe home pose
home_pose()
```

What to notice:

- Step 7 is the human's retract, now written by the model, in the rule's own
  words. All 11 programs written with the rule have it.
- The model still goes home afterwards (step 8, "a safe home pose" in its own
  comment). From 0.1 m above the cube that does no harm: the cube lay 2 mm
  beside the green cube's center after the release, after the retract and
  after the home move.
- One difference to the human is left: the human retracts with the gripper
  set straight down (`place_quat`), the model keeps the grasp's quaternion.

### L4. Gemini 3.1 Flash-Lite, several programs per trial: the first one stops with a Python error

- Writer: `gemini-3.1-flash-lite` on Google's free tier. CaP-X's settings
  with several turns: after each program the writer gets what the program
  printed and may write another one.
- Prompt: the one of CaP-X's file
  `franka_robosuite_cube_stack_multiturn_vdm.yaml`, which has a goal and no
  Key rules, with this workshop's position check added.
- Run of 5 December 2026, trial 8 of 10. This trial: stacked by the second
  program. The run: 9 of 10.
- File: `gemini-3.1-flash-lite/franka_cube_stack_position_check/trial_08_sandboxrc_1_reward_0.237_taskcompleted_0/code.py`
- In each of the two programs the last seven lines, from `import numpy as np`
  to the `print`, are not the model's: they are this workshop's check lines,
  which the prompt told the writer to end every program with.

```python
# Code block 0
# Get the grasp pose for the red cube
red_pos, red_quat = sample_grasp_pose("red cube")

# Move to the red cube, grasp it
goto_pose(red_pos, red_quat, z_approach=0.1)
close_gripper()

# Get the green cube position to place the red cube on top
green_pos, _, _ = get_object_pose("green cube")

# Move to a position above the green cube
# Use a default downward orientation (0, 0, 1, 0)
place_pos = green_pos + np.array([0, 0, 0.15])
goto_pose(place_pos, np.array([0, 0, 1, 0]), z_approach=0.05)

# Place the red cube
goto_pose(green_pos + np.array([0, 0, 0.08]), np.array([0, 0, 1, 0]))
open_gripper()

import numpy as np
home_pose()
check_red_pos, _, _ = get_object_pose("red cube")
check_green_pos, _, _ = get_object_pose("green cube")
check_height = round(float(check_red_pos[2] - check_green_pos[2]), 3)
check_distance = round(float(np.linalg.norm(check_red_pos[:2] - check_green_pos[:2])), 3)
print("STACK CHECK: the red cube center is", check_height, "m above the green cube center; horizontal distance", check_distance, "m; verdict:", "STACKED" if check_height >= 0.02 and check_distance <= 0.04 else "NOT STACKED")

# Code block 1
import numpy as np

# Re-attempting the task since the previous attempt failed due to a NameError
# and the stack was not completed.

# Get the grasp pose for the red cube
red_pos, red_quat = sample_grasp_pose("red cube")

# Move to the red cube, grasp it
goto_pose(red_pos, red_quat, z_approach=0.1)
close_gripper()

# Get the green cube position to place the red cube on top
green_pos, _, _ = get_object_pose("green cube")

# Move to a position above the green cube
# Use a default downward orientation (0, 0, 1, 0)
place_pos = green_pos + np.array([0, 0, 0.15])
goto_pose(place_pos, np.array([0, 0, 1, 0]), z_approach=0.05)

# Place the red cube
# Use 0.08m as height estimation (assuming cubes are roughly 0.04m-0.05m each)
goto_pose(green_pos + np.array([0, 0, 0.08]), np.array([0, 0, 1, 0]))
open_gripper()

import numpy as np
home_pose()
check_red_pos, _, _ = get_object_pose("red cube")
check_green_pos, _, _ = get_object_pose("green cube")
check_height = round(float(check_red_pos[2] - check_green_pos[2]), 3)
check_distance = round(float(np.linalg.norm(check_red_pos[:2] - check_green_pos[:2])), 3)
print("STACK CHECK: the red cube center is", check_height, "m above the green cube center; horizontal distance", check_distance, "m; verdict:", "STACKED" if check_height >= 0.02 and check_distance <= 0.04 else "NOT STACKED")
```

What to notice:

- The first program uses `np` before anything imports it. CaP-X recorded
  "NameError: name 'np' is not defined". The first line that uses `np` comes
  after the grasp and before the move to the green cube.
- The second program is the first one again, with the import at the top and
  one more comment. Its
  check line printed "the red cube center is 0.048 m above the green cube
  center; horizontal distance 0.02 m; verdict: STACKED".
- Without Key rules the writer guesses: it puts the cube 0.08 m above the
  green cube's center instead of measuring the cubes ("assuming cubes are
  roughly 0.04m-0.05m each"), and it places with the fixed orientation
  (0, 0, 1, 0) instead of the grasp's quaternion.
- Of the 37 programs of this run, 12 stopped with an error: 6 "too many
  values to unpack", 4 "name 'np' is not defined", 2 from the grasp function.

## What the examples show

- A language model writes what the prompt says, close to word for word (the
  comments of L1 to L3 repeat the Key rules), and it leaves out what the
  prompt leaves out.
- The human's program holds a step that CaP-X's prompt never mentions: the
  retract after the release. A function that sounds safe (`home_pose`) then
  fills the gap, and the cube is knocked off (L2).
- The repair that worked was to say the missing step in the prompt, in the
  place CaP-X provides for it (L3): 9 and 10 of 10 against 6 and 3 of 10, two
  runs of ten trials each. The same rule as a change to CaP-X's own task
  file is kept as a patch in `issues/`.
- Other writers make that step unprompted. Two programs by Gemini-3-Pro that
  the CaP-X paper ([arXiv 2603.22435](https://arxiv.org/abs/2603.22435))
  prints in full, for other stacking tasks and with CaP-X's low-level
  functions, both move the hand up after the release (the lines are taken
  from the PDF's text). Appendix I.1, page 51:

  ```python
      # Move to Place
      execute_pose_move(place_pose)
      open_gripper()

      # Move to Post-Place (Lift Up)
      execute_pose_move(pre_place)
  ```

  Appendix I.2, page 54:

  ```python
      # Open gripper
      open_gripper()

      # Move back up
      joints = solve_ik(hover_pos, place_quat)
      move_to_joints(joints)
  ```

- What the examples do not show: a correct program can still lose the trial.
  The lost trial of the 9 of 10 was lost at the grasp of a cube far from the
  robot: the hand stopped 27 mm beside the point the program sent it to. The
  cause was CaP-X's `goto_pose`, which asks its joint solver once per point;
  with that repaired in CaP-X itself the same kind of program stacked 10 of
  10 twice. See [RESULTS.md](RESULTS.md), sections "One rule added to CaP-X's
  prompt" and "The repair in CaP-X itself".
