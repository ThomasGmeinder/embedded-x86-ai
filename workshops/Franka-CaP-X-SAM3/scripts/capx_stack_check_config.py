#!/usr/bin/env python3
"""Writes a CaP-X settings file for cube stacking with a position check, from
CaP-X's own settings file. Nothing of CaP-X is edited or copied into this
workshop: the script reads CaP-X's file when a run starts and writes the
changed settings to a new file.

Why: in the run of 4 December 2026 the program writer never saw a picture; it
decided "finish" from a picture model's description, and Gemma 4 E4B described
a red cube that lay beside the green cube as "on top" in 13 of 15 answers
(RESEARCH.md, Finding 6). The position check replaces that verdict by a
measurement: every program ends by moving the arm out of the camera's view and
printing how far the red cube's center is above the green cube's center, how
far apart the two are horizontally, as SAM 3 and the depth camera see them
(CaP-X's get_object_pose), and the verdict STACKED or NOT STACKED.

The settings files it can write (the first word of the command):

- measure: CaP-X's own reference program (ORACLE_CODE in its task file) with
  the check lines added at its end, run without any model. The settings have
  no multi_turn_prompt and no picture comparison, so CaP-X asks no model
  anything. The run shows what the check prints for a stacked cube.
- measure-beside: the same program, changed in one place: it sets the red cube
  down on the table next to the green cube. The run shows what the check
  prints for the case the picture models got wrong.
- measure-truth: the reference program of "measure", unchanged, with one line
  truth("<step>") added after eight of its steps and after the check. Each
  prints where the simulator itself has the two cubes and the gripper, how
  far the gripper is open, the simulator's "task completed", and where
  CaP-X's observation has the cubes at that moment. Set beside what CaP-X
  prints for SAM 3 and the grasp, the run shows at which step a trial is lost
  (scripts/capx_truth_report.py reads the run's log).
- measure-sam3: the reference program with a record written at four moments
  (the program's start with the picture CaP-X has then, the start again after
  the picture was renewed, the red cube lifted in the hand, the end). Each
  record holds the picture and the depth picture CaP-X gives to SAM 3, the
  masks of three SAM 3 calls on that same picture, CaP-X's own answer of
  get_object_pose for it, and where the simulator has both cubes. With them
  scripts/capx_sam3_probe_report.py says what SAM 3's mask holds besides the
  cube and how much of the position error is the mask's and how much is the
  box CaP-X fits around the masked points. It is a diagnosis, not a trial to
  count: renewing the picture changes what the program sees afterwards.
- measure-truth-base-box: the program of measure-truth with one change. The
  name get_object_pose is pointed, inside the program, at a function of this
  workshop. It does what CaP-X's get_object_pose does up to the points that
  are left after the outlying ones are dropped (the same observation, the
  same SAM 3 call, the mask with the highest score, CaP-X's own point
  function, the same dropping). Then, in place of the box open3d fits, it
  takes the box along the axes of the robot's base around those points: its
  center is the cube's position and its three sides are the extent, the
  third one the vertical. Why: on the records of 6 December 2026 the fitted
  box's center lay 7 to 17 mm from the cube's center and changed with the
  points' last digits, and this box lay within 1.5 mm in each direction and
  did not change (RESULTS.md, "Why CaP-X's cube position is off"). The
  reference program uses the cube position only for where and how high the
  red cube is set down; the grasp still comes from CaP-X's grasp planner.
  The check lines at the program's end measure with the same function.
- measure-truth-top-grasp: the program of measure-truth-base-box with one
  more change. The one line that asks CaP-X's grasp planner,
  pick_pos, pick_quat = sample_grasp_pose("red cube"), is replaced by a call
  of this workshop's top_grasp_pose. That function renews the camera picture
  (the one CaP-X has at the program's start is from before the cubes settled
  and shows them 12 mm too high), asks SAM 3 once, and returns the center of
  the box along the base's axes as the grasp point and "straight down" as the
  gripper's direction, turned about the vertical so that the fingers close on
  two opposite faces of the cube. Why: 9 of the 14 failed trials of 6
  December 2026 were lost at the grasp (RESULTS.md, "The reference program
  with the cube position taken without the box fit"). Every other line of
  the reference program is unchanged.
- position-check: CaP-X's settings for several turns with picture comparison
  (franka_robosuite_cube_stack_multiturn_vdm.yaml), with two additions to its
  texts: the first prompt tells the writer to begin every program with the
  numpy import and to end it with the check lines, and the prompt after each
  turn tells it to answer FINISH only when the last check line's verdict is
  STACKED.
- position-check-rules: the same as position-check, and the first prompt also
  holds three rules for moving the cube (MOTION_RULES below). position-check
  itself holds no such rules, so that the two can be compared. (The runs of
  the morning of 5 December 2026 were made before the sentence on the first
  line was added to both.)
- gpt-oss-fixes: CaP-X's settings for one program per trial
  (franka_robosuite_cube_stack.yaml; this kind is written from that file, not
  from the one for several turns), with three fixes.
  Two are in the functions: the program a language model writes gets the
  cube position and the grasp of measure-truth-top-grasp under CaP-X's own
  function names. For that the interface is FrankaControlApiWithFixes in
  place of FrankaControlApi, and the environment class is named through this
  workshop's module capx_franka_api_with_fixes.py, which registers that
  interface when CaP-X loads it. The class is CaP-X's own, and what the
  writer reads about the functions is CaP-X's word for word (see that
  module).
  The third is in the prompt: the settings' prompt is the prompt of CaP-X's
  task file with one rule added as the last of its "Key rules"
  (RETRACT_RULE below): after releasing the cube, move the gripper straight
  up before any other motion. CaP-X's reference program does that step and
  its prompt has a rule for every other step of that program, but none for
  this one; the written programs went to the home pose from the placing
  height and the hand took the cube along. No other text is added: no
  position check, no other rule. CaP-X's functions do what they did.
  After each of CaP-X's other four functions (goto_pose, open_gripper,
  close_gripper, home_pose) the module prints two lines: how far the arm's
  joints are from where CaP-X sent them, and the truth line of measure-truth
  (scripts/capx_call_report.py reads the run's log). After goto_pose it
  prints before them, for each point CaP-X asked its inverse-kinematics
  solver for, where the arm stood at the first question (STAND_MARK below)
  and where the joint values CaP-X got put the hand, beside the point asked
  for (IK_MARK below).
- demo-red-on-green and demo-green-on-red: the settings of gpt-oss-fixes for
  the live demo (notebooks/cube_stacking.ipynb), one kind per order of the
  two cubes. Two values differ from gpt-oss-fixes. The simulation is this
  workshop's subclass of CaP-X's cube simulation (DEMO_SCENE below,
  capx_demo_scene.py): it shows a layout before the command, hands out the
  newest camera frame, answers the success check for the order asked and
  starts no 3D viewer. The task class is one of the two in
  capx_demo_tasks.py, which tells that simulation its order. For red on
  green the prompt is the one of gpt-oss-fixes, character for character. For
  green on red it is the same prompt with the two colour words exchanged
  (colours_exchanged below), and the task's reference program is CaP-X's
  with the same exchange.

The last word solver-patch (only for gpt-oss-fixes, measure-truth-top-grasp
and the two demo kinds) changes nothing in the settings but the name of the
results folder. A run started with it applies this workshop's one change to
CaP-X itself inside its container, see SOLVER_PATCH below.

Usage:
  capx_stack_check_config.py <measure|measure-beside|measure-truth|measure-sam3|measure-truth-base-box|measure-truth-top-grasp|position-check|position-check-rules|gpt-oss-fixes|demo-red-on-green|demo-green-on-red> <CaP-X settings file> <CaP-X task file> <new settings file> [solver-patch]
  capx_stack_check_config.py results-name <measure|measure-beside|measure-truth|measure-sam3|measure-truth-base-box|measure-truth-top-grasp|position-check|position-check-rules|gpt-oss-fixes|demo-red-on-green|demo-green-on-red> [solver-patch]
      prints the name of the results folder the settings of that kind name
"""

from __future__ import annotations

import ast
import copy
import re
import sys

import yaml

# The two limits of the verdict, in meters. Measured on 4 December 2026 with
# the two measuring runs (16 trials; runs/capx-position-measure-20261204-222147,
# -222302 and runs/capx-position-measure-beside-20261204-222656):
#   6 trials CaP-X counted as stacked:      height +0.040 to +0.052, distance 0.008 to 0.026
#   10 trials CaP-X counted as not stacked: height -0.009 to -0.002, distance 0.060 to 0.223
# Each limit lies about in the middle of the gap between the two groups.
# Checked afterwards on 15 further trials (runs/capx-position-measure-20261204-223325
# and runs/capx-position-measure-beside-20261204-223712): the verdict was the
# same as CaP-X's "task completed" in all 15 (9 stacked, 6 not stacked).
# Not measured: a red cube that the gripper still holds above the green cube.
HEIGHT_AT_LEAST_M = 0.02
DISTANCE_AT_MOST_M = 0.04

# The lines every program ends with. They hold no braces (CaP-X fills its
# multi-turn text with str.format) and no "${" (CaP-X's loader resolves that).
CHECK_MARK = "STACK CHECK:"
CHECK_LINES = f"""\
import numpy as np
home_pose()
check_red_pos, _, _ = get_object_pose("red cube")
check_green_pos, _, _ = get_object_pose("green cube")
check_height = round(float(check_red_pos[2] - check_green_pos[2]), 3)
check_distance = round(float(np.linalg.norm(check_red_pos[:2] - check_green_pos[:2])), 3)
print("STACK CHECK: the red cube center is", check_height, "m above the green cube center; horizontal distance", check_distance, "m; verdict:", "STACKED" if check_height >= {HEIGHT_AT_LEAST_M} and check_distance <= {DISTANCE_AT_MOST_M} else "NOT STACKED")
"""

# What position-check adds to CaP-X's first prompt, before the check lines.
# Its first sentence is there because the check lines import numpy at the
# program's end: in the runs of 5 December 2026 without that sentence, 4 of 11
# first programs used np before that import and stopped with "name 'np' is not
# defined", each with the gripper closed on the cube (RESULTS.md, "The runs
# with the position check, program by program").
# The check lines keep their own import, so that a program without the first
# line that uses no numpy of its own still runs to the check.
FIRST_LINE = "import numpy as np"
FIRST_PROMPT_ADDITION = f"""\
First line: every program you write must begin with the line {FIRST_LINE} as its very first line, before any other code. The import in the position check lines below comes too late for the code above it.
Position check: every program you write must end with exactly the following lines, unchanged, as its last lines. They move the arm out of the camera's view, measure where both cubes are, and print one line that starts with STACK CHECK: and ends with the verdict STACKED or NOT STACKED.
"""

# What position-check-rules adds to CaP-X's first prompt, before the position
# check. The three rules are the three things CaP-X's reference program
# (ORACLE_CODE) does and the writer's programs in the failed trial 2 of 5
# December 2026 did not do (RESULTS.md, "The runs with the position check,
# program by program"): there the hand turned by
# 63 and 46 degrees with the cube in it, the cube was never lifted, and the
# arm left for its home pose from the placing height. The first rule begins
# with CaP-X's own sentence, from the "Key rules" of the prompt in its task file
# (capx/envs/tasks/franka/franka_pick_place.py); the settings file used here
# does not hold those rules. The second rule also names (0, 0, 1, 0), because
# the text of get_object_pose that the writer reads offers that orientation
# for placing and the writer took it in every program of that trial.
# The text holds no braces and no "${" (see CHECK_LINES).
MOTION_RULES = """\
Rules for moving the cube:
- After grasping, lift the cube to a safe height (at least +0.2m in Z) before moving laterally to the placement location: call goto_pose with the grasp position raised by 0.2 in Z and the grasp quaternion.
- Place with the grasp's orientation: pass the quaternion that sample_grasp_pose returned to the goto_pose call that places the cube. Do not use (0, 0, 1, 0) or the quaternion from get_object_pose there; the hand would turn with the cube in it and set the cube down tilted.
- After open_gripper(), move the gripper straight up before anything else: call goto_pose with the placement position raised by 0.1 in Z and the same quaternion. Otherwise the gripper pushes the cubes when the arm leaves.
"""

# What gpt-oss-fixes adds to the prompt of CaP-X's task file
# (capx/envs/tasks/franka/franka_pick_place.py, CaP-X commit 53e9966): one
# rule, as the last of that prompt's "Key rules".
#
# Why this rule and why there. CaP-X's reference program for the task
# (ORACLE_CODE in the same file, lines 17-48) ends, after open_gripper(), with
# "# Retract after placing": post_place_pos[2] += 0.1 and a goto_pose to that
# point (lines 44-47). It never goes to the home pose. The prompt's six "Key
# rules" (lines 8-13) say what that program does at every other step: the
# extent, the grasp quaternion for placing, z_approach=0.1, the lift by 0.2 m
# after the grasp, the stacking height, no drop. None says what to do after
# the release, and the writer does not see the reference program. CaP-X
# offers the writer home_pose, described as "Move the robot to a safe home
# pose." (capx/integrations/franka/control.py:96-100 and :503-526), and all
# 32 programs GPT-OSS-20B wrote with it offered end with it, 23 of them
# straight from the release; in the ten trials of 6 December 2026, six of the
# seven programs that did so with the cube well placed took the cube off the
# green cube (RESULTS.md, "What the hand and the cube do at each move").
#
# The place for such a rule is the task prompt: CaP-X calls the class's
# prompt "the single source of truth for the default task prompt" and lets a
# settings file's prompt override it (capx/envs/tasks/base.py:106-110), as 127
# of its own 171 settings files do, and its guide for new tasks names "Key
# rules" as where the constraints for the model go
# (docs/adding-environments.md:68-70). In CaP-X itself the fix is this one
# line in the task file; this workshop edits nothing of CaP-X, so the
# settings file carries CaP-X's prompt with the line added. The same line as
# a change to CaP-X's task file is issues/capx-task-prompt-retract-after-
# release.patch; tests/test_capx_prompt_patch.py fails when the two differ.
#
# The wording follows CaP-X's rule for the lift ("After grasping, lift the
# cube to a safe height (at least +0.2m in Z) before moving laterally to the
# placement location."). It names no function, because the same task prompt
# also serves the settings that offer no home_pose (control_privileged.py:53).
# The height is the reference program's; prompt_with_retract_rule refuses a
# reference program that no longer holds that line, so the two cannot drift
# apart unseen.
# (position-check-rules holds an earlier wording of the same step in
# MOTION_RULES, for the settings for several turns, whose prompt has no "Key
# rules". It is left as it was measured on 5 December 2026.)
# The rule holds no braces and no "${" (see CHECK_LINES).
KEY_RULES_LINE = "Key rules:"
RETRACT_M = 0.1
ORACLE_RETRACT_LINE = f"post_place_pos[2] += {RETRACT_M}"
RETRACT_RULE = (f"- After releasing the cube, retract the gripper straight up (at least +{RETRACT_M}m in Z) "
                "before any other motion.")

# What position-check adds to CaP-X's prompt after each turn.
TURN_PROMPT_ADDITION = """\
Rule for this task: a description of pictures cannot tell reliably whether the red cube is on the green cube, so decide only from the measurement. Look at the last line of the console stdout above that starts with STACK CHECK:
- If its verdict is STACKED, the task is complete: respond with FINISH.
- If its verdict is NOT STACKED, or there is no such line, the task is not complete, whatever a description says: respond with REGENERATE and, in a fenced code block as described above, a new program that picks the red cube up again from where it is now and places it on the green cube. The new program must again end with the position check lines.
"""

# The line of CaP-X's reference program that sets the height at which the red
# cube is let go, and what measure-beside puts in its place: a spot on the
# table next to the green cube, let go 1 cm above the table. The spot is half
# of each cube's measured extent plus 1 cm to the side; the run of 4 December
# 2026 left the two centers 0.060 to 0.095 m apart in four of its five trials
# and 0.163 m apart in the fifth.
ORACLE_HEIGHT_LINE = "place_pos[2] = green_pos[2] + green_ext[2]/2 + red_ext[2]/2"
BESIDE_LINES = (
    "place_pos[1] += green_ext[1]/2 + red_ext[1]/2 + 0.01\n"
    "place_pos[2] = green_pos[2] - green_ext[2]/2 + red_ext[2]/2 + 0.01"
)

# What measure-truth adds. CaP-X gives every program the simulator object as
# the name env and runs the program with one dictionary for all its names, so
# a function defined in the program sees env (capx/envs/tasks/base.py:153-174
# and :187-205).
#
# The helper reads the simulator's state itself (env.robosuite_env.sim.data),
# not CaP-X's observation. The observation is not the present state: robosuite
# hands back values it stored at its last reset() or step()
# (robosuite/environments/base.py:300-304, :392-428, :467), CaP-X lets the
# cubes fall the 1 cm they are placed above the table with 50 raw simulator
# steps that refresh nothing (capx/envs/simulators/robosuite_cubes.py:112 and
# :133-136), and CaP-X refreshes the hand's pose only when the gripper opens or
# closes, not when the arm moves (robosuite_base.py:140-150 against :174-208).
# The first run of this kind, which read the observation
# (runs/capx-position-measure-truth-20261205-232512), showed both: the same
# hand position before and after a move, and both cubes 11 mm higher before
# the arm's first move than after it.
#
# What a truth line holds, all in the frame of the robot's base, in which
# CaP-X's get_object_pose and sample_grasp_pose also answer (control.py:257-264
# and :396-400 use the camera's pose relative to the base; the base body is
# "fixed_mount0_base", robosuite_base.py:80):
# - red, green: the centers of robosuite's cubeA and cubeB, the same numbers
#   robosuite's own success check reads (robosuite/environments/manipulation/
#   stack.py:284-285 and :410-411);
# - gripper: the place of the body "gripper0_right_eef" (robosuite_base.py:81);
#   axis: the direction of that body's own z axis, the direction the gripper
#   points in;
# - opening: the first finger joint's position divided by 0.04 m, as CaP-X
#   computes the gripper's opening (robosuite/robots/robot.py:472-473,
#   robosuite_base.py:79 and :312), 1 for open;
# - completed: env.task_completed(), which is robosuite's success check and
#   what CaP-X reports as "task completed" (robosuite_cubes.py:195-197);
# - stored red, stored green: the cube centers as CaP-X's observation holds
#   them at that moment (robosuite_cubes.py:156-219), to show how far what
#   CaP-X sees is behind the simulator.
# The helper holds no braces and no "${" (see CHECK_LINES).
TRUTH_MARK = "TRUTH"
TRUTH_HELPER = """\
def truth(stage):
    import numpy as truth_np
    def truth_turn(q):
        w, x, y, z = q
        return truth_np.array([[1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
                               [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
                               [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]])
    truth_rs = env.robosuite_env
    truth_data = truth_rs.sim.data
    truth_base_turn = truth_turn(truth_data.xquat[env.base_link_idx])
    def truth_in_base(p):
        return truth_base_turn.T @ (truth_np.array(p) - truth_data.xpos[env.base_link_idx])
    def truth_show(values):
        return [round(float(v), 4) for v in values]
    truth_axis = truth_base_turn.T @ truth_turn(truth_data.xquat[env.gripper_link_idx])[:, 2]
    truth_arm = truth_rs.robots[0]
    truth_finger = truth_data.qpos[truth_arm._ref_gripper_joint_pos_indexes[truth_arm.arms[0]][0]]
    truth_stored = env.get_observation()["cube_poses"]
    print("TRUTH", stage,
          "| red", *truth_show(truth_in_base(truth_data.body_xpos[truth_rs.cubeA_body_id])),
          "| green", *truth_show(truth_in_base(truth_data.body_xpos[truth_rs.cubeB_body_id])),
          "| gripper", *truth_show(truth_in_base(truth_data.xpos[env.gripper_link_idx])),
          "| axis", *truth_show(truth_axis),
          "| opening", round(float(truth_finger) / env.gripper_metric_length, 3),
          "| completed", int(bool(env.task_completed())),
          "| stored red", *truth_show(truth_stored["primary"][:3]),
          "| stored green", *truth_show(truth_stored["secondary"][:3]))
"""
# The one line of CaP-X's reference program that asks its grasp planner.
ORACLE_GRASP_LINE = 'pick_pos, pick_quat = sample_grasp_pose("red cube")'
# The lines of CaP-X's reference program after which a truth line is printed,
# in the program's order, and the name of the step each one ends.
TRUTH_STAGES = (
    (ORACLE_GRASP_LINE, "grasp-chosen"),
    ("goto_pose(pick_pos, pick_quat, z_approach=0.1)", "at-grasp"),
    ("close_gripper()", "closed"),
    ("goto_pose(post_pick_pos, pick_quat)", "lifted"),
    ('green_pos, _, _ = get_object_pose("green cube", return_bbox_extent=False)', "green-again"),
    ("goto_pose(place_pos, pick_quat, z_approach=0.1)", "at-place"),
    ("open_gripper()", "opened"),
    ("goto_pose(post_place_pos, place_quat)", "moved-up"),
)
# The step that follows the check lines (the arm is at its home pose then).
TRUTH_END_STAGE = "end"

# What measure-sam3 adds: a function that writes one record file.
#
# CaP-X's get_object_pose takes the picture from env.get_observation(), asks
# SAM 3 with the object's name, keeps the mask with the highest score, takes
# the depth picture's points under that mask and returns the center, the
# orientation and the sides of the box open3d fits around them
# (capx/integrations/franka/control.py:156-182 and :239-277). The record holds
# the inputs of exactly that: the same observation (no simulator step lies
# between the helper's calls, so every call sees the same picture), three
# answers of the same SAM 3 client (the API object's sam3_seg_fn, reached
# through the bound function get_object_pose), and then CaP-X's own
# get_object_pose answer for the same picture.
#
# The simulator's side is read from its own state (see TRUTH_HELPER): the two
# cubes' and the base's place and orientation in the world, the cubes' half
# side (robosuite's Stack keeps it as cube_A_length and cube_B_length and
# builds the cubes from it, stack.py:179-183 and :361-372), and the table's
# height (table_offset, stack.py:187). The cube poses CaP-X's observation
# holds are recorded too ("stored"): robosuite renews the picture and those
# poses together, so the stored position is where the cube was when the
# picture was taken. The stored orientation is not usable: robosuite stores a
# cube's quaternion as x, y, z, w (stack.py:449-450 and :457-458) and CaP-X
# reads it as w, x, y, z (capx/envs/simulators/robosuite_cubes.py:165-169).
# The report therefore takes the stored position with the simulator's
# orientation.
#
# The folder for the records comes from the environment variable the
# container script sets; without it the program stops.
# The helper holds no braces and no "${" (see CHECK_LINES).
SAM3_PROBE_MARK = "SAM3PROBE"
SAM3_PROBE_FOLDER_VARIABLE = "SAM3_PROBE_DIR"
SAM3_PROBE_FILE_START = "sam3-probe-"
SAM3_PROBE_REPEATS = 3
SAM3_PROBE_HELPER = """\
def sam3_probe(stage, names):
    import os as probe_os
    import time as probe_time
    import numpy as probe_np
    probe_rs = env.robosuite_env
    probe_data = probe_rs.sim.data
    probe_obs = env.get_observation()
    probe_camera = probe_obs["robot0_robotview"]
    probe_rgb = probe_camera["images"]["rgb"]
    probe_record = dict(
        stage=stage,
        names=probe_np.array([probe_name.split()[0] for probe_name in names]),
        rgb=probe_np.array(probe_rgb),
        depth=probe_np.array(probe_camera["images"]["depth"][:, :, 0]),
        intrinsics=probe_np.array(probe_camera["intrinsics"]),
        camera_pose=probe_np.array(probe_camera["pose"]),
        base_pos=probe_np.array(probe_data.xpos[env.base_link_idx]),
        base_quat=probe_np.array(probe_data.xquat[env.base_link_idx]),
        table_height=float(probe_rs.table_offset[2]),
        red_pos=probe_np.array(probe_data.body_xpos[probe_rs.cubeA_body_id]),
        red_quat=probe_np.array(probe_data.body_xquat[probe_rs.cubeA_body_id]),
        red_half=float(probe_rs.cube_A_length),
        red_stored=probe_np.array(probe_obs["cube_poses"]["primary"]),
        green_pos=probe_np.array(probe_data.body_xpos[probe_rs.cubeB_body_id]),
        green_quat=probe_np.array(probe_data.body_xquat[probe_rs.cubeB_body_id]),
        green_half=float(probe_rs.cube_B_length),
        green_stored=probe_np.array(probe_obs["cube_poses"]["secondary"]))
    probe_segment = get_object_pose.__self__.sam3_seg_fn
    for probe_name in names:
        probe_tag = probe_name.split()[0]
        probe_masks, probe_scores, probe_counts, probe_seconds = [], [], [], []
        for probe_repeat in range(3):
            probe_start = probe_time.time()
            probe_results = probe_segment(probe_rgb, text_prompt=probe_name)
            probe_seconds.append(probe_time.time() - probe_start)
            probe_all = [float(probe_result["score"]) for probe_result in probe_results]
            probe_masks.append(probe_results[int(probe_np.argmax(probe_all))]["mask"])
            probe_scores.append((sorted(probe_all, reverse=True) + [0.0] * 5)[:5])
            probe_counts.append(len(probe_all))
        probe_pos, probe_quat, probe_extent = get_object_pose(probe_name, return_bbox_extent=True)
        probe_record.update([
            (probe_tag + "_masks", probe_np.array(probe_masks)),
            (probe_tag + "_scores", probe_np.array(probe_scores)),
            (probe_tag + "_counts", probe_np.array(probe_counts)),
            (probe_tag + "_seconds", probe_np.array(probe_seconds)),
            (probe_tag + "_capx_pos", probe_np.array(probe_pos)),
            (probe_tag + "_capx_quat", probe_np.array(probe_quat)),
            (probe_tag + "_capx_extent", probe_np.array(probe_extent))])
    probe_path = probe_os.path.join(probe_os.environ["SAM3_PROBE_DIR"],
                                    "sam3-probe-" + probe_time.strftime("%H%M%S") + "-" + stage + ".npz")
    probe_np.savez_compressed(probe_path, **probe_record)
    print("SAM3PROBE", stage, "saved", probe_path)
"""
SAM3_PROBE_BOTH = '("red cube", "green cube")'
# Renews what robosuite stored, the picture included, without a simulator step
# (robosuite/environments/base.py:378-390).
SAM3_PROBE_RENEW = "env.robosuite_env._update_observables(force=True)"
# The line of the reference program after which the red cube is lifted in the
# hand; CaP-X's program measures the green cube next.
SAM3_PROBE_IN_HAND_ANCHOR = "goto_pose(post_pick_pos, pick_quat)"
SAM3_PROBE_STAGES = ("start-stored", "start-fresh", "red-in-hand", "end")

# CaP-X's settings for dropping outlying points (capx/integrations/franka/
# control.py:246). The helper below and capx_sam3_probe_report.py both take
# them from here.
OUTLIER_NEIGHBORS, OUTLIER_RATIO = 20, 2.0

# What measure-truth-base-box adds: four functions and two lines that point
# the name get_object_pose at the last function for the rest of the program.
# (The work is split into four so that top_grasp_pose below takes the mask and
# the points from the same two functions; each step exists once.)
# CaP-X binds its own functions into the program's names again before every
# program it runs (capx/envs/tasks/base.py:159-162 and :201-204), so the
# change does not outlast the program.
#
# base_box_object_pose follows CaP-X's get_object_pose line by line up to the
# points left after the dropping (control.py:156-164, :172, :176-182, :198 and
# :239-246): the observation of the API object's own env, the first picture
# CaP-X's obs_get_rgb finds, the same SAM 3 client, the mask with the highest
# score, the points of CaP-X's depth_color_to_pointcloud picked with CaP-X's
# index, and open3d's remove_statistical_outlier with CaP-X's two numbers.
# Then it differs: the points are moved into the frame of the robot's base
# with the camera's pose (x, y, z and the quaternion w, x, y, z, as CaP-X
# reads it in control.py:257-260), and the box is the smallest one along that
# frame's axes. It returns the box's center, the quaternion of "not turned"
# (the reference program does not use it) and the box's sides, and prints
# them in the form of CaP-X's lines (control.py:271-275), so that
# capx_truth_report.py reads them; its own line before them says which mask
# and how many points they come from.
# The helper holds no braces and no "${" (see CHECK_LINES).
BASE_BOX_MARK = "BASEBOX"
BASE_BOX_HELPER = f"""\
def base_points_of_mask(box_camera, box_rgb, box_mask):
    import numpy as box_np
    import open3d as box_o3d
    from capx.utils.depth_utils import depth_color_to_pointcloud as box_pointcloud
    box_depth = box_camera["images"]["depth"][:, :, 0]
    box_chosen = box_np.where(box_np.asarray(box_mask).flatten()[~box_np.isnan(box_depth).flatten()].astype(bool))
    box_points, _ = box_pointcloud(box_depth, box_rgb, box_camera["intrinsics"])
    box_cloud = box_o3d.geometry.PointCloud()
    box_cloud.points = box_o3d.utility.Vector3dVector(box_points[box_chosen])
    box_cloud, _ = box_cloud.remove_statistical_outlier(nb_neighbors={OUTLIER_NEIGHBORS}, std_ratio={OUTLIER_RATIO})
    box_kept = box_np.asarray(box_cloud.points)
    box_w, box_x, box_y, box_z = [float(box_v) for box_v in box_camera["pose"][3:]]
    box_turn = box_np.array([[1 - 2*(box_y*box_y + box_z*box_z), 2*(box_x*box_y - box_w*box_z), 2*(box_x*box_z + box_w*box_y)],
                             [2*(box_x*box_y + box_w*box_z), 1 - 2*(box_x*box_x + box_z*box_z), 2*(box_y*box_z - box_w*box_x)],
                             [2*(box_x*box_z - box_w*box_y), 2*(box_y*box_z + box_w*box_x), 1 - 2*(box_x*box_x + box_y*box_y)]])
    return box_kept @ box_turn.T + box_np.asarray(box_camera["pose"][:3], dtype=float), len(box_chosen[0])


def base_box_of_mask(box_camera, box_rgb, box_mask):
    box_in_base, box_all = base_points_of_mask(box_camera, box_rgb, box_mask)
    box_low, box_high = box_in_base.min(axis=0), box_in_base.max(axis=0)
    return (box_low + box_high) / 2, box_high - box_low, len(box_in_base), box_all


def base_box_best_mask(object_name):
    import numpy as box_np
    from capx.utils.camera_utils import obs_get_rgb as box_obs_get_rgb
    box_api = capx_get_object_pose.__self__
    box_obs = box_api._env.get_observation()
    box_rgb = list(box_obs_get_rgb(box_obs).values())[0]
    box_results = box_api.sam3_seg_fn(box_rgb, text_prompt=object_name)
    if len(box_results) == 0:
        raise ValueError("No sam3 detections")
    box_scores = [float(box_result["score"]) for box_result in box_results]
    return box_obs["robot0_robotview"], box_rgb, box_results[int(box_np.argmax(box_scores))]["mask"], box_scores


def base_box_object_pose(object_name, return_bbox_extent=False):
    import numpy as box_np
    box_camera, box_rgb, box_mask, box_scores = base_box_best_mask(object_name)
    box_center, box_sides, box_kept, box_all = base_box_of_mask(box_camera, box_rgb, box_mask)
    box_quat = box_np.array([1.0, 0.0, 0.0, 0.0])
    print("{BASE_BOX_MARK}", object_name, "| best score", round(max(box_scores), 3), "of", len(box_scores), "masks |",
          box_kept, "of", box_all, "points kept")
    print("Object position for " + object_name + ": " + str(box_center))
    print("Object quaternion wxyz for " + object_name + ": " + str(box_quat))
    if return_bbox_extent:
        print("Object extent for " + object_name + ": " + str(box_sides))
        return box_center, box_quat, box_sides
    return box_center, box_quat, None


capx_get_object_pose = get_object_pose
get_object_pose = base_box_object_pose
"""

# What measure-truth-top-grasp adds to the program of measure-truth-base-box:
# one function, and its call in place of the line ORACLE_GRASP_LINE.
#
# What the function returns goes to CaP-X's goto_pose as the reference
# program's pick_pos and pick_quat. Read in CaP-X and robosuite for it:
# - goto_pose moves the link "panda_hand" (capx/serving/
#   launch_pyroki_server.py:269-271 and :383) to the orientation it is given
#   and puts it 0.107 m behind the position it is given, along the hand's own
#   z axis (capx/integrations/franka/control.py:56 and :433-440). The
#   quaternion (0, 0, 1, 0) is "gripper straight down" (control.py:143; the
#   reference program's place_quat).
# - The fingers slide along the hand's own y axis: robosuite mounts the
#   gripper on the hand turned a quarter about z, and the two finger bodies
#   are turned a quarter back and slide along their own y
#   (robosuite/models/assets/grippers/panda_gripper.xml:14, :28-30 and
#   :38-40). So with the quaternion of "straight down, then turned by the
#   angle a about the vertical", (0, -sin(a/2), cos(a/2), 0), the fingers
#   close along the direction (-sin a, cos a) of the base. The run checks
#   this: the truth line after closing shows the first finger at 0.5 when the
#   fingers hold the 40 mm cube face to face, and at 0.7 when they hold it by
#   two edges.
# - The picture CaP-X has when a program starts is from before the cubes
#   settled: its reset() lets them fall the 1 cm with 50 raw simulator steps
#   that renew nothing (capx/envs/simulators/robosuite_cubes.py:112 and
#   :133-136). The grasp height comes from this picture, so the function
#   renews it first (SAM3_PROBE_RENEW above; no simulator step).
#
# The function takes the mask and the points from the two functions of
# BASE_BOX_HELPER, so the grasp point is the same box center that
# get_object_pose returns in this kind of run. For the turn it looks at the
# points from above and takes, of the rectangles turned by 0 to 89 degrees
# against the base's axes, the one with the smallest area: for the cube that
# is the one along its faces (a 40 mm square has 1600 mm2 along its faces and
# 3200 mm2 at 45 degrees to them). A turn above 45 degrees is taken as the
# same faces reached with a turn of 90 degrees less, so the hand turns by at
# most 45 degrees. It prints its own line and then the grasp in the form of
# CaP-X's two lines (control.py:411-414), which capx_truth_report.py reads.
# The helper holds no braces and no "${" (see CHECK_LINES).
TOP_GRASP_MARK = "TOPGRASP"
TOP_GRASP_LINE = 'pick_pos, pick_quat = top_grasp_pose("red cube")'
TOP_GRASP_HELPER = f"""\
def top_grasp_pose(object_name):
    import numpy as grasp_np
    {SAM3_PROBE_RENEW}
    grasp_camera, grasp_rgb, grasp_mask, _ = base_box_best_mask(object_name)
    grasp_center, _, _, _ = base_box_of_mask(grasp_camera, grasp_rgb, grasp_mask)
    grasp_points, _ = base_points_of_mask(grasp_camera, grasp_rgb, grasp_mask)
    grasp_spans = []
    for grasp_degree in range(90):
        grasp_angle = grasp_np.radians(grasp_degree)
        grasp_axes = grasp_np.array([[grasp_np.cos(grasp_angle), 0.0 - grasp_np.sin(grasp_angle)],
                                     [grasp_np.sin(grasp_angle), grasp_np.cos(grasp_angle)]])
        grasp_along = grasp_points[:, :2] @ grasp_axes
        grasp_spans.append(grasp_along.max(axis=0) - grasp_along.min(axis=0))
    grasp_degree = int(grasp_np.argmin([grasp_span[0] * grasp_span[1] for grasp_span in grasp_spans]))
    grasp_footprint = grasp_spans[grasp_degree]
    if grasp_degree > 45:
        grasp_degree -= 90
    grasp_half = grasp_np.radians(grasp_degree) / 2
    grasp_quat = grasp_np.array([0.0, 0.0 - grasp_np.sin(grasp_half), grasp_np.cos(grasp_half), 0.0])
    print("{TOP_GRASP_MARK}", object_name, "| picture renewed | hand turned", grasp_degree,
          "degrees about the vertical | cube seen from above", round(1000 * float(grasp_footprint[0])), "x",
          round(1000 * float(grasp_footprint[1])), "mm")
    print("Grasp sample position for " + object_name + ": " + str(grasp_center))
    print("Grasp sample quaternion wxyz for " + object_name + ": " + str(grasp_quat))
    return grasp_center, grasp_quat


"""

RESULTS_NAME = {
    "measure": "franka_cube_stack_position_measure",
    "measure-beside": "franka_cube_stack_position_measure_beside",
    "measure-truth": "franka_cube_stack_position_measure_truth",
    "measure-sam3": "franka_cube_stack_position_measure_sam3",
    "measure-truth-base-box": "franka_cube_stack_position_measure_truth_base_box",
    "measure-truth-top-grasp": "franka_cube_stack_position_measure_truth_top_grasp",
    "position-check": "franka_cube_stack_position_check",
    "position-check-rules": "franka_cube_stack_position_check_rules",
    "gpt-oss-fixes": "franka_cube_stack_gpt_oss_fixes",
    "demo-red-on-green": "franka_cube_stack_demo_red_on_green",
    "demo-green-on-red": "franka_cube_stack_demo_green_on_red",
}
# The kinds whose settings ask a program writer turn by turn, with the
# position check added to CaP-X's texts.
WRITER_KINDS = ("position-check", "position-check-rules")
# The kind whose settings ask a program writer once per trial, give its
# program the two fixes under CaP-X's own function names and give the writer
# CaP-X's prompt with RETRACT_RULE. What it changes in CaP-X's settings: the
# two values below, each checked to be CaP-X's before it is replaced, and the
# prompt, which CaP-X's settings for one program per trial leave to the task
# file. The module registers the interface when CaP-X loads it to find the
# class; it is the one place that says what the interface does.
LOCAL_WRITER_KIND = "gpt-oss-fixes"
CAPX_STACK_ENV = "capx.envs.tasks.franka.franka_pick_place.FrankaPickPlaceCodeEnv"
CAPX_STACK_API = "FrankaControlApi"
FIXES_MODULE = "capx_franka_api_with_fixes"
FIXES_API = "FrankaControlApiWithFixes"
# The first word of the line that module prints after each of CaP-X's four
# motion functions, before the truth line: the point the hand was sent to (for
# goto_pose), how far each arm joint is from where CaP-X sent it, and the
# limit below which CaP-X stops moving. capx_call_report.py reads it.
ARM_MARK = "ARM"
# The first word of the line that module prints, before the ARM line of a
# goto_pose, for each time CaP-X's goto_pose asked its inverse-kinematics
# solver: the point asked for, the joint values CaP-X was given as the
# previous solution and the ones it got, where those put the hand, and the
# same for two more answers asked for comparison only (see the module).
IK_MARK = "IK"
# The first word of the line that module prints before the IK line of each
# point goto_pose asks its solver for: the arm's seven joints as the
# simulator has them at CaP-X's first question for that point, and where they
# put the hand. For a call's first point that is where the arm stood before
# the call; for the point itself after a point above, it is where the first
# of the call's two motions stopped. capx_call_report.py reads it.
STAND_MARK = "STAND"
# The kinds whose program prints truth lines; one more follows the check lines.
TRUTH_KINDS = ("measure-truth", "measure-truth-base-box", "measure-truth-top-grasp")
# The one change to CaP-X itself that a run can be made with: goto_pose gives
# its solver the joints the arm holds when it has no previous answer, and asks
# its solver again until the answer no longer changes, with CaP-X's own
# function for that (issues/capx-goto-pose-repeat-solver.patch). The run
# applies that file to CaP-X inside its container
# (capx_solver_patch_in_ryzers.sh); Ryzers removes the container after the
# run, so the image stays as built. Only for the two kinds whose programs get
# this workshop's cube position and grasp. Such a run's results go to a
# folder of their own, so that they are never mixed with the runs of CaP-X as
# built.
SOLVER_PATCH = "solver-patch"
SOLVER_PATCH_RESULTS_SUFFIX = "_solver_patch"

# The live demo's two kinds, one per order of the two cubes (see the text at
# the top). The words here are the one place for them: capx_demo_scene.py
# registers the simulation under DEMO_SCENE and knows the two orders,
# capx_demo_tasks.py holds the two task classes named here.
# CAPX_CUBES_SCENE is the name CaP-X registers its own cube simulation under
# (capx/envs/simulators/__init__.py:21) and its settings name as low_level;
# it is checked to be CaP-X's before it is replaced.
CAPX_CUBES_SCENE = "franka_robosuite_cubes_low_level"
DEMO_SCENE = "franka_demo_cubes_low_level"
DEMO_TASKS_MODULE = "capx_demo_tasks"
DEMO_ORDERS = ("red-on-green", "green-on-red")
# kind: (the order, the task class in capx_demo_tasks.py)
DEMO_KINDS = {
    "demo-red-on-green": (DEMO_ORDERS[0], "StackRedOnGreen"),
    "demo-green-on-red": (DEMO_ORDERS[1], "StackGreenOnRed"),
}
SOLVER_PATCH_KINDS = (LOCAL_WRITER_KIND, "measure-truth-top-grasp") + tuple(DEMO_KINDS)
# A colour word of the task's texts: "red" or "green" with no letter before
# or after it, so "red cube", "red_ext" and "green_center_z" hold one and
# "described" holds none.
COLOUR_WORD = re.compile(r"(?<![A-Za-z])(red|green)(?![A-Za-z])")


def results_name(kind: str, change: str | None = None) -> str:
    """The name of the results folder of a kind of run, without or with the
    change to CaP-X."""
    if change is None:
        return RESULTS_NAME[kind]
    if change != SOLVER_PATCH or kind not in SOLVER_PATCH_KINDS:
        raise ValueError(f"there is no change '{change}' for the kind {kind}; only {SOLVER_PATCH} for "
                         + " and ".join(SOLVER_PATCH_KINDS))
    return RESULTS_NAME[kind] + SOLVER_PATCH_RESULTS_SUFFIX


def text_assigned(task_file_text: str, name: str) -> str:
    """The text CaP-X's task file assigns to the name."""
    for node in ast.parse(task_file_text).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            value = ast.literal_eval(node.value)
            if isinstance(value, str) and value.strip():
                return value
    raise ValueError(f"the task file assigns no text to {name}")


def oracle_code_of(task_file_text: str) -> str:
    """CaP-X's reference program: the text its task file assigns to ORACLE_CODE."""
    return text_assigned(task_file_text, "ORACLE_CODE")


def task_prompt_of(task_file_text: str) -> str:
    """CaP-X's prompt for the task: the text its task file assigns to PROMPT,
    which the task's class takes as its prompt."""
    return text_assigned(task_file_text, "PROMPT")


def prompt_with_retract_rule(task_prompt: str, oracle_code: str) -> str:
    """CaP-X's task prompt with RETRACT_RULE added as the last of its "Key
    rules". No other character of the prompt changes. Refused when the
    reference program no longer retracts by the height the rule names, when
    the prompt has no "Key rules" to add to, or when it already holds the
    rule (then this addition is no longer needed)."""
    found = sum(line.strip() == ORACLE_RETRACT_LINE for line in oracle_code.split("\n"))
    if found != 1:
        raise ValueError(f"CaP-X's reference program holds the line '{ORACLE_RETRACT_LINE}' {found} times, not once; "
                         "the rule's height would no longer be the reference program's")
    lines = task_prompt.split("\n")
    if lines.count(KEY_RULES_LINE) != 1:
        raise ValueError(f"CaP-X's task prompt holds the line '{KEY_RULES_LINE}' {lines.count(KEY_RULES_LINE)} times, "
                         "not once; there is no one place for the rule")
    if RETRACT_RULE in lines:
        raise ValueError("CaP-X's task prompt already holds the rule; this workshop's addition is no longer needed")
    first = lines.index(KEY_RULES_LINE) + 1
    after = first
    while after < len(lines) and lines[after].startswith("- "):
        after += 1
    if after == first:
        raise ValueError(f"no rule follows the line '{KEY_RULES_LINE}' in CaP-X's task prompt")
    return "\n".join(lines[:after] + [RETRACT_RULE] + lines[after:])


def beside_code_of(oracle_code: str) -> str:
    """CaP-X's reference program, changed to set the red cube down beside the
    green cube."""
    if oracle_code.count(ORACLE_HEIGHT_LINE) != 1:
        raise ValueError("CaP-X's reference program no longer holds the one line that sets the placing height: "
                         + ORACLE_HEIGHT_LINE)
    return oracle_code.replace(ORACLE_HEIGHT_LINE, BESIDE_LINES)


def truth_line(stage: str) -> str:
    return f'truth("{stage}")'


def truth_code_of(oracle_code: str) -> str:
    """CaP-X's reference program with the helper truth() defined before it and
    one call of it after each line named in TRUTH_STAGES. No line of the
    reference program is changed or moved."""
    lines = oracle_code.split("\n")
    for anchor, _ in TRUTH_STAGES:
        found = sum(line.strip() == anchor for line in lines)
        if found != 1:
            raise ValueError(f"CaP-X's reference program holds the line '{anchor}' {found} times, not once; "
                             "the truth lines cannot be placed")
    stage_after = dict(TRUTH_STAGES)
    out = []
    for line in lines:
        out.append(line)
        if line.strip() in stage_after:
            indent = line[: len(line) - len(line.lstrip())]
            out.append(indent + truth_line(stage_after[line.strip()]))
    return ("# Truth lines (added by this workshop): what the simulator itself has, printed after each step\n"
            + TRUTH_HELPER + "\n".join(out))


def sam3_probe_line(stage: str, names: str) -> str:
    return f'sam3_probe("{stage}", {names})'


def sam3_probe_code_of(oracle_code: str) -> str:
    """CaP-X's reference program with the helper sam3_probe() defined before
    it, two records before its first line (the picture CaP-X has at the start,
    then the renewed picture) and one record of the green cube after the red
    cube is lifted. No line of the reference program is changed or moved."""
    lines = oracle_code.split("\n")
    found = sum(line.strip() == SAM3_PROBE_IN_HAND_ANCHOR for line in lines)
    if found != 1:
        raise ValueError(f"CaP-X's reference program holds the line '{SAM3_PROBE_IN_HAND_ANCHOR}' {found} times, "
                         "not once; the record with the red cube in the hand cannot be placed")
    out = []
    for line in lines:
        out.append(line)
        if line.strip() == SAM3_PROBE_IN_HAND_ANCHOR:
            indent = line[: len(line) - len(line.lstrip())]
            out.append(indent + sam3_probe_line("red-in-hand", '("green cube",)'))
    return ("# SAM 3 records (added by this workshop): the picture, three SAM 3 answers and the simulator's cubes\n"
            + SAM3_PROBE_HELPER
            + sam3_probe_line("start-stored", SAM3_PROBE_BOTH) + "\n"
            + SAM3_PROBE_RENEW + "\n"
            + sam3_probe_line("start-fresh", SAM3_PROBE_BOTH) + "\n"
            + "\n".join(out))


def base_box_code_of(program: str) -> str:
    """A program with the functions of BASE_BOX_HELPER defined before it and
    the name get_object_pose pointed at base_box_object_pose. No line of the
    program itself is changed or moved."""
    return ("# Cube position without the box fit (added by this workshop): the box along the robot base's axes\n"
            + BASE_BOX_HELPER + program)


def top_grasp_code_of(program: str) -> str:
    """A program with the function of TOP_GRASP_HELPER defined before it and
    the one line that asks CaP-X's grasp planner replaced by a call of that
    function. No other line is changed or moved. The function uses those of
    BASE_BOX_HELPER, so the result is run only with them before it."""
    lines = program.split("\n")
    found = sum(line.strip() == ORACLE_GRASP_LINE for line in lines)
    if found != 1:
        raise ValueError(f"the program holds the line '{ORACLE_GRASP_LINE}' {found} times, not once; "
                         "the grasp cannot be replaced")
    out = [line.replace(ORACLE_GRASP_LINE, TOP_GRASP_LINE) if line.strip() == ORACLE_GRASP_LINE else line
           for line in lines]
    return ("# Straight-down grasp at the measured cube center (added by this workshop), in place of CaP-X's grasp planner\n"
            + TOP_GRASP_HELPER + "\n".join(out))


def with_check(program: str) -> str:
    return program.rstrip("\n") + "\n\n# Position check (added by this workshop)\n" + CHECK_LINES


def fixed_program_config(base: dict, program: str, mode: str) -> dict:
    """Settings that run one fixed program plus the check lines, and ask no
    model anything. The run is started with CaP-X's option --use-oracle-code,
    which makes CaP-X run the settings' oracle_code. For the kinds with truth
    lines one more truth line follows the check lines, for measure-sam3 one
    more record."""
    config = copy.deepcopy(base)
    cfg = config["env"]["cfg"]
    cfg["oracle_code"] = with_check(program)
    if mode in TRUTH_KINDS:
        cfg["oracle_code"] += truth_line(TRUTH_END_STAGE) + "\n"
    if mode == "measure-sam3":
        cfg["oracle_code"] += sam3_probe_line("end", SAM3_PROBE_BOTH) + "\n"
    cfg.pop("multi_turn_prompt", None)      # no turn-by-turn question to a writer
    config["use_img_differencing"] = False  # no question to a picture model
    config["use_visual_feedback"] = False
    config["output_dir"] = "./outputs/" + RESULTS_NAME[mode]
    return config


def position_check_config(base: dict, mode: str = "position-check") -> dict:
    """CaP-X's settings with the position check added to its two texts. All
    else, the picture comparison included, stays as CaP-X has it. For the mode
    position-check-rules the first prompt holds the rules for moving the cube
    as well, before the position check, so that the check lines stay the
    prompt's last lines."""
    if mode not in WRITER_KINDS:
        raise ValueError(f"{mode} is not a kind of run with a program writer")
    rules = MOTION_RULES if mode == "position-check-rules" else ""
    config = copy.deepcopy(base)
    cfg = config["env"]["cfg"]
    for name in ("prompt", "multi_turn_prompt"):
        if not isinstance(cfg.get(name), str) or not cfg[name].strip():
            raise ValueError(f"CaP-X's settings hold no text {name} to add the position check to")
    for mark in ("{executed_code}", "{console_stdout}", "{console_stderr}"):
        if mark not in cfg["multi_turn_prompt"]:
            raise ValueError(f"CaP-X's multi_turn_prompt no longer holds {mark}; the writer would not see the check line")
    cfg["prompt"] = cfg["prompt"].rstrip("\n") + "\n" + rules + FIRST_PROMPT_ADDITION + CHECK_LINES
    cfg["multi_turn_prompt"] = cfg["multi_turn_prompt"].rstrip("\n") + "\n" + TURN_PROMPT_ADDITION
    config["output_dir"] = "./outputs/" + RESULTS_NAME[mode]
    return config


def local_writer_fixes_config(base: dict, task_prompt: str, oracle_code: str) -> dict:
    """CaP-X's settings for one program per trial, with the interface and the
    path of the environment class changed so that the written program gets the
    two fixes, and with the task file's prompt plus RETRACT_RULE as the
    settings' prompt (see LOCAL_WRITER_KIND). All else stays as CaP-X has it;
    settings that would ask a model more than once per trial, or a picture
    model, or that hold a prompt of their own, are refused."""
    config = copy.deepcopy(base)
    env = config["env"]
    cfg = env["cfg"]
    if env.get("_target_") != CAPX_STACK_ENV:
        raise ValueError(f"CaP-X's settings name the environment {env.get('_target_')}, not {CAPX_STACK_ENV}")
    if cfg.get("apis") != [CAPX_STACK_API]:
        raise ValueError(f"CaP-X's settings give the program {cfg.get('apis')}, not only {CAPX_STACK_API}")
    if cfg.get("multi_turn_prompt"):
        raise ValueError("these settings ask the writer again after each turn; this kind is one program per trial")
    if cfg.get("prompt") is not None:
        raise ValueError("these settings hold a prompt of their own; this kind adds its rule to the task file's prompt, "
                         "which would then not be the one CaP-X uses")
    for name in ("use_img_differencing", "use_visual_feedback"):
        if config.get(name):
            raise ValueError(f"these settings have {name} on, which asks a picture model; this kind has none")
    env["_target_"] = FIXES_MODULE + "." + CAPX_STACK_ENV.rsplit(".", 1)[1]
    cfg["apis"] = [FIXES_API]
    cfg["prompt"] = prompt_with_retract_rule(task_prompt, oracle_code)
    config["output_dir"] = "./outputs/" + RESULTS_NAME[LOCAL_WRITER_KIND]
    return config


def colours_exchanged(text: str) -> str:
    """The text with every colour word "red" replaced by "green" and every
    "green" by "red"; no other character changes. Used for CaP-X's task
    prompt and its reference program, which name the cube to pick up "red"
    and the one below "green" (also in the names of variables, which are
    exchanged with them, so the program stays a program). Refused when the
    text names only one of the two colours or holds one with a capital
    letter, which this would leave as it is."""
    found = set(COLOUR_WORD.findall(text))
    if found != {"red", "green"}:
        raise ValueError("the text names " + (" and ".join(sorted(found)) or "no colour")
                         + ", not both red and green; there is no order to exchange")
    capitals = sorted(set(re.findall(r"(?<![A-Za-z])(?:Red|Green|RED|GREEN)(?![A-Za-z])", text)))
    if capitals:
        raise ValueError("the text holds " + " and ".join(capitals) + ", which the exchange would leave as it is")
    return COLOUR_WORD.sub(lambda word: "green" if word.group(1) == "red" else "red", text)


def demo_config(base: dict, task_prompt: str, oracle_code: str, kind: str) -> dict:
    """The settings of gpt-oss-fixes (local_writer_fixes_config, with all its
    checks) for one order of the live demo: the simulation is DEMO_SCENE in
    place of CaP-X's, the task class is the one of that order in
    capx_demo_tasks.py, and for green on red the prompt is CaP-X's task
    prompt with the colours exchanged, with the same RETRACT_RULE added."""
    order, task_class = DEMO_KINDS[kind]
    config = local_writer_fixes_config(base, task_prompt, oracle_code)
    env = config["env"]
    cfg = env["cfg"]
    if cfg.get("low_level") != CAPX_CUBES_SCENE:
        raise ValueError(f"CaP-X's settings name the simulation {cfg.get('low_level')}, not {CAPX_CUBES_SCENE}")
    cfg["low_level"] = DEMO_SCENE
    env["_target_"] = DEMO_TASKS_MODULE + "." + task_class
    if order == DEMO_ORDERS[1]:
        cfg["prompt"] = prompt_with_retract_rule(colours_exchanged(task_prompt), oracle_code)
    config["output_dir"] = "./outputs/" + RESULTS_NAME[kind]
    return config


def write_config(config: dict, path: str) -> None:
    with open(path, "w") as out:
        yaml.safe_dump(config, out, sort_keys=False, default_flow_style=False, width=1000, allow_unicode=True)


def main(argv: list[str]) -> int:
    words = list(argv[1:])
    change = None
    if words and words[-1] == SOLVER_PATCH:
        change = words.pop()
        kind = words[1] if words[:1] == ["results-name"] and len(words) > 1 else (words[0] if words else None)
        if kind not in SOLVER_PATCH_KINDS:
            print(__doc__.strip().split("Usage:")[1].strip())
            return 2
    if len(words) == 2 and words[0] == "results-name" and words[1] in RESULTS_NAME:
        print(results_name(words[1], change))
        return 0
    if len(words) != 4 or words[0] not in RESULTS_NAME:
        print(__doc__.strip().split("Usage:")[1].strip())
        return 2
    mode, base_path, task_path, out_path = words
    with open(base_path) as base_file:
        base = yaml.safe_load(base_file)
    if mode in WRITER_KINDS:
        config = position_check_config(base, mode)
    elif mode == LOCAL_WRITER_KIND:
        with open(task_path) as task_file:
            task_text = task_file.read()
        config = local_writer_fixes_config(base, task_prompt_of(task_text), oracle_code_of(task_text))
    elif mode in DEMO_KINDS:
        with open(task_path) as task_file:
            task_text = task_file.read()
        config = demo_config(base, task_prompt_of(task_text), oracle_code_of(task_text), mode)
    else:
        with open(task_path) as task_file:
            oracle_code = oracle_code_of(task_file.read())
        program = {"measure": lambda code: code,
                   "measure-beside": beside_code_of,
                   "measure-truth": truth_code_of,
                   "measure-sam3": sam3_probe_code_of,
                   "measure-truth-base-box": lambda code: base_box_code_of(truth_code_of(code)),
                   "measure-truth-top-grasp": lambda code: base_box_code_of(top_grasp_code_of(truth_code_of(code))),
                   }[mode](oracle_code)
        config = fixed_program_config(base, program, mode)
    if change:
        # The one thing the word changes in the settings: where the results go.
        config["output_dir"] = "./outputs/" + results_name(mode, change)
    write_config(config, out_path)
    print(f"wrote {out_path} ({mode}{', for a run with the solver patch' if change else ''}; "
          f"results folder name {results_name(mode, change)})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
