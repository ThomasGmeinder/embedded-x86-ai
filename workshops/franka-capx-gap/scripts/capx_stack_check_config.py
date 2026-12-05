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

Usage:
  capx_stack_check_config.py <measure|measure-beside|position-check|position-check-rules> <CaP-X settings file> <CaP-X task file> <new settings file>
  capx_stack_check_config.py results-name <measure|measure-beside|position-check|position-check-rules>
      prints the name of the results folder the settings of that kind name
"""

from __future__ import annotations

import ast
import copy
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
# defined", each with the gripper closed on the cube (RESEARCH.md, Finding 6).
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
# December 2026 did not do (RESEARCH.md, Finding 6): there the hand turned by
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

RESULTS_NAME = {
    "measure": "franka_cube_stack_position_measure",
    "measure-beside": "franka_cube_stack_position_measure_beside",
    "position-check": "franka_cube_stack_position_check",
    "position-check-rules": "franka_cube_stack_position_check_rules",
}
# The kinds whose settings ask a program writer; the others run a fixed program.
WRITER_KINDS = ("position-check", "position-check-rules")


def oracle_code_of(task_file_text: str) -> str:
    """The text CaP-X's task file assigns to ORACLE_CODE."""
    for node in ast.parse(task_file_text).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ORACLE_CODE" for t in node.targets):
            value = ast.literal_eval(node.value)
            if isinstance(value, str) and value.strip():
                return value
    raise ValueError("the task file assigns no text to ORACLE_CODE")


def beside_code_of(oracle_code: str) -> str:
    """CaP-X's reference program, changed to set the red cube down beside the
    green cube."""
    if oracle_code.count(ORACLE_HEIGHT_LINE) != 1:
        raise ValueError("CaP-X's reference program no longer holds the one line that sets the placing height: "
                         + ORACLE_HEIGHT_LINE)
    return oracle_code.replace(ORACLE_HEIGHT_LINE, BESIDE_LINES)


def with_check(program: str) -> str:
    return program.rstrip("\n") + "\n\n# Position check (added by this workshop)\n" + CHECK_LINES


def fixed_program_config(base: dict, program: str, mode: str) -> dict:
    """Settings that run one fixed program plus the check lines, and ask no
    model anything. The run is started with CaP-X's option --use-oracle-code,
    which makes CaP-X run the settings' oracle_code."""
    config = copy.deepcopy(base)
    cfg = config["env"]["cfg"]
    cfg["oracle_code"] = with_check(program)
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


def write_config(config: dict, path: str) -> None:
    with open(path, "w") as out:
        yaml.safe_dump(config, out, sort_keys=False, default_flow_style=False, width=1000, allow_unicode=True)


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[1] == "results-name" and argv[2] in RESULTS_NAME:
        print(RESULTS_NAME[argv[2]])
        return 0
    if len(argv) != 5 or argv[1] not in RESULTS_NAME:
        print(__doc__.strip().split("Usage:")[1].strip())
        return 2
    mode, base_path, task_path, out_path = argv[1:5]
    with open(base_path) as base_file:
        base = yaml.safe_load(base_file)
    if mode in WRITER_KINDS:
        config = position_check_config(base, mode)
    else:
        with open(task_path) as task_file:
            oracle_code = oracle_code_of(task_file.read())
        program = oracle_code if mode == "measure" else beside_code_of(oracle_code)
        config = fixed_program_config(base, program, mode)
    write_config(config, out_path)
    print(f"wrote {out_path} ({mode}; results folder name {RESULTS_NAME[mode]})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
