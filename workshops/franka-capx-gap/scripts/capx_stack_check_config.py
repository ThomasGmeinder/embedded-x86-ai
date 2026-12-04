#!/usr/bin/env python3
"""Writes a CaP-X settings file for cube stacking with a position check, from
CaP-X's own settings file. Nothing of CaP-X is edited or copied into this
workshop: the script reads CaP-X's file when a run starts and writes the
changed settings to a new file.

Why: in the run of 4 December 2026 the program writer never saw a picture; it
decided "finish" from a picture model's description, and both picture models
that were tried (Gemma 4 E4B, Gemini 3.1 Flash-Lite) described a red cube that
lay beside the green cube and touched it as "on top". The position check
replaces that verdict by a measurement: every program ends by moving the arm
out of the camera's view and printing how far the red cube's center is above
the green cube's center, and how far apart the two are horizontally, as SAM 3
and the depth camera see them (CaP-X's get_object_pose).

Two settings files can be written:

- measure: CaP-X's own reference program (ORACLE_CODE in its task file) with
  the check lines added at its end, run without any model. It has no
  multi_turn_prompt and no picture comparison, so CaP-X asks no model
  anything. Its results show what the check prints for a stacked cube and
  for a cube that is not stacked; the limits below come from such a run.
- position-check: CaP-X's settings for several turns with picture comparison
  (franka_robosuite_cube_stack_multiturn_vdm.yaml), with two additions to its
  texts: the first prompt tells the writer to end every program with the check
  lines, and the prompt after each turn tells it to answer FINISH only when
  the last check line meets the limits.

Usage:
  capx_stack_check_config.py measure        <CaP-X settings file> <CaP-X task file> <new settings file>
  capx_stack_check_config.py position-check <CaP-X settings file> <CaP-X task file> <new settings file>
"""

from __future__ import annotations

import ast
import copy
import sys

import yaml

# The lines every program ends with. They hold no braces (CaP-X fills its
# multi-turn text with str.format) and no "${" (CaP-X's loader resolves that).
CHECK_MARK = "STACK CHECK:"
CHECK_LINES = """\
import numpy as np
home_pose()
check_red_pos, _, _ = get_object_pose("red cube")
check_green_pos, _, _ = get_object_pose("green cube")
print("STACK CHECK: the red cube center is", round(float(check_red_pos[2] - check_green_pos[2]), 3), "m above the green cube center; horizontal distance", round(float(np.linalg.norm(check_red_pos[:2] - check_green_pos[:2])), 3), "m")
"""

RESULTS_NAME = {
    "measure": "franka_cube_stack_position_measure",
    "position-check": "franka_cube_stack_position_check",
}


def oracle_code_of(task_file_text: str) -> str:
    """The text CaP-X's task file assigns to ORACLE_CODE."""
    for node in ast.parse(task_file_text).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ORACLE_CODE" for t in node.targets):
            value = ast.literal_eval(node.value)
            if isinstance(value, str) and value.strip():
                return value
    raise ValueError("the task file assigns no text to ORACLE_CODE")


def measure_config(base: dict, oracle_code: str) -> dict:
    """Settings that run CaP-X's reference program plus the check lines, and
    ask no model anything."""
    config = copy.deepcopy(base)
    cfg = config["env"]["cfg"]
    cfg["oracle_code"] = oracle_code.rstrip("\n") + "\n\n# Position check (added by this workshop)\n" + CHECK_LINES
    cfg.pop("multi_turn_prompt", None)   # no turn-by-turn question to a writer
    config["use_oracle_code"] = True     # the program is the one above, not a model's
    config["use_img_differencing"] = False  # no question to a picture model
    config["use_visual_feedback"] = False
    config["output_dir"] = "./outputs/" + RESULTS_NAME["measure"]
    return config


def write_config(config: dict, path: str) -> None:
    with open(path, "w") as out:
        yaml.safe_dump(config, out, sort_keys=False, default_flow_style=False, width=1000, allow_unicode=True)


def main(argv: list[str]) -> int:
    if len(argv) != 5 or argv[1] not in RESULTS_NAME:
        print(__doc__.strip().split("Usage:")[1].strip())
        return 2
    mode, base_path, task_path, out_path = argv[1:5]
    with open(base_path) as base_file:
        base = yaml.safe_load(base_file)
    with open(task_path) as task_file:
        oracle_code = oracle_code_of(task_file.read())
    if mode == "measure":
        config = measure_config(base, oracle_code)
    else:
        print("position-check: the limits are not set yet; they come from a measure run")
        return 2
    write_config(config, out_path)
    print(f"wrote {out_path} ({mode}; results folder name {RESULTS_NAME[mode]})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
