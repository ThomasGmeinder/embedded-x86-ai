#!/usr/bin/env python3
"""Reads the log of a cube stacking run of a kind with truth lines
(measure-truth, measure-truth-base-box, measure-truth-top-grasp) and prints, for every trial, how far
the measured cube positions and the grasp were off and at which step the red
cube was lost.

Such a run (capx_stack_check_config.py) is CaP-X's own reference program with
a line "TRUTH <step> ..." printed after each step: the simulator's own
positions of the red cube, the green cube and the gripper body, the direction
the gripper points in, the gripper's opening, the simulator's "task
completed", and where CaP-X's observation has the two cubes at that moment.
The function the program calls as get_object_pose prints the cube position
and the sides it returns ("Object position for ...", "Object extent for
..."). In the kind measure-truth that is CaP-X's own function, which fits a
box around the depth points under SAM 3's mask; in the kind
measure-truth-base-box it is this workshop's function, which takes the box
along the robot base's axes around the same points and prints the same lines.
"Measured" below means what that function returned. CaP-X prints the grasp it
chose ("Grasp sample position ...", "Grasp sample quaternion wxyz ...";
capx/integrations/franka/control.py:271-277 and :411-415); in the kind
measure-truth-top-grasp the grasp is this workshop's, straight down at the
measured cube center, printed in the same two lines. This script sets
the two beside each other. It measures nothing itself and decides nothing:
every figure is a difference of two printed positions, in millimeters, and
"task completed" is the simulator's and CaP-X's own.

The rows it prints, per trial:
- the cube centers in CaP-X's observation against the true ones when the
  grasp is chosen (before the arm's first move the observation, and with it
  the camera picture SAM 3 gets, is from before the cubes settled on the
  table; see TRUTH_HELPER in capx_stack_check_config.py);
- the measured center of each cube against the cube's true center, at the
  start, for the green cube again while the hand holds the red cube, and at
  the end;
- the three measured side lengths of each cube (the reference program takes
  the third as the cube's height);
- the grasp point against the red cube's true center, and how far the grasp
  is tilted against "straight down";
- the gripper body (robosuite's "gripper0_right_eef") against the grasp point
  when the arm has arrived, the angle between the direction the gripper
  points in and the grasp's direction, and the gripper body against the red
  cube's true center when the gripper has closed;
- where the gripper's first finger stands when close_gripper() has returned
  (1 is open, 0 is closed on nothing; it is one finger's joint, the figure
  CaP-X itself calls the gripper's opening, and the two fingers stop
  separately, so a cube held off the gripper's middle gives another value
  than 0.5), and how far the red cube was pushed by then;
- how far the red cube rose at the lift (the program lifts 200 mm);
- the height the program sets for placing, above the green cube's true center;
- the red cube against the green cube, sideways and in height, when the hand
  is at the place, after the gripper opened, after the hand moved up and at
  the end; the simulator's "task completed" at the end, and CaP-X's own, which
  it writes into the name of the trial's folder.

Only the part of the log before CaP-X's first line "Generated program:" is
read: after the last trial CaP-X prints every trial's program and output a
second time (runs/capx-position-measure-20261204-223325/container.log, from
line 668).

Usage:
  capx_truth_report.py <container.log of a run of a kind with truth lines>
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass, field

from capx_stack_check_config import CHECK_MARK, TRUTH_END_STAGE, TRUTH_MARK, TRUTH_STAGES

STAGES = tuple(stage for _, stage in TRUTH_STAGES) + (TRUTH_END_STAGE,)

NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
OBJECT_POSITION = re.compile(r"^Object position for (red cube|green cube): \[(.*)\]$")
OBJECT_EXTENT = re.compile(r"^Object extent for (red cube|green cube): \[(.*)\]$")
GRASP_POSITION = re.compile(r"^Grasp sample position for red cube: \[(.*)\]$")
GRASP_QUATERNION = re.compile(r"^Grasp sample quaternion wxyz for red cube: \[(.*)\]$")
TRUTH_LINE = re.compile(r"^" + TRUTH_MARK + r" (\S+) \| red (.*) \| green (.*) \| gripper (.*) \| axis (.*) \| opening (\S+)"
                        r" \| completed ([01]) \| stored red (.*) \| stored green (.*)$")
CHECK_LINE = re.compile(r"^" + re.escape(CHECK_MARK) + r" .*verdict: (STACKED|NOT STACKED)$")
# CaP-X names a trial's folder after its outcome (seen in the "Saved interaction video to ..." lines).
TRIAL_FOLDER = re.compile(r"/trial_(\d+)_sandboxrc_(\d+)_reward_(" + NUMBER + r")_taskcompleted_([01])/")
TRIAL_END = re.compile(r"^Trial (\d+) took (" + NUMBER + r") seconds")
REPEAT_START = "Generated program:"


def numbers(text: str, count: int) -> tuple[float, ...]:
    found = tuple(float(x) for x in re.findall(NUMBER, text))
    if len(found) != count:
        raise ValueError(f"expected {count} numbers in '{text}', found {len(found)}")
    return found


@dataclass
class Trial:
    number: int | None = None        # from CaP-X's line "Trial N took ..."; None when the log ends before it
    seconds: float | None = None
    truth: dict = field(default_factory=dict)      # step -> red, green, gripper, axis, opening, completed, stored_red, stored_green
    seen: dict = field(default_factory=dict)       # step -> what get_object_pose printed since the step before: cube -> position
    extent: dict = field(default_factory=dict)     # cube -> the three side lengths, from the first measurement
    grasp_position: tuple | None = None
    grasp_quaternion: tuple | None = None
    verdict: str | None = None                     # of the position check, STACKED or NOT STACKED
    capx_completed: bool | None = None             # from the name CaP-X gives the trial's folder
    capx_program_ran: bool | None = None           # the same name's "sandboxrc_0"

    def has_content(self) -> bool:
        return bool(self.truth or self.extent or self.grasp_position or self.verdict)


def read_trials(lines) -> list[Trial]:
    """The trials of a log, in its order. A trial ends with CaP-X's line
    "Trial N took ... seconds"; what follows the last such line is returned as
    a trial without a number when it holds anything. Reading stops at CaP-X's
    repeat of the trials' output."""
    trials: list[Trial] = []
    trial = Trial()
    since_last_step: dict = {}
    for raw in lines:
        line = raw.rstrip("\r\n")
        if line == REPEAT_START:
            break
        if match := OBJECT_POSITION.match(line):
            since_last_step[match.group(1)] = numbers(match.group(2), 3)
        elif match := OBJECT_EXTENT.match(line):
            trial.extent.setdefault(match.group(1), numbers(match.group(2), 3))
        elif match := GRASP_POSITION.match(line):
            trial.grasp_position = numbers(match.group(1), 3)
        elif match := GRASP_QUATERNION.match(line):
            trial.grasp_quaternion = numbers(match.group(1), 4)
        elif line.startswith(TRUTH_MARK + " "):
            match = TRUTH_LINE.match(line)
            if not match:
                raise ValueError("the log holds a truth line in another form than this reader knows "
                                 f"(written by another version of the helper?): '{line}'")
            stage = match.group(1)
            if stage not in STAGES:
                raise ValueError(f"the log holds a truth line for the unknown step '{stage}'")
            if stage in trial.truth:
                raise ValueError(f"the log holds two truth lines for the step '{stage}' in one trial")
            trial.truth[stage] = {"red": numbers(match.group(2), 3), "green": numbers(match.group(3), 3),
                                  "gripper": numbers(match.group(4), 3), "axis": numbers(match.group(5), 3),
                                  "opening": float(match.group(6)), "completed": match.group(7) == "1",
                                  "stored_red": numbers(match.group(8), 3), "stored_green": numbers(match.group(9), 3)}
            trial.seen[stage] = since_last_step
            since_last_step = {}
        elif match := CHECK_LINE.match(line):
            trial.verdict = match.group(1)
        elif match := TRIAL_FOLDER.search(line):
            trial.capx_program_ran = match.group(2) == "0"
            trial.capx_completed = match.group(4) == "1"
        elif match := TRIAL_END.match(line):
            trial.number, trial.seconds = int(match.group(1)), float(match.group(2))
            trials.append(trial)
            trial, since_last_step = Trial(), {}
    if trial.has_content():
        trials.append(trial)
    return trials


def sideways_mm(a, b) -> float:
    """Horizontal distance of two positions, in millimeters."""
    return 1000.0 * math.hypot(a[0] - b[0], a[1] - b[1])


def up_mm(a, b) -> float:
    """How far position a is above position b, in millimeters."""
    return 1000.0 * (a[2] - b[2])


def own_axis(quaternion_wxyz) -> tuple[float, float, float]:
    """The direction a gripper with this orientation points in (its own z axis)."""
    w, x, y, z = quaternion_wxyz
    n = w * w + x * x + y * y + z * z
    return (2.0 * (x * z + w * y) / n, 2.0 * (y * z - w * x) / n, 1.0 - 2.0 * (x * x + y * y) / n)


def angle_degrees(a, b) -> float:
    """The angle between two directions."""
    dot = sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


def tilt_degrees(quaternion_wxyz) -> float:
    """The angle between the direction a gripper with this orientation points
    in and straight down. (0, 0, 1, 0) is straight down (control.py:143, the
    docstring of get_object_pose)."""
    return angle_degrees(own_axis(quaternion_wxyz), (0.0, 0.0, -1.0))


def measures(trial: Trial) -> dict:
    """The figures of one trial. A figure whose two positions are not both in
    the log is None."""
    truth, seen = trial.truth, trial.seen
    out: dict = {"completed": None, "verdict": trial.verdict, "last_step": None,
                 "capx_completed": trial.capx_completed, "capx_program_ran": trial.capx_program_ran}
    reached = [stage for stage in STAGES if stage in truth]
    if reached:
        out["last_step"] = reached[-1]
    if TRUTH_END_STAGE in truth:
        out["completed"] = truth[TRUTH_END_STAGE]["completed"]

    def at(stage, what):
        return truth[stage][what] if stage in truth else None

    def off(estimate, true, how):
        return how(estimate, true) if estimate is not None and true is not None else None

    start = "grasp-chosen"
    for cube, key in (("green cube", "green"), ("red cube", "red")):
        out[f"stored_{key}_start_sideways"] = off(at(start, f"stored_{key}"), at(start, key), sideways_mm)
        out[f"stored_{key}_start_up"] = off(at(start, f"stored_{key}"), at(start, key), up_mm)
        first = seen.get(start, {}).get(cube)
        out[f"measured_{key}_start_sideways"] = off(first, at(start, key), sideways_mm)
        out[f"measured_{key}_start_up"] = off(first, at(start, key), up_mm)
        last = seen.get(TRUTH_END_STAGE, {}).get(cube)
        out[f"measured_{key}_end_sideways"] = off(last, at(TRUTH_END_STAGE, key), sideways_mm)
        out[f"measured_{key}_end_up"] = off(last, at(TRUTH_END_STAGE, key), up_mm)
        extent = trial.extent.get(cube)
        out[f"{key}_sides"] = tuple(1000.0 * side for side in extent) if extent else None

    out["grasp_sideways"] = off(trial.grasp_position, at(start, "red"), sideways_mm)
    out["grasp_up"] = off(trial.grasp_position, at(start, "red"), up_mm)
    out["grasp_tilt"] = tilt_degrees(trial.grasp_quaternion) if trial.grasp_quaternion else None
    out["gripper_at_grasp_sideways"] = off(at("at-grasp", "gripper"), trial.grasp_position, sideways_mm)
    out["gripper_at_grasp_up"] = off(at("at-grasp", "gripper"), trial.grasp_position, up_mm)
    out["gripper_axis_off"] = (angle_degrees(at("at-grasp", "axis"), own_axis(trial.grasp_quaternion))
                               if "at-grasp" in truth and trial.grasp_quaternion else None)
    out["gripper_from_red_closed_sideways"] = off(at("closed", "gripper"), at("closed", "red"), sideways_mm)
    out["gripper_from_red_closed_up"] = off(at("closed", "gripper"), at("closed", "red"), up_mm)
    out["opening_after_closing"] = at("closed", "opening")
    out["red_pushed_by_closing"] = off(at("closed", "red"), at(start, "red"), sideways_mm)
    out["red_rise_at_lift"] = off(at("lifted", "red"), at(start, "red"), up_mm)

    again = seen.get("green-again", {}).get("green cube")
    out["measured_green_again_sideways"] = off(again, at("green-again", "green"), sideways_mm)
    out["measured_green_again_up"] = off(again, at("green-again", "green"), up_mm)
    out["green_pushed_before_placing"] = off(at("green-again", "green"), at(start, "green"), sideways_mm)
    # The reference program: place_pos[2] = green_pos[2] + green_ext[2]/2 + red_ext[2]/2
    green_sides, red_sides = trial.extent.get("green cube"), trial.extent.get("red cube")
    if again is not None and green_sides and red_sides and "green-again" in truth:
        place_z = again[2] + green_sides[2] / 2 + red_sides[2] / 2
        out["place_height_above_green"] = 1000.0 * (place_z - truth["green-again"]["green"][2])
    else:
        out["place_height_above_green"] = None

    for stage in ("at-place", "opened", "moved-up", TRUTH_END_STAGE):
        out[f"red_from_green_sideways_{stage}"] = off(at(stage, "red"), at(stage, "green"), sideways_mm)
        out[f"red_above_green_{stage}"] = off(at(stage, "red"), at(stage, "green"), up_mm)
    return out


def whole(value) -> str:
    """A figure as a whole number (round() first, so that a value just below zero is not shown as "-0")."""
    return "-" if value is None else str(round(value))


def pair(first, second) -> str:
    return "-" if first is None or second is None else f"{round(first)}/{round(second):+d}"


def one_decimal(value) -> str:
    return "-" if value is None else f"{value:.1f}"


def yes_no(value) -> str:
    return {None: "-", True: "yes", False: "no"}[value]


ROWS = (
    ("observation's green center from the true one, start: sideways / up, mm", lambda m: pair(m["stored_green_start_sideways"], m["stored_green_start_up"])),
    ("observation's red center from the true one, start: sideways / up, mm", lambda m: pair(m["stored_red_start_sideways"], m["stored_red_start_up"])),
    ("measured green center, start: sideways / up, mm", lambda m: pair(m["measured_green_start_sideways"], m["measured_green_start_up"])),
    ("measured red center, start: sideways / up, mm", lambda m: pair(m["measured_red_start_sideways"], m["measured_red_start_up"])),
    ("measured green cube sides, mm", lambda m: "-" if m["green_sides"] is None else "x".join(whole(s) for s in m["green_sides"])),
    ("measured red cube sides, mm", lambda m: "-" if m["red_sides"] is None else "x".join(whole(s) for s in m["red_sides"])),
    ("grasp point from red center: sideways / up, mm", lambda m: pair(m["grasp_sideways"], m["grasp_up"])),
    ("grasp tilt against straight down, degrees", lambda m: one_decimal(m["grasp_tilt"])),
    ("gripper body from grasp point on arrival: sideways / up, mm", lambda m: pair(m["gripper_at_grasp_sideways"], m["gripper_at_grasp_up"])),
    ("gripper direction from the grasp's on arrival, degrees", lambda m: one_decimal(m["gripper_axis_off"])),
    ("gripper body from red center, gripper closed: sideways / up, mm", lambda m: pair(m["gripper_from_red_closed_sideways"], m["gripper_from_red_closed_up"])),
    ("first finger after closing (1 open, 0 shut)", lambda m: "-" if m["opening_after_closing"] is None else f"{m['opening_after_closing']:.2f}"),
    ("red cube pushed until the gripper closed, mm", lambda m: whole(m["red_pushed_by_closing"])),
    ("red cube rise at the lift, mm (program: 200)", lambda m: whole(m["red_rise_at_lift"])),
    ("measured green center, red cube in hand: sideways / up, mm", lambda m: pair(m["measured_green_again_sideways"], m["measured_green_again_up"])),
    ("green cube pushed before placing, mm", lambda m: whole(m["green_pushed_before_placing"])),
    ("placing height set above green center, mm", lambda m: whole(m["place_height_above_green"])),
    ("red from green, hand at the place: sideways / up, mm", lambda m: pair(m["red_from_green_sideways_at-place"], m["red_above_green_at-place"])),
    ("red from green, gripper opened: sideways / up, mm", lambda m: pair(m["red_from_green_sideways_opened"], m["red_above_green_opened"])),
    ("red from green, hand moved up: sideways / up, mm", lambda m: pair(m["red_from_green_sideways_moved-up"], m["red_above_green_moved-up"])),
    ("red from green, end: sideways / up, mm", lambda m: pair(m[f"red_from_green_sideways_{TRUTH_END_STAGE}"], m[f"red_above_green_{TRUTH_END_STAGE}"])),
    ("measured green center, end: sideways / up, mm", lambda m: pair(m["measured_green_end_sideways"], m["measured_green_end_up"])),
    ("measured red center, end: sideways / up, mm", lambda m: pair(m["measured_red_end_sideways"], m["measured_red_end_up"])),
    ("position check's verdict", lambda m: {None: "-", "STACKED": "stacked", "NOT STACKED": "not"}[m["verdict"]]),
    ("simulator at the end: task completed", lambda m: yes_no(m["completed"])),
    ("CaP-X: task completed", lambda m: yes_no(m["capx_completed"])),
    ("CaP-X: the program ran without an error", lambda m: yes_no(m["capx_program_ran"])),
    ("last step with a truth line", lambda m: m["last_step"] or "-"),
)


def report(trials: list[Trial]) -> str:
    """One row per figure, one column per trial."""
    if not trials:
        return "no trial found in the log (no line 'Trial N took ...' and no truth line)\n"
    columns = [measures(trial) for trial in trials]
    heads = [f"trial {trial.number}" if trial.number is not None else "unfinished" for trial in trials]
    cells = [[row(m) for m in columns] for _, row in ROWS]
    label_width = max(len(label) for label, _ in ROWS)
    widths = [max(len(heads[i]), *(len(line[i]) for line in cells)) for i in range(len(trials))]
    out = [" " * label_width + " | " + " | ".join(head.rjust(width) for head, width in zip(heads, widths))]
    for (label, _), line in zip(ROWS, cells):
        out.append(label.ljust(label_width) + " | " + " | ".join(cell.rjust(width) for cell, width in zip(line, widths)))
    with_end = [m for m in columns if m["completed"] is not None]
    out.append(f"CaP-X counted the task completed in {sum(1 for m in columns if m['capx_completed'])} of {len(trials)} trials; "
               f"the simulator's truth line at the end says completed in {sum(1 for m in with_end if m['completed'])} "
               f"of the {len(with_end)} trials that have one")
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.strip().split("Usage:")[1].strip())
        return 2
    with open(argv[1], errors="replace") as log:
        trials = read_trials(log)
    sys.stdout.write(report(trials))
    return 0 if trials else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
