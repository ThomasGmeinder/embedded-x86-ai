#!/usr/bin/env python3
"""Reads the log of a cube stacking run of the kind gpt-oss-fixes and prints,
for every trial, one row per call of CaP-X's four motion functions
(goto_pose, open_gripper, close_gripper, home_pose) in the order the written
program made them, and then one table for all trials: how the arm arrived,
by kind of move.

In such a run scripts/capx_franka_api_with_fixes.py prints two lines after
each of those calls: a line "ARM <function> ..." (the point the hand was sent
to, how far each arm joint is from where CaP-X sent it, CaP-X's tolerance)
and the line "TRUTH <function> ..." of the kind measure-truth (where the
simulator has both cubes and the gripper body, the gripper's opening, the
simulator's "task completed"). Before the ARM line of a goto_pose it prints,
for each point CaP-X asked its solver for, a line "STAND ..." (where the arm
stood at CaP-X's first question for that point; runs before 6 December 2026,
15:00, have none) and a line "IK ..." (the solver's answer and where it puts
the hand). This script sets them beside each other. It measures nothing
itself and decides nothing: every figure is a printed value or a difference
of two printed values.

The columns of a trial's row:
- joints off: the distance, in radians over all seven joints, between where
  CaP-X sent the arm and where the arm is. CaP-X's motion stops below its
  tolerance or after its number of steps
  (capx/envs/simulators/robosuite_base.py:174-208), so a value at or above
  the tolerance right after goto_pose or home_pose means the motion ended by
  the number of steps. "worst" is the joint that is farthest off (1 is the
  joint at the base, 7 the one that turns the hand).
- hand from sent: the gripper body (robosuite's "gripper0_right_eef") against
  the point goto_pose was given, sideways / up.
- sent from red: the point goto_pose was given against the red cube's true
  center, sideways / up. For the move to the grasp this is the error of the
  grasp point.
- hand from red: the gripper body against the red cube's true center.
- red from green: the red cube's true center against the green cube's.
- red risen: how far the red cube's center is above where it was at the
  trial's first row.
- finger: the first finger joint, 1 open, 0 shut (see capx_truth_report.py).
- done: the simulator's "task completed" at that moment.

The table by kind of move. A motion is one run of CaP-X's motion function to
one joint target: one per point goto_pose asked its solver for (two for a
call with z_approach) and one per home_pose. The kinds are told from the
order of a trial's calls (motions() below). Its columns:
- motions: how many, and for how many of them the log holds where the arm
  stopped. For the last motion of a call that is the ARM line; for the motion
  to a point above it is the STAND line of the point that follows.
- ended by CaP-X's steps: of those, how many stopped at or above CaP-X's
  tolerance, that is by its number of steps and not by arriving.
- joints from target: the smallest and largest distance over all seven
  joints, in radians, between where CaP-X sent the arm and where it stopped.
- one joint's travel: the largest distance, in radians, that a single joint
  had to go in one motion: the solver's answer against where the arm stood
  at the first question for that point (needs the STAND line).
- hand 2 mm or more beside: in how many motions the gripper body stopped
  2 mm or more sideways of the point asked for, and the largest such
  distance with the height difference at that motion.

Only the part of the log before CaP-X's first line "Generated program:" is
read (after the last trial CaP-X prints every trial's output again).

Usage:
  capx_call_report.py <container.log of a run of the kind gpt-oss-fixes>
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field

from capx_stack_check_config import ARM_MARK, IK_MARK, STAND_MARK, TOP_GRASP_MARK, TRUTH_MARK
from capx_truth_report import (GRASP_POSITION, REPEAT_START, TRIAL_END, TRIAL_FOLDER, TRUTH_LINE, numbers,
                               sideways_mm, up_mm)

ARM_LINE = re.compile(r"^" + ARM_MARK + r" (\S+) \| sent (.*) \| z_approach (\S+) \| joints off target (.*)"
                      r" \| together (\S+) \| CaP-X stops moving below (\S+)$")
STAND_LINE = re.compile(r"^" + STAND_MARK + r" goto_pose (\d+) of (\d+) \| joints (.*) \| hand (.*)"
                        r" \| joints off target (.*) \| together (\S+) \| CaP-X stops moving below (\S+)$")
IK_HEAD = re.compile(r"^" + IK_MARK + r" goto_pose (\d+) of (\d+)$")
HAND_TURNED = re.compile(r"^" + TOP_GRASP_MARK + r" red cube \| .*hand turned (-?\d+) degrees")
JOINTS = 7
# The two functions that end with CaP-X's motion to a joint target
# (capx/integrations/franka/control.py:500 and :525); the gripper functions
# only step the simulator (capx/integrations/franka/common.py:110-121).
ARM_MOVERS = ("goto_pose", "home_pose")
# The names of an IK line's fields, in its three forms
# (capx_franka_api_with_fixes.py): CaP-X asked once with a previous answer,
# once without one, or several times for the point.
IK_ONE_QUESTION = ["asked", "previous", "answer", "step", "hand", "off",
                   "repeated", "hand", "off", "alone", "hand", "off", "extra"]
IK_FIRST_QUESTION = ["asked", "previous", "answer", "step", "hand", "off", "repeated", "alone", "extra"]
IK_SEVERAL_QUESTIONS = ["asked", "previous", "questions", "first", "answer", "step", "hand", "off"]
# From how far sideways of the point asked for the hand counts as beside it.
BESIDE_FROM_MM = 2.0


@dataclass
class Target:
    """One point goto_pose asked its solver for, from its IK line and the
    STAND line before it. Positions in meters, joints in radians, "off" (the
    hand against the point) as sideways and up in millimeters."""
    point: tuple
    previous: tuple | None      # the solver's previous answer, given with the first question; None when none was given
    answer: tuple               # the answer the arm was sent to
    step: float | None          # the largest change of one joint between previous and answer
    hand: tuple
    off: tuple
    questions: int = 1          # how many times CaP-X asked for this point
    settled: bool | None = None  # with several questions: whether the last answer no longer changed
    first_off: tuple = ()       # with several questions: the hand against the point for each of the first answers
    repeated: dict | None = None  # one question, asked again for comparison: questions, settled, off
    alone: dict | None = None     # one question, asked for comparison without a previous answer: off
    stand: dict | None = None     # where the arm stood at the first question: joints, hand, together


@dataclass
class Call:
    function: str
    sent: tuple | None          # the point goto_pose was given; None for the other functions
    z_approach: float | None
    joints_off: tuple           # per joint, radians
    together: float
    tolerance: float
    truth: dict | None = None   # red, green, gripper, opening, completed; None when the log ends before the line
    targets: list = field(default_factory=list)   # of a goto_pose: the points asked of the solver, in order


@dataclass
class Trial:
    number: int | None = None           # from CaP-X's line "Trial N took ..."; None when the log ends before it
    calls: list = field(default_factory=list)
    grasp_position: tuple | None = None
    hand_turned: int | None = None      # degrees, from the grasp's own line
    capx_completed: bool | None = None  # from the name CaP-X gives the trial's folder


def _off(text: str) -> tuple:
    return numbers(text, 2)


def read_target(line: str) -> tuple[int, int, Target]:
    """An IK line: its number among the call's points, how many points the
    call has, and what the line holds."""
    fields = line.split(" | ")
    head = IK_HEAD.match(fields[0])
    names = [one.split(" ", 1)[0] for one in fields[1:]]
    if not head or names not in (IK_ONE_QUESTION, IK_FIRST_QUESTION, IK_SEVERAL_QUESTIONS):
        raise ValueError(f"the log holds an IK line in another form than this reader knows: '{line}'")
    rest = [one.split(" ", 1)[1] if " " in one else "" for one in fields[1:]]
    several = names == IK_SEVERAL_QUESTIONS
    at = {name: names.index(name) for name in ("asked", "previous", "answer", "step")}
    target = Target(point=numbers(rest[at["asked"]], 3),
                    previous=None if rest[at["previous"]] == "-" else numbers(rest[at["previous"]], JOINTS),
                    answer=numbers(rest[at["answer"]], JOINTS),
                    step=None if rest[at["step"]] == "-" else numbers(rest[at["step"]], 2)[0],
                    hand=numbers(rest[at["step"] + 1], 3), off=_off(rest[at["step"] + 2]))
    if several:
        count, word = rest[names.index("questions")].split(" ")
        if word not in ("settled", "not-settled"):
            raise ValueError(f"the log holds an IK line in another form than this reader knows: '{line}'")
        target.questions, target.settled = int(count), word == "settled"
        shown = rest[names.index("first")]
        if not shown.startswith("answers off "):
            raise ValueError(f"the log holds an IK line in another form than this reader knows: '{line}'")
        target.first_off = tuple(_off(one) for one in shown[len("answers off "):].split("; "))
    elif names == IK_ONE_QUESTION:
        count, word = rest[6].split(" ")[:2]
        target.repeated = {"questions": int(count), "settled": word == "settled", "off": _off(rest[8])}
        target.alone = {"off": _off(rest[11])}
    return int(head.group(1)), int(head.group(2)), target


def read_trials(lines) -> list[Trial]:
    """The trials of a log, in its order; a trial ends with CaP-X's line
    "Trial N took ... seconds". A truth line belongs to the ARM line before
    it and must name the same function. The IK lines since the last ARM line
    belong to the ARM line of the goto_pose that follows them, and a STAND
    line to the IK line that follows it."""
    trials: list[Trial] = []
    trial = Trial()
    targets: list[Target] = []
    stand = None
    for raw in lines:
        line = raw.rstrip("\r\n")
        if line == REPEAT_START:
            break
        if line.startswith(STAND_MARK + " "):
            match = STAND_LINE.match(line)
            if not match or stand is not None:
                raise ValueError(f"the log holds a STAND line in another form or place than this reader knows: '{line}'")
            stand = {"number": (int(match.group(1)), int(match.group(2))), "joints": numbers(match.group(3), JOINTS),
                     "hand": numbers(match.group(4), 3), "together": float(match.group(6))}
        elif line.startswith(IK_MARK + " "):
            number, of, target = read_target(line)
            if number != len(targets) + 1 or (stand is not None and stand.pop("number") != (number, of)):
                raise ValueError(f"the IK line '{line}' is not the next one of its call")
            target.stand, stand = stand, None
            targets.append(target)
        elif line.startswith(ARM_MARK + " "):
            match = ARM_LINE.match(line)
            if not match:
                raise ValueError(f"the log holds an ARM line in another form than this reader knows: '{line}'")
            goto = match.group(2) != "-"
            if stand is not None or (targets and match.group(1) != "goto_pose"):
                raise ValueError(f"the ARM line '{line}' follows solver lines that are not its own")
            trial.calls.append(Call(function=match.group(1),
                                    sent=numbers(match.group(2), 3) if goto else None,
                                    z_approach=float(match.group(3)) if goto else None,
                                    joints_off=numbers(match.group(4), JOINTS),
                                    together=float(match.group(5)), tolerance=float(match.group(6)),
                                    targets=targets))
            targets = []
        elif line.startswith(TRUTH_MARK + " "):
            match = TRUTH_LINE.match(line)
            if not match:
                raise ValueError(f"the log holds a truth line in another form than this reader knows: '{line}'")
            if not trial.calls or trial.calls[-1].truth is not None or trial.calls[-1].function != match.group(1):
                raise ValueError(f"the truth line '{line}' does not follow an ARM line of the same function")
            trial.calls[-1].truth = {"red": numbers(match.group(2), 3), "green": numbers(match.group(3), 3),
                                     "gripper": numbers(match.group(4), 3), "opening": float(match.group(6)),
                                     "completed": match.group(7) == "1"}
        elif match := GRASP_POSITION.match(line):
            trial.grasp_position = numbers(match.group(1), 3)
        elif match := HAND_TURNED.match(line):
            trial.hand_turned = int(match.group(1))
        elif match := TRIAL_FOLDER.search(line):
            trial.capx_completed = match.group(4) == "1"
        elif match := TRIAL_END.match(line):
            trial.number = int(match.group(1))
            trials.append(trial)
            trial = Trial()
    if trial.calls:
        trials.append(trial)
    return trials


# The kinds of move, in a program's order. A trial's calls are split at its
# first close_gripper and at the first open_gripper after it. Of the points
# asked of the solver before the gripper closes, the last is the grasp point
# and the others are points above the grasp. Of those while the gripper is
# closed, the last is the place point, the first (when there are more than
# one) the lift after the grasp, and the others points above the place. All
# after the gripper opened are the move up after the release. CaP-X's
# reference program and the programs written with its prompt make exactly
# these six, in this order.
ABOVE_GRASP, GRASP, LIFT, ABOVE_PLACE, PLACE, MOVE_UP, HOME = (
    "point above the grasp", "grasp point", "lift after the grasp", "point above the place", "place point",
    "move up after the release", "home pose")
SOLVER_KINDS = (ABOVE_GRASP, GRASP, LIFT, ABOVE_PLACE, PLACE, MOVE_UP)


@dataclass
class Motion:
    """One run of CaP-X's motion function to one joint target."""
    kind: str
    trial: int | None
    target: Target | None       # None for home_pose, which asks no solver
    joints_off: float | None    # where the arm stopped against where CaP-X sent it; None when the log does not hold it
    tolerance: float
    hand_off: tuple | None      # the gripper body where the arm stopped against the point asked: sideways, up, mm
    travel: float | None        # the largest distance one joint had to go; None without a STAND line


def motions(trial: Trial) -> list[Motion]:
    """A trial's motions in their order, each with its kind."""
    out: list[Motion] = []
    phases: list[list[Motion]] = [[], [], []]
    phase = 0
    for call in trial.calls:
        if call.function == "close_gripper" and phase == 0:
            phase = 1
        elif call.function == "open_gripper" and phase == 1:
            phase = 2
        elif call.function == "home_pose":
            out.append(Motion(HOME, trial.number, None, call.together, call.tolerance, None, None))
        for index, target in enumerate(call.targets):
            after = call.targets[index + 1].stand if index + 1 < len(call.targets) else None
            if index + 1 == len(call.targets):
                stopped, gripper = call.together, (call.truth or {}).get("gripper")
            else:
                stopped, gripper = (after["together"], after["hand"]) if after else (None, None)
            motion = Motion("", trial.number, target, stopped, call.tolerance,
                            None if gripper is None else (sideways_mm(gripper, target.point), up_mm(gripper, target.point)),
                            None if target.stand is None else
                            max(abs(a - b) for a, b in zip(target.answer, target.stand["joints"])))
            phases[phase].append(motion)
            out.append(motion)
    for motion in phases[0]:
        motion.kind = ABOVE_GRASP
    for motion in phases[0][-1:]:
        motion.kind = GRASP
    for motion in phases[1]:
        motion.kind = ABOVE_PLACE
    for motion in phases[1][:1]:
        motion.kind = LIFT
    for motion in phases[1][-1:]:
        motion.kind = PLACE
    for motion in phases[2]:
        motion.kind = MOVE_UP
    return out


def pair(a, b) -> str:
    """Position a against position b: sideways / up, in whole millimeters."""
    if a is None or b is None:
        return "-"
    return f"{round(sideways_mm(a, b))}/{round(up_mm(a, b)):+d}"


def rows(trial: Trial) -> list[list[str]]:
    """The cells of a trial's rows, one row per call."""
    first_red = next((call.truth["red"] for call in trial.calls if call.truth), None)
    out = []
    for index, call in enumerate(trial.calls, start=1):
        truth = call.truth or {}
        worst = max(range(JOINTS), key=lambda joint: abs(call.joints_off[joint]))
        out.append([
            f"{index} {call.function}",
            f"{call.together:.3f}" + (" (stopped by steps)" if call.function in ARM_MOVERS
                                      and call.together >= call.tolerance else ""),
            f"joint {worst + 1}: {call.joints_off[worst]:+.3f}",
            pair(truth.get("gripper"), call.sent),
            pair(call.sent, truth.get("red")),
            pair(truth.get("gripper"), truth.get("red")),
            pair(truth.get("red"), truth.get("green")),
            "-" if not truth else f"{round(up_mm(truth['red'], first_red)):+d}",
            "-" if not truth else f"{truth['opening']:.2f}",
            "-" if not truth else ("yes" if truth["completed"] else "no"),
        ])
    return out


HEADS = ["call", "joints off, rad", "worst joint, rad", "hand from sent", "sent from red", "hand from red",
         "red from green", "red risen", "finger", "done"]
ARRIVAL_HEADS = ["kind of move", "motions (where it stopped is in the log)", "ended by CaP-X's steps",
                 "joints from target, rad", "one joint's travel, rad, at most",
                 f"hand {BESIDE_FROM_MM:g} mm or more beside (largest: sideways/up, mm)"]


def table(lines: list[list[str]]) -> list[str]:
    widths = [max(len(line[column]) for line in lines) for column in range(len(lines[0]))]
    return ["  " + " | ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip() for line in lines]


def arrival_rows(trials: list[Trial]) -> list[list[str]]:
    """The cells of the table by kind of move, and a last row for all moves
    that follow a question to the solver."""
    made = [motion for trial in trials for motion in motions(trial)]
    out = []
    for kind in SOLVER_KINDS + (HOME, "all with a point"):
        of_kind = [m for m in made if (m.target is not None if kind == "all with a point" else m.kind == kind)]
        known = [m for m in of_kind if m.joints_off is not None]
        travels = [m.travel for m in of_kind if m.travel is not None]
        with_hand = [m for m in known if m.hand_off is not None]
        beside = [m for m in with_hand if m.hand_off[0] >= BESIDE_FROM_MM]
        worst = max(beside, key=lambda m: m.hand_off[0], default=None)
        out.append([
            kind,
            f"{len(of_kind)} ({len(known)})",
            "-" if not known else f"{sum(1 for m in known if m.joints_off >= m.tolerance)} of {len(known)}",
            "-" if not known else f"{min(m.joints_off for m in known):.4f} to {max(m.joints_off for m in known):.4f}",
            "-" if not travels else f"{max(travels):.2f}",
            "-" if not with_hand else f"{len(beside)} of {len(with_hand)}"
            + ("" if worst is None else f" ({round(worst.hand_off[0])}/{round(worst.hand_off[1]):+d})"),
        ])
    return out


def report(trials: list[Trial]) -> str:
    if not trials:
        return "no trial with ARM lines found in the log\n"
    out = []
    for trial in trials:
        grasp = "-" if trial.grasp_position is None else " ".join(f"{value:.3f}" for value in trial.grasp_position)
        tolerance = trial.calls[0].tolerance if trial.calls else "-"
        out.append(f"trial {trial.number if trial.number is not None else 'unfinished'}"
                   f" | CaP-X: task completed {({None: '-', True: 'yes', False: 'no'}[trial.capx_completed])}"
                   f" | grasp point {grasp}"
                   f" | hand turned {'-' if trial.hand_turned is None else trial.hand_turned} degrees"
                   f" | CaP-X stops moving below {tolerance} rad")
        out.extend(table([HEADS] + rows(trial)))
        out.append("")
    out.append(f"how the arm arrived, by kind of move ({len(trials)} trials):")
    out.extend(table([ARRIVAL_HEADS] + arrival_rows(trials)))
    out.append("")
    completed = sum(1 for trial in trials if trial.capx_completed)
    out.append(f"CaP-X counted the task completed in {completed} of {len(trials)} trials")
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
