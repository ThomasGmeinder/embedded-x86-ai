#!/usr/bin/env python3
"""Reads the log of a cube stacking run of the kind gpt-oss-fixes and counts,
over all trials, where the answers of CaP-X's inverse-kinematics solver put
the hand, beside the points goto_pose asked for.

It reads the lines "IK ..." that scripts/capx_franka_api_with_fixes.py
prints, one per point, through the reader of capx_call_report.py. It
measures nothing itself: every figure is a printed value, a difference of two
printed values or a count of lines.

What "off" means. The line gives the gripper body against the point asked
for, sideways and up, in millimeters, with the arm at the solver's answer. In
every answer that is on the point the gripper body stands 0.5 mm above it
(RESULTS.md, "Why the hand misses a point"); that constant is taken off the
height. An answer is off when the hand is then 1 mm or more sideways, or
1 mm or more above or below.

The parts of the report:
- how many points were asked for and how many questions CaP-X asked for
  each (one in CaP-X as released; several in a run with the word
  solver-patch, where goto_pose asks again until the answer no longer
  changes);
- for the points CaP-X asked for once, with a previous answer: the answers
  set against the solver's limit for one answer. Given a previous answer the
  solver pushes back when a joint goes farther from it than its speed limit
  times 0.2 s, which is 0.435 rad for joints 1 to 4 and 0.522 rad for joints
  5 to 7 (capx/integrations/motion/pyroki_snippets/_solve_ik_vel_cost.py:
  16-28 and :90-96; the speed limits 2.175 and 2.61 rad/s are those of the
  robot description CaP-X's server loads). And the two comparison answers
  of the line: the question repeated, and asked without a previous answer;
- by kind of move (see capx_call_report.py): how many answers the arm was
  sent to were off, and where the hand would be had CaP-X stopped asking
  after five questions, the default of its repeat function;
- each trial's first point: its previous answer is the last point of the
  trial before.

Only the part of the log before CaP-X's first line "Generated program:" is
read.

Usage:
  capx_solver_report.py <container.log of a run of the kind gpt-oss-fixes>
"""

from __future__ import annotations

import sys
from collections import Counter

from capx_call_report import JOINTS, SOLVER_KINDS, Target, Trial, motions, read_trials

HAND_ABOVE_POINT_MM = 0.5
OFF_FROM_MM = 1.0
STEP_LIMITS = (0.435, 0.435, 0.435, 0.435, 0.522, 0.522, 0.522)
assert len(STEP_LIMITS) == JOINTS
# The joints are printed with four decimals, so a step is known to 0.0001.
AT_LIMIT_WITHIN = 0.0005
# CaP-X's repeat function asks this often when it is given no other number
# (capx/integrations/franka/common.py:71); the IK line shows as many of the
# first answers.
DEFAULT_QUESTIONS = 5


def beside_up(off) -> tuple[float, float]:
    """An "off" of a line as sideways and up, the constant taken off."""
    return off[0], round(off[1] - HAND_ABOVE_POINT_MM, 1)


def is_off(off) -> bool:
    beside, up = beside_up(off)
    return beside >= OFF_FROM_MM or abs(up) >= OFF_FROM_MM


def over_limit(target: Target) -> float:
    """By how much the answer's step from the previous answer is over the
    joint's limit, for the joint where that is largest (negative: below)."""
    return max(abs(a - p) - limit for a, p, limit in zip(target.answer, target.previous, STEP_LIMITS))


def spread(values, form="{:.1f}") -> str:
    low, high = form.format(min(values)), form.format(max(values))
    return low if low == high else f"{low} to {high}"


def after_default_questions(target: Target):
    """The hand against the point had CaP-X stopped after its repeat
    function's default number of questions; None when the line does not
    hold it (one question and no comparison)."""
    if target.questions > 1:
        return target.first_off[min(DEFAULT_QUESTIONS, len(target.first_off)) - 1]
    return None


def report(trials: list[Trial]) -> str:
    made = [(trial, motion) for trial in trials for motion in motions(trial) if motion.target is not None]
    targets = [motion.target for _, motion in made]
    if not targets:
        return "no IK line found in the log\n"
    out = []
    asked = Counter(target.questions for target in targets)
    not_settled = sum(1 for target in targets if target.settled is False)
    out.append(f"points asked of the solver: {len(targets)} in {len(trials)} trials"
               f" | points per trial: {sorted({sum(1 for t, _ in made if t is trial) for trial in trials})}")
    out.append("questions CaP-X asked for a point: "
               + ", ".join(f"{count} for {asked[count]}" for count in sorted(asked))
               + f" | points whose last answer still changed: {not_settled}")

    once = [target for target in targets if target.questions == 1 and target.previous is not None]
    if once:
        out.append("")
        out.append(f"points CaP-X asked for once, with a previous answer: {len(once)}")
        out.append("hand 1 mm or more off the point | answer's step over a joint's limit by more than "
                   f"{AT_LIMIT_WITHIN} rad | points")
        for off in (True, False):
            for over in (True, False):
                count = sum(1 for t in once if is_off(t.off) == off and (over_limit(t) > AT_LIMIT_WITHIN) == over)
                out.append(f"{str(off):<31} | {str(over):<58} | {count}")
        at = [t for t in once if abs(over_limit(t)) <= AT_LIMIT_WITHIN]
        below = [t for t in once if over_limit(t) < -AT_LIMIT_WITHIN]
        over = [t for t in once if over_limit(t) > AT_LIMIT_WITHIN]
        out.append(f"answers whose largest step is at a limit (within {AT_LIMIT_WITHIN} rad): {len(at)}"
                   f" | of them on the point: {sum(1 for t in at if not is_off(t.off))}")
        out.append(f"answers whose every step is below the limits: {len(below)}"
                   f" | of them on the point: {sum(1 for t in below if not is_off(t.off))}")
        if over:
            out.append(f"answers with a step over a limit: {len(over)}"
                       f" | hand beside the point {spread([beside_up(t.off)[0] for t in over])} mm"
                       f" | up or down {spread([abs(beside_up(t.off)[1]) for t in over], '{:g}')} mm"
                       f" | over the limit by {spread([over_limit(t) for t in over], '{:.4f}')} rad")
        else:
            out.append("answers with a step over a limit: 0")
        out.append(f"the same question repeated (comparison): on the point (below 1 mm) in "
                   f"{sum(1 for t in once if not is_off(t.repeated['off']))} of {len(once)}"
                   f" | settled within 15 questions in {sum(1 for t in once if t.repeated['settled'])}")
        out.append(f"the same question without a previous answer (comparison): on the point (below 1 mm) in "
                   f"{sum(1 for t in once if not is_off(t.alone['off']))} of {len(once)}")

    out.append("")
    out.append("by kind of move, the answer the arm was sent to 1 mm or more off the point:")
    width = max(len(kind) for kind in SOLVER_KINDS)
    for kind in SOLVER_KINDS:
        of_kind = [motion.target for _, motion in made if motion.kind == kind]
        if not of_kind:
            out.append(f"  {kind:<{width}}: no such move")
            continue
        off = [t for t in of_kind if is_off(t.off)]
        line = f"  {kind:<{width}}: {len(off)} of {len(of_kind)}"
        if off:
            line += (f" | beside {spread([beside_up(t.off)[0] for t in off])} mm,"
                     f" up or down {spread([beside_up(t.off)[1] for t in off], '{:+.1f}')} mm")
        line += f" | questions {spread([t.questions for t in of_kind], '{}')}"
        early = [after_default_questions(t) for t in of_kind]
        if all(one is not None for one in early):
            line += (f" | off after {DEFAULT_QUESTIONS} questions: {sum(1 for one in early if is_off(one))}"
                     f" of {len(early)}")
        out.append(line)

    out.append("")
    out.append("each trial's first point: trial | point asked, x, m | questions | the answer the arm was sent to: "
               "beside, up or down, mm")
    for trial in trials:
        first = next((motion.target for t, motion in made if t is trial), None)
        if first is None:
            continue
        beside, up = beside_up(first.off)
        out.append(f"  {trial.number if trial.number is not None else 'unfinished':>3} | {first.point[0]:.3f} "
                   f"| {first.questions:>2} | {beside:5.1f} {up:+5.1f}"
                   + (" (no previous answer: first question of the run)" if first.previous is None else ""))
    first_off = sum(1 for trial in trials
                    for first in [next((motion.target for t, motion in made if t is trial), None)]
                    if first is not None and is_off(first.off))
    out.append(f"first points 1 mm or more off: {first_off} of {len(trials)}")
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.strip().split("Usage:")[1].strip())
        return 2
    with open(argv[1], errors="replace") as log:
        trials = read_trials(log)
    sys.stdout.write(report(trials))
    return 0 if any(call.targets for trial in trials for call in trial.calls) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
