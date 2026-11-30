# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

"""Fit the twin's motor parameters to a session recorded beside the real arm.

``./run_pipeline.sh --with-twin`` leaves a recording of what the controller
commanded, what the real arm did and what the twin did. This finds the motor
parameters with which the twin, given the same commands, follows the real arm
most closely, and then judges them on motion they were not fitted to:

    python -m so101_sim.fit logs/shadow/A.npz --validate logs/shadow/B.npz
    python -m so101_sim.fit logs/shadow/A.npz          # last 30% of A is held out

It proposes. Nothing is written into ``models/so101.xml``. The proposal is a
JSON file that ``sim.shadow.params`` in ``config/pipeline.yaml`` can name, so
the next ``--with-twin`` session runs the twin with it and shows the new gap.

Method: per joint that moved, the motor parameters
(:data:`so101_sim.shadow.MOTOR_PARAMS`: position gain, torque limit, damping,
friction and rotor inertia) are scaled between a tenth and ten times the
model's value, and one command delay is shared by all joints. Different
parameter sets can give nearly the same motion, so a proposal is judged by
the gap it leaves on held-out motion, not by its values. The cost is the squared difference
between the twin's and the real arm's joint positions over the whole session,
with the twin replayed by :func:`so101_sim.shadow.replay`. The parameters are
found by bounded nonlinear least squares (SciPy's trust-region method), once
for each command delay from 0 to 60 ms in steps of 10 ms, and the delay that
leaves the smallest gap is proposed. This is the approach of MuJoCo's
``mujoco.sysid`` toolbox, which needs packages this workshop does not install.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from so101_sim.shadow import (
    ARM_JOINTS,
    MOTOR_PARAMS,
    MOVED_RAD,
    Recording,
    format_report,
    gap_report,
    load_model,
    motor_params,
    replay,
)

# Each parameter may go from a tenth of the model's value to ten times it.
FACTOR = (0.1, 10.0)
# The longest command delay allowed. Three controller cycles at 50 Hz.
MAX_DELAY_S = 0.06
# The command delays tried: every half controller cycle up to MAX_DELAY_S.
DELAY_GRID_S = 0.01
# A slope is taken over this share of the model's parameter, either side.
SLOPE_OVER = 0.01
# Of a single recording, this share fits and the rest judges.
FIT_SHARE = 0.7


@dataclass
class Proposal:
    """Motor parameters for the joints that moved, and the command delay."""

    params: dict[str, dict[str, float]]
    delay_s: float
    model: dict[str, dict[str, float]]  # what the twin's model has for the same joints
    skipped: tuple[str, ...]  # joints whose command moved less than MOVED_RAD


def _moved(recording: Recording, joints) -> list[str]:
    return [j for j in joints if float(np.ptp(recording.command[:, recording.column(j)])) >= MOVED_RAD]


def fit(recording: Recording, joints=ARM_JOINTS, max_delay_s: float = MAX_DELAY_S) -> Proposal:
    """The motor parameters and delay that make the twin follow ``recording.real``."""
    from scipy.optimize import least_squares

    moved = _moved(recording, joints)
    if not moved:
        raise ValueError(
            f"no joint's command moved {math.degrees(MOVED_RAD):.0f} degrees in this recording: nothing to fit"
        )
    model = load_model()
    base = motor_params(model, moved)
    columns = [recording.column(joint) for joint in moved]
    real = recording.real[:, columns]

    def params_at(x: np.ndarray) -> dict[str, dict[str, float]]:
        """Each variable is a parameter's value as a multiple of the model's."""
        scale = np.asarray(x, float).reshape(len(moved), len(MOTOR_PARAMS))
        return {
            joint: {name: base[joint][name] * float(scale[row, col]) for col, name in enumerate(MOTOR_PARAMS)}
            for row, joint in enumerate(moved)
        }

    def residual(x: np.ndarray, delay_s: float) -> np.ndarray:
        return (replay(recording, model, params_at(x), delay_s)[:, columns] - real).ravel()

    def slopes(x: np.ndarray, delay_s: float) -> np.ndarray:
        """How the twin's motion changes with each parameter, over 1% either side.

        The motion is not smooth in a parameter on a small scale: a motor
        enters or leaves its torque limit, a joint sticks or slips. SciPy's
        own difference uses a step near 1e-8. With 0.1% on one side the fit of
        the stand-in arm in tests/sim/test_shadow.py stopped at 0.58 degrees
        rms, with 1% either side at 0.07 (measured 2026-11-30).
        """
        out = np.empty((len(real.ravel()), len(x)))
        for index in range(len(x)):
            above, below = x.copy(), x.copy()
            above[index] += SLOPE_OVER
            below[index] -= SLOPE_OVER
            out[:, index] = (residual(above, delay_s) - residual(below, delay_s)) / (2.0 * SLOPE_OVER)
        return out

    # A soft motor and a stiff motor behind a longer delay look alike over
    # part of a motion: with the delay as one more variable, the solver settles
    # on whichever pair is nearer its start. So the motors are fitted once for
    # every delay on a grid, each time from the model's parameters, and the
    # delay with the smallest remaining gap is the one proposed.
    step = float(model.opt.timestep)
    grid = np.arange(0, int(round(max_delay_s / DELAY_GRID_S)) + 1) * DELAY_GRID_S
    best = None
    for delay_s in (round(float(delay) / step) * step for delay in grid):
        solved = least_squares(
            residual, np.ones(len(moved) * len(MOTOR_PARAMS)), jac=slopes, args=(delay_s,),
            method="trf", bounds=FACTOR,
        )
        left = math.degrees(float(np.sqrt(np.mean(np.square(solved.fun)))))
        print(f"  command delay {delay_s * 1000.0:3.0f} ms: remaining gap {left:.3f} degrees rms", flush=True)
        if best is None or solved.cost < best[0].cost:
            best = (solved, delay_s)
    solved, delay_s = best
    return Proposal(
        params=params_at(solved.x), delay_s=delay_s, model=base,
        skipped=tuple(joint for joint in joints if joint not in moved),
    )


def judge(recording: Recording, proposal: Proposal, joints=ARM_JOINTS) -> tuple[dict, dict]:
    """The gap on ``recording`` with the model's parameters, and with the proposal's."""
    before = gap_report(recording, replay(recording, load_model()), joints)
    after = gap_report(recording, replay(recording, load_model(), proposal.params, proposal.delay_s), joints)
    return before, after


def better(before: dict, after: dict, joints) -> bool:
    """The summed squared gap over ``joints`` is smaller with the proposal."""
    return sum(after[j]["gap_rms"] ** 2 for j in joints) < sum(before[j]["gap_rms"] ** 2 for j in joints)


def save_proposal(path, proposal: Proposal, before: dict, after: dict, adopted: bool, fitted_on, judged_on) -> Path:
    """Write the proposal where ``sim.shadow.params`` can name it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "fitted_on": str(fitted_on),
        "judged_on": str(judged_on),
        "reduces_the_gap_on_held_out_motion": adopted,
        "delay_s": proposal.delay_s,
        "joints": proposal.params,
        "model": proposal.model,
        "not_fitted": list(proposal.skipped),
        "held_out_gap_rms_deg": {
            joint: {"model": math.degrees(before[joint]["gap_rms"]), "proposal": math.degrees(after[joint]["gap_rms"])}
            for joint in before
        },
    }
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return path


def load_proposal(path) -> tuple[dict[str, dict[str, float]], float]:
    """``(motor parameters, command delay)`` of a proposal file."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    return doc["joints"], float(doc["delay_s"])


def format_proposal(proposal: Proposal) -> str:
    lines = ["joint                parameter        model    proposed   x model"]
    for joint, values in proposal.params.items():
        for name in MOTOR_PARAMS:
            was = proposal.model[joint][name]
            lines.append(f"{joint:<20} {name:<12} {was:10.4f}  {values[name]:10.4f}  {values[name] / was:8.2f}")
    lines.append(f"command delay: {proposal.delay_s * 1000.0:.0f} ms")
    if proposal.skipped:
        lines.append("not fitted (the command moved too little): " + ", ".join(proposal.skipped))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit the twin's motor parameters to a --with-twin recording")
    parser.add_argument("recording", help="the session to fit, logs/shadow/*.npz")
    parser.add_argument("--validate", default=None, help="another session, to judge the fit on (default: the last 30%% of the recording)")
    parser.add_argument("--out", default=None, help="the proposal file (default: the recording's name with .fit.json)")
    args = parser.parse_args()

    whole = Recording.load(args.recording)
    if args.validate:
        train, held, judged_on = whole, Recording.load(args.validate), args.validate
    else:
        cut = int(len(whole) * FIT_SHARE)
        train, held = whole.part(0, cut), whole.part(cut, len(whole))
        judged_on = f"{args.recording} (last {100 - int(FIT_SHARE * 100)}%)"
    print(f"Fitting on {len(train)} controller cycles ({train.t[-1] - train.t[0]:.1f} s)...", flush=True)
    proposal = fit(train)
    print(format_proposal(proposal))

    judged = _moved(held, proposal.params)
    if not judged:
        raise SystemExit(
            f"None of the fitted joints moved in {judged_on}: the proposal cannot be judged. "
            "Record a second session and pass it with --validate."
        )
    before, after = judge(held, proposal, judged)
    adopted = better(before, after, judged)
    print(f"\nHeld-out motion ({judged_on}), with the model's parameters:")
    print(format_report(before))
    print("\nThe same motion, with the proposal:")
    print(format_report(after))
    out = save_proposal(
        args.out or Path(args.recording).with_suffix(".fit.json"),
        proposal, before, after, adopted, args.recording, judged_on,
    )
    if adopted:
        print(f"\nThe proposal reduces the gap on motion it was not fitted to. Written to {out}.")
        print("To run the twin with it: set sim.shadow.params to that path in config/pipeline.yaml.")
    else:
        print(f"\nThe proposal does NOT reduce the gap on held-out motion. Do not use it. Written to {out} for the record.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
