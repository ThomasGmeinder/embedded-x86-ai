#!/usr/bin/env bash
# Runs the planner evaluation (src/franka_lewm/plan_eval.py: four rungs, each with a
# random policy, the replayed recording, the scripted expert and LeWM) in the container,
# as a bounded job. It runs ON THE COMPUTER.
#
# usage: EVAL_LIMIT_S=<s> EVAL_FIRST_S=<s> EVAL_BETWEEN_S=<s> \
#        plan_eval.sh <job name> <held-out dataset name> [arguments for franka_lewm.plan_eval]
#   e.g. plan_eval.sh run1 franka_heldout --run franka_run1 --epoch 3 --videos 2
#        plan_eval.sh baselines franka_heldout --policies random,recorded,scripted
#
# The report is runs/plan-eval-<job name>-<date>-<time>/plan_eval.json, videos are in
# videos/ next to it. The job's exit status says whether the evaluation ran (0), not how
# many trials succeeded.
#
# The three limits are given by the caller, each derived from a measurement that the
# caller names (rule: measured time x 2): the whole job, the first progress line, and
# from one progress line to the next (one line per trial, and one per stage).
set -u
here="$(cd "$(dirname "$0")" && pwd)"
workshop="$(cd "$here/.." && pwd)"
if [ $# -lt 2 ]; then
    echo "usage: EVAL_LIMIT_S=<s> EVAL_FIRST_S=<s> EVAL_BETWEEN_S=<s> $0 <job name> <held-out dataset name> [arguments]"
    exit 2
fi
for variable in EVAL_LIMIT_S EVAL_FIRST_S EVAL_BETWEEN_S; do
    if [ -z "${!variable:-}" ]; then echo "SETUP FAILURE: $variable is not set (a limit derived from a measurement)"; exit 3; fi
done
job="$1"; heldout="$2"; shift 2
if [ ! -f "$workshop/data/datasets/$heldout.h5" ]; then
    echo "SETUP FAILURE: the dataset $workshop/data/datasets/$heldout.h5 does not exist"; exit 3
fi
echo "planner evaluation $job on $heldout; time limit $EVAL_LIMIT_S s, first progress line within $EVAL_FIRST_S s, then every $EVAL_BETWEEN_S s"
exec "$here/run_in_container.sh" "plan-eval-$job" "$EVAL_LIMIT_S" "$EVAL_FIRST_S" "$EVAL_BETWEEN_S" \
    python3 -u -m franka_lewm.plan_eval --heldout "$heldout" "$@"
