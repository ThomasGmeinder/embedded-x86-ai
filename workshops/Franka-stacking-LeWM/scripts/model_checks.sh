#!/usr/bin/env bash
# Runs the four held-out checks of a trained model (src/franka_lewm/model_checks.py) in
# the container, as a bounded job. It runs ON THE COMPUTER.
#
# usage: CHECKS_LIMIT_S=<s> CHECKS_FIRST_S=<s> CHECKS_BETWEEN_S=<s> \
#        model_checks.sh <run name> <epoch> <held-out dataset name> [arguments for franka_lewm.model_checks]
#   e.g. model_checks.sh franka_run1 3 franka_heldout
#
# The report is runs/model-checks-<run name>-<date>-<time>/model_checks.json; the job's
# exit status is 0 when all four checks passed, 1 when not all passed, 3 when they could
# not be run.
#
# The three limits are given by the caller, each derived from a measurement that the
# caller names (rule: measured time x 2): the whole job, the first progress line, and
# from one progress line to the next (one line per batch of 16 clips, and one per stage).
set -u
here="$(cd "$(dirname "$0")" && pwd)"
workshop="$(cd "$here/.." && pwd)"
if [ $# -lt 3 ]; then
    echo "usage: CHECKS_LIMIT_S=<s> CHECKS_FIRST_S=<s> CHECKS_BETWEEN_S=<s> $0 <run name> <epoch> <held-out dataset name> [arguments]"
    exit 2
fi
for variable in CHECKS_LIMIT_S CHECKS_FIRST_S CHECKS_BETWEEN_S; do
    if [ -z "${!variable:-}" ]; then echo "SETUP FAILURE: $variable is not set (a limit derived from a measurement)"; exit 3; fi
done
run="$1"; epoch="$2"; heldout="$3"; shift 3
weights="$workshop/data/checkpoints/$run/weights_epoch_$epoch.pt"
if [ ! -f "$weights" ]; then echo "SETUP FAILURE: $weights does not exist"; exit 3; fi
if [ ! -f "$workshop/data/datasets/$heldout.h5" ]; then
    echo "SETUP FAILURE: the dataset $workshop/data/datasets/$heldout.h5 does not exist"; exit 3
fi
echo "model checks of $run, epoch $epoch, on $heldout; time limit $CHECKS_LIMIT_S s, first progress line within $CHECKS_FIRST_S s, then every $CHECKS_BETWEEN_S s"
exec "$here/run_in_container.sh" "model-checks-$run" "$CHECKS_LIMIT_S" "$CHECKS_FIRST_S" "$CHECKS_BETWEEN_S" \
    python3 -u -m franka_lewm.model_checks --run "$run" --epoch "$epoch" --heldout "$heldout" "$@"
