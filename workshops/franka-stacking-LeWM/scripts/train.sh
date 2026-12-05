#!/usr/bin/env bash
# Trains LeWM on a recorded dataset in the container, as a bounded job: the three launch
# gates (scripts/train_in_container.sh), then stable-worldmodel's own training script.
# It runs ON THE COMPUTER.
#
# usage: TRAIN_LIMIT_S=<s> TRAIN_FIRST_S=<s> TRAIN_BETWEEN_S=<s> \
#        train.sh <run name> <dataset name> <epochs> <clips in the gradients gate> [training overrides]
#   e.g. train.sh franka_smoke_e1 franka_smoke 1 128 +progress_every=10
#
# The weights of every epoch go to data/checkpoints/<run name>/weights_epoch_<n>.pt, the
# run's configuration to data/checkpoints/<run name>/config.yaml, the log to
# runs/train-<run name>-<date>-<time>/job.log.
#
# The three limits are given by the caller, each derived from a measurement that the
# caller names (rule: measured time x 2): the time limit of the whole job, the bound for
# the first progress line, and the bound from one progress line to the next. The training
# prints a progress line every 50 steps (or every `+progress_every=<n>` steps) and during
# validation; the gates print one line per stage.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
workshop="$(cd "$here/.." && pwd)"
if [ $# -lt 4 ]; then
    echo "usage: TRAIN_LIMIT_S=<s> TRAIN_FIRST_S=<s> TRAIN_BETWEEN_S=<s> $0 <run name> <dataset name> <epochs> <clips in the gradients gate> [training overrides]"
    exit 2
fi
for variable in TRAIN_LIMIT_S TRAIN_FIRST_S TRAIN_BETWEEN_S; do
    if [ -z "${!variable:-}" ]; then echo "SETUP FAILURE: $variable is not set (a limit derived from a measurement)"; exit 3; fi
done
run="$1"; dataset="$2"; epochs="$3"; gate_clips="$4"; shift 4
for number in "$epochs" "$gate_clips"; do
    case "$number" in ''|*[!0-9]*) echo "train.sh: <epochs> and <clips in the gradients gate> must be whole numbers"; exit 2 ;; esac
done
if [ ! -f "$workshop/data/datasets/$dataset.h5" ]; then
    echo "SETUP FAILURE: the dataset $workshop/data/datasets/$dataset.h5 does not exist"; exit 3
fi
if [ -e "$workshop/data/checkpoints/$run" ]; then
    echo "SETUP FAILURE: data/checkpoints/$run exists already. A run of that name would continue from it or replace its weights; choose a new run name."
    exit 3
fi
echo "training run $run: dataset $dataset, $epochs epochs; time limit $TRAIN_LIMIT_S s, first progress line within $TRAIN_FIRST_S s, then every $TRAIN_BETWEEN_S s"
exec "$here/run_in_container.sh" "train-$run" "$TRAIN_LIMIT_S" "$TRAIN_FIRST_S" "$TRAIN_BETWEEN_S" \
    bash /workshop/scripts/train_in_container.sh "$run" "$dataset" "$epochs" "$gate_clips" "$@"
