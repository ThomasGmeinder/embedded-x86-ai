#!/usr/bin/env bash
# The container side of scripts/train.sh: the launch gates, then stable-worldmodel's own
# training script (/opt/stable-worldmodel/scripts/train/lewm.py, patched in the image build
# by docker/patch_lewm_train.py). The cheap gates run first; the training does not start
# unless all three pass.
#
# usage (in the container, through scripts/in_container.sh):
#   train_in_container.sh <run name> <dataset name> <epochs> <clips in the gradients gate> [training overrides]
#
# The list of overrides is built once, here, and handed to the gradients gate and to the
# training, so that both use the same configuration.
set -u
if [ $# -lt 4 ]; then echo "usage: $0 <run name> <dataset name> <epochs> <clips in the gradients gate> [training overrides]"; exit 2; fi
run="$1"; dataset="$2"; epochs="$3"; gate_clips="$4"; shift 4

overrides=(
    "hydra.searchpath=[file:///workshop/config]"
    "data=franka_stack"
    "data.dataset.name=$dataset.h5"
    "trainer.max_epochs=$epochs"
    "output_model_name=$run"
    "subdir=$run"
    "$@"
)

echo "[progress] gate 1 of 3: the dataset's record of passed checks"
python3 -u -m franka_lewm.train_gates dataset --name "$dataset" || { echo "LAUNCH STOPPED: gate 1 (dataset)"; exit 4; }

echo "[progress] gate 2 of 3: LayerNorm gradients (the stock module must be wrong, the replacement right)"
python3 -u -m franka_lewm.train_gates layernorm || { echo "LAUNCH STOPPED: gate 2 (LayerNorm)"; exit 4; }

echo "[progress] gate 3 of 3: gradients of one batch of $gate_clips clips, processor against graphics processor"
python3 -u -m franka_lewm.train_gates gradients --batch "$gate_clips" -- "${overrides[@]}" \
    || { echo "LAUNCH STOPPED: gate 3 (gradients)"; exit 4; }

echo "[progress] all gates passed; starting the training script"
# The script's working folder is this run's folder, so hydra's own record of the run
# (the composed configuration and the overrides) is kept with the run's log.
exec python3 -u /opt/stable-worldmodel/scripts/train/lewm.py "${overrides[@]}" "hydra.run.dir=/workshop/run/hydra"
