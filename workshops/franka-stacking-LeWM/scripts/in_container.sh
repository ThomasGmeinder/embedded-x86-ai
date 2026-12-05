#!/usr/bin/env bash
# The container side of scripts/run_in_container.sh: checks what the command
# needs, runs it, and hands the files it wrote back to the user of the computer
# (the container runs as root).
#
# The command runs in /workshop/run, the folder of this run
# (runs/<job name>-<date>-<time> on the computer, named by JOB_RUN).
set -u
fail() { echo "SETUP FAILURE (container): $*"; exit 3; }

[ "${PYTORCH_CUDA_ALLOC_CONF:-}" = "expandable_segments:False" ] \
    || fail "PYTORCH_CUDA_ALLOC_CONF is not expandable_segments:False (training would run out of graphics memory)"
[ "${STABLEWM_HOME:-}" = /workshop/data ] || fail "STABLEWM_HOME is not /workshop/data"
[ -d /workshop/src/franka_lewm ] || fail "/workshop/src/franka_lewm is missing"
[ -w /workshop/data ] || fail "/workshop/data cannot be written"
[ -n "${JOB_RUN:-}" ] || fail "JOB_RUN is not set"
run_folder="/workshop/runs/$JOB_RUN"
[ -d "$run_folder" ] || fail "the run folder $run_folder is missing"
ln -sfn "$run_folder" /workshop/run
mkdir -p /workshop/data/datasets /workshop/data/checkpoints

hand_back() {
    chown -R "${HOST_UID:-0}:${HOST_GID:-0}" "$run_folder" /workshop/data 2>/dev/null
}
trap hand_back EXIT

cd /workshop/run || fail "cannot enter $run_folder"
"$@"
