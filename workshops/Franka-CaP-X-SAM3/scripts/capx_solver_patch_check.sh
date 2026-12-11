#!/usr/bin/env bash
# Tests CaP-X's own goto_pose with this workshop's patch
# (issues/capx-goto-pose-repeat-solver.patch) inside the Ryzers image, before
# any robot run is made with it. It runs ON THE COMPUTER and starts one
# container, in which capx_solver_patch_in_ryzers.sh applies the patch to
# CaP-X and runs capx_patched_goto_pose_check.py. No simulator, no model and
# no server is started. The container is removed when it ends (Ryzers starts
# it with "docker run --rm"), so the image stays as built.
#
# Usage:
#   scripts/capx_solver_patch_check.sh [time limit in seconds, default 18]
#
# The default limit: a container that imported CaP-X's control module and
# called goto_pose with a stand-in solver took 7.0 s inside the container on
# 6 December 2026 (/tmp/capx-probe-1416.log, "PROBE whole probe") and about
# 9 s with the container's start; limit = 9 x 2.
#
# The log goes to runs/<run name>/container.log in this workshop folder. The
# exit status is the tests' own, or 8 when the time limit was passed.
set -u

here="$(cd "$(dirname "$0")" && pwd)"
ryzers_folder="$(cd "$here/../third_party/Ryzers" && pwd)" || exit 3
limit="${1:-18}"
case "$limit" in
    ''|*[!0-9]*) echo "usage: $0 [time limit in seconds, default 18]"; exit 2 ;;
esac
patch="$here/../issues/capx-goto-pose-repeat-solver.patch"
for file in "$patch" "$here/capx_solver_patch_in_ryzers.sh" "$here/capx_patched_goto_pose_check.py"; do
    if [ ! -f "$file" ]; then echo "SETUP FAILURE: $file is missing"; exit 3; fi
done
if [ -n "$(docker ps -q --filter ancestor=ryzerdocker)" ]; then
    echo "SETUP FAILURE: a container of the image ryzerdocker is already running"
    exit 3
fi
run="capx-solver-patch-check-$(date +%Y%m%d-%H%M%S)"
logs="$here/../runs/$run"
mkdir -p "$logs" || exit 3
cp "$here/capx_solver_patch_in_ryzers.sh" "$here/capx_patched_goto_pose_check.py" "$patch" "$ryzers_folder/llamacpp_cache/" || exit 3
echo "run:        $run"
echo "patch:      issues/${patch##*/}, sha256 $(sha256sum "$patch" | cut -d' ' -f1)"
echo "time limit: $limit s"
echo "log:        runs/$run/container.log"
cd "$ryzers_folder" || exit 3
date +started-%H:%M:%S
start_s=$(date +%s)
timeout --foreground --kill-after=30 "$limit" ../../.venv-ryzers/bin/ryzers run --name ryzerdocker \
    "bash /root/.cache/capx_solver_patch_in_ryzers.sh test" 2>&1 | tee "$logs/container.log"
code="${PIPESTATUS[0]}"
elapsed=$(( $(date +%s) - start_s ))
date +ended-%H:%M:%S
if [ "$code" -eq 124 ] || { [ "$code" -eq 137 ] && [ "$elapsed" -ge $((limit - 1)) ]; }; then
    echo "TIME LIMIT: the tests passed their $limit s limit and are reported as failed"
    docker ps -q --filter ancestor=ryzerdocker | xargs -r docker kill >/dev/null
    code=8
fi
echo "run $run ended after $elapsed s with exit status $code"
exit "$code"
