#!/usr/bin/env bash
# Checks that CaP-X's goto_pose is as released in this image and, when asked,
# applies this workshop's one change to CaP-X itself: when goto_pose has no
# previous answer of its inverse-kinematics solver, it gives the solver the
# joints the arm holds, and it asks the solver again until the answer no
# longer changes (issues/capx-goto-pose-repeat-solver.patch).
# It runs INSIDE the image that `ryzers build capx llamacpp` makes.
#
# The change is made in the running container only. Ryzers starts the
# container with "docker run --rm" and mounts nothing over /ryzers/cap-x/capx
# (third_party/Ryzers/ryzers.run.ryzerdocker.sh), so the change is gone when
# the container ends and the image stays as built.
#
# Usage (the host scripts copy this file and the patch to llamacpp_cache,
# which Ryzers maps to /root/.cache):
#   bash /root/.cache/capx_solver_patch_in_ryzers.sh check
#       Exit status 0 when CaP-X's control.py and common.py (which holds the
#       repeat function the patch calls) are unchanged against the commit
#       CaP-X is checked out at; otherwise "SETUP FAILURE" and exit status 3.
#       Every run of the cube stacking scripts starts with it.
#   bash /root/.cache/capx_solver_patch_in_ryzers.sh apply
#       The check, then "git apply --check" and "git apply" of the patch,
#       then the patch's checksum and "git diff --stat" for the log.
#   bash /root/.cache/capx_solver_patch_in_ryzers.sh test
#       apply, then the tests of the patched goto_pose itself
#       (capx_patched_goto_pose_check.py), which need no simulator and no
#       server.
set -u

capx=/ryzers/cap-x
patch=/root/.cache/capx-goto-pose-repeat-solver.patch
check_file=/root/.cache/capx_patched_goto_pose_check.py
files="capx/integrations/franka/control.py capx/integrations/franka/common.py"
mode="${1:-}"
case "$mode" in
    check|apply|test) ;;
    *) echo "usage: $0 <check|apply|test>"; exit 2 ;;
esac

if ! command -v git >/dev/null; then echo "SETUP FAILURE: git is not in the image"; exit 3; fi
# shellcheck disable=SC2086  # the two file names are meant as two words
changed="$(git -C "$capx" status --short -- $files)" \
    || { echo "SETUP FAILURE: git cannot read the state of $capx"; exit 3; }
if [ -n "$changed" ]; then
    echo "SETUP FAILURE: CaP-X's goto_pose is not as released in this image; changed against commit $(git -C "$capx" rev-parse --short HEAD):"
    echo "$changed"
    exit 3
fi
echo "CaP-X's goto_pose:   as released (control.py and common.py unchanged against commit $(git -C "$capx" rev-parse --short HEAD))"
[ "$mode" = check ] && exit 0

if [ ! -f "$patch" ]; then echo "SETUP FAILURE: $patch is missing"; exit 3; fi
git -C "$capx" apply --check "$patch" || { echo "SETUP FAILURE: ${patch##*/} does not apply to CaP-X in this image"; exit 3; }
git -C "$capx" apply "$patch" || { echo "SETUP FAILURE: ${patch##*/} could not be applied"; exit 3; }
echo "CaP-X's goto_pose:   now changed in this container by ${patch##*/}, sha256 $(sha256sum "$patch" | cut -d' ' -f1)"
# Without a pager: the container has a terminal, and a pager could wait for a key.
# shellcheck disable=SC2086
git -C "$capx" --no-pager diff --stat -- $files
[ "$mode" = apply ] && exit 0

if [ ! -f "$check_file" ]; then echo "SETUP FAILURE: $check_file is missing"; exit 3; fi
cd /root/.cache || exit 3
python3 -m unittest -v capx_patched_goto_pose_check
