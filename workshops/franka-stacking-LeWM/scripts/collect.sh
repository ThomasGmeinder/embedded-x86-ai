#!/usr/bin/env bash
# Records a dataset of scripted episodes (src/franka_lewm/collect.py) in the
# container, as a bounded job. It runs ON THE COMPUTER.
#
# usage: collect.sh <dataset name> <episodes> <first seed> [arguments for franka_lewm.collect]
#   e.g. collect.sh franka_smoke 20 5000 --overwrite
# The file is data/datasets/<dataset name>.h5 (45.9 MB per episode of 300 steps).
#
# Limits, from measurements (rule: measured time x 2):
#   runs/collect-unit-20261205-145910/job.log: one episode of 300 steps took
#   1.3 s (4.4 ms per step for simulation, expert and picture, 0.1 ms per step
#   for writing); the job took 7 s, so 5.7 s are start and end of the container.
#   An episode that first picks a cube up unrecorded is the slowest kind:
#   1.26 s without pictures in the tests (runs/tests-20261205-145823), about
#   2 s with them.
#   job limit            2 x (6 s + episodes x 1.35 s)
#   first progress line  2 x 6 s
#   between episodes     2 x 2 s
set -u
here="$(cd "$(dirname "$0")" && pwd)"
if [ $# -lt 3 ]; then echo "usage: $0 <dataset name> <episodes> <first seed> [arguments for franka_lewm.collect]"; exit 2; fi
name="$1"; episodes="$2"; first_seed="$3"; shift 3
case "$episodes" in ''|*[!0-9]*) echo "collect.sh: <episodes> must be a whole number"; exit 2 ;; esac
limit=$(( 2 * (6 + (episodes * 135 + 99) / 100) ))
echo "projection: $(( 6 + (episodes * 135 + 99) / 100 )) s for $episodes episodes; time limit $limit s"
exec "$here/run_in_container.sh" "collect-$name" "$limit" 12 4 \
    python3 -u -m franka_lewm.collect --name "$name" --episodes "$episodes" --first-seed "$first_seed" "$@"
