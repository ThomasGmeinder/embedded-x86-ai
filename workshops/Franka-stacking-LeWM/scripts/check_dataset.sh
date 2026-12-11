#!/usr/bin/env bash
# Runs every gate of src/franka_lewm/dataset_checks.py on a recorded dataset, in
# the container, as a bounded job. It runs ON THE COMPUTER.
#
# usage: check_dataset.sh <dataset name> <episodes in the file> [arguments for franka_lewm.dataset_checks]
#   e.g. check_dataset.sh franka_smoke 20
#        OTHER_EPISODES=700 check_dataset.sh franka_heldout 70 --other franka_train
# The report (report.json, hand_map.png, contact_sheet.png, three videos) is in
# the run's folder runs/check-<name>-<date>-<time>/; the record that says
# whether the file passed is data/datasets/<name>.checks.json.
#
# Limits, from a measurement (rule: measured time x 2):
#   runs/check-franka_smoke-20261205-151721/job.log, 20 episodes of 300 steps,
#   38 s in all: 20.06 s for replaying the actions (1.0 s per episode), 4.93 s
#   for the pictures in the second process (about 2 s to start it, 0.15 s per
#   episode), 5.11 s for the ten expert trials, 0.19 s for the layout, 0.29 s
#   for the coverage; the rest, about 8 s, is the start and end of the
#   container, the scene, the contact sheet and the videos.
#   projection           16 s + episodes x 1.2 s + other file's episodes x 0.015 s
#   job limit            2 x projection
#   first progress line  2 x 6 s (start of the container, as in collect.sh)
#   between two lines    the longest gap is reading the small columns for the
#                        layout: 10.05 s for 700 episodes
#                        (runs/check-franka_train-20261205-161544/job.log), so
#                        1.5 s per 100 episodes, plus 3 s for the scene or the
#                        second process; 2 x that, and not less than 10 s.
#                        With --other, the layout also reads the small columns
#                        of the other file before its next line, so the other
#                        file's episodes count too: OTHER_EPISODES=<n> has to be
#                        given. (Without it, the check of 70 held-out episodes
#                        against the 700 training episodes was stopped as
#                        stalled after its 10 s bound:
#                        runs/check-franka_heldout-20261205-162934/job.log.)
set -u
here="$(cd "$(dirname "$0")" && pwd)"
if [ $# -lt 2 ]; then echo "usage: [OTHER_EPISODES=<n>] $0 <dataset name> <episodes in the file> [arguments for franka_lewm.dataset_checks]"; exit 2; fi
name="$1"; episodes="$2"; shift 2
case "$episodes" in ''|*[!0-9]*) echo "check_dataset.sh: <episodes in the file> must be a whole number"; exit 2 ;; esac
other_episodes=0
for argument in "$@"; do
    if [ "$argument" = "--other" ]; then
        other_episodes="${OTHER_EPISODES:-}"
        case "$other_episodes" in ''|*[!0-9]*) echo "SETUP FAILURE: with --other, OTHER_EPISODES=<episodes in the other file> has to be given (a whole number)"; exit 3 ;; esac
    fi
done
read_episodes=$(( episodes + other_episodes ))
projection=$(( 16 + (episodes * 12 + 9) / 10 + (other_episodes * 15 + 999) / 1000 ))
between=$(( 2 * (3 + (read_episodes * 15 + 999) / 1000) ))
if [ "$between" -lt 10 ]; then between=10; fi
echo "projection: $projection s for $episodes episodes; time limit $(( 2 * projection )) s; a progress line at least every $between s"
exec "$here/run_in_container.sh" "check-$name" "$(( 2 * projection ))" 12 "$between" \
    python3 -u -m franka_lewm.dataset_checks --name "$name" "$@"
