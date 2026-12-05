#!/usr/bin/env bash
# Builds the workshop image franka-lewm:latest from ryzerdocker:latest
# (docker/franka_lewm.Dockerfile), as a bounded job (scripts/job.sh).
# It runs ON THE COMPUTER. ryzerdocker:latest is read, not changed.
#
# The build downloads stable-worldmodel from GitHub and about 48 packages from
# PyPI, so it uses the computer's network (--network=host, the way the probes
# of 2026-12-05 did).
#
# Measured on 2026-12-05 (runs/build-image-20261205-143742/job.log): 208 s in
# all; the clone 91.5 s, the package install 76.2 s, the build check 12.7 s,
# the export of the image 26.3 s.
# Time limit 416 s = 2 x 208 s. Progress lines are docker's own step lines
# ("#7 [3/8] RUN ..."); the longest step is the clone, hence 183 s (2 x 91.5 s)
# from one to the next. docker printed its first step line within the first
# second; the bound for it is 60 s.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
workshop="$(cd "$here/.." && pwd)"

echo "================ readiness check ================"
if ! docker image inspect ryzerdocker:latest >/dev/null 2>&1; then
    echo "SETUP FAILURE: the base image ryzerdocker:latest does not exist (it is built in the workshop franka-capx-gap)"; exit 3
fi
for file in franka_lewm.Dockerfile patch_lewm_train.py build_check.py; do
    if [ ! -f "$workshop/docker/$file" ]; then echo "SETUP FAILURE: docker/$file is missing"; exit 3; fi
done
echo "base image ryzerdocker:latest is there ($(docker image inspect ryzerdocker:latest --format '{{.Id}}' | cut -c8-19))"

exec "$here/job.sh" --name build-image --limit 416 --first 60 --between 183 --progress '^#[0-9]+ (\[|DONE|naming|exporting)' -- \
    docker build --network=host --progress=plain -t franka-lewm:latest \
        -f "$workshop/docker/franka_lewm.Dockerfile" "$workshop/docker"
