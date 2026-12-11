#!/usr/bin/env bash
# Runs one command in a fresh container of the workshop image, as a bounded job
# (scripts/job.sh: tmux session, live log, exit file, time limit, stall watcher).
# It runs ON THE COMPUTER.
#
# The container gets the graphics processor, no network (nothing in the
# workshop downloads at run time), and these folders of the workshop:
#   src, tests, config, scripts   read-only at /workshop/...
#   data                          at /workshop/data (datasets and trained weights)
#   runs/<this run>               at /workshop/run  (reports of this run)
#
# usage: run_in_container.sh [--progress REGEX] <job name> <time limit s> <first s> <between s> <command...>
#   <first s> / <between s>: bounds for the job's first progress line and from
#   one progress line to the next (a line that begins with "[progress]", or
#   that matches --progress).
set -u
here="$(cd "$(dirname "$0")" && pwd)"
workshop="$(cd "$here/.." && pwd)"
image=franka-lewm:latest

progress='^\[progress\]'
if [ "${1:-}" = --progress ]; then progress="$2"; shift 2; fi
if [ $# -lt 5 ]; then
    echo "usage: $0 [--progress REGEX] <job name> <time limit s> <first s> <between s> <command...>"; exit 2
fi
name="$1"; limit="$2"; first="$3"; between="$4"; shift 4

echo "================ readiness check ================"
if ! docker image inspect "$image" >/dev/null 2>&1; then
    echo "SETUP FAILURE: the image $image does not exist; build it with scripts/build_image.sh"; exit 3
fi
running="$(docker ps --format '{{.Names}} ({{.Image}})')"
if [ -n "$running" ]; then
    echo "SETUP FAILURE: a container is already running; one graphics job at a time:"; echo "$running"; exit 3
fi
for device in /dev/kfd /dev/dri; do
    if [ ! -e "$device" ]; then echo "SETUP FAILURE: $device is missing (the graphics processor)"; exit 3; fi
done
mkdir -p "$workshop/data" "$workshop/runs" || exit 3
if [ "$(stat -f -c %T "$workshop/data")" = tmpfs ]; then
    echo "SETUP FAILURE: $workshop/data is in memory (tmpfs); the dataset must be on disk"; exit 3
fi
for folder in src tests config scripts; do
    if [ ! -d "$workshop/$folder" ]; then echo "SETUP FAILURE: $workshop/$folder is missing"; exit 3; fi
done
echo "image $image is there, no container is running, the graphics devices exist, data/ is on disk ($(df -h --output=avail "$workshop/data" | tail -n 1 | tr -d ' ') free)"

container="franka-lewm-$name-$$"
# The run folder is made by job.sh, which exports its name as JOB_RUN; the
# container gets runs/ and that name ("-e JOB_RUN" hands the variable through).
exec "$here/job.sh" --name "$name" --limit "$limit" --first "$first" --between "$between" --progress "$progress" \
    --diagnose "docker top $container -eo pid,stat,pgid,etimes,args" \
    --stop "docker kill $container" -- \
    docker run --rm --init --name "$container" \
        --network=none --ipc=host --shm-size 16G \
        --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined \
        --group-add video --group-add render \
        -e MUJOCO_GL=egl -e PYOPENGL_PLATFORM=egl \
        -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" -e JOB_RUN \
        -v /etc/localtime:/etc/localtime:ro \
        -v "$workshop/src:/workshop/src:ro" -v "$workshop/tests:/workshop/tests:ro" \
        -v "$workshop/config:/workshop/config:ro" -v "$workshop/scripts:/workshop/scripts:ro" \
        -v "$workshop/data:/workshop/data" -v "$workshop/runs:/workshop/runs" \
        "$image" bash /workshop/scripts/in_container.sh "$@"
