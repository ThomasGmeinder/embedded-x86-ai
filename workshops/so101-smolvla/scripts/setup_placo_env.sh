#!/usr/bin/env bash
# Builds .venv-placo, the Python environment of LeRobot's kinematics
# (lerobot.model.kinematics.RobotKinematics, which solves with the placo
# library). An environment of its own, as SAM 3 and the simulator have: placo
# is in no other environment of this workshop, and nothing is added to those.
#
# Sources, none of them copied into this script:
#   .venv                        the LeRobot version the workshop runs
#   that LeRobot's package data  the version ranges of placo and its two
#                                companions (LeRobot's extra "placo-dep") and
#                                of the packages LeRobot's import needs
# LeRobot itself is installed without its other requirements: the kinematics
# needs neither PyTorch nor the camera and dataset packages.
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
  echo ".venv is missing; it names the LeRobot version (README.md, Environment)" >&2
  exit 1
fi

# First line: LeRobot with its version. Then one requirement per line.
mapfile -t wanted < <(.venv/bin/python - <<'PY'
import importlib.metadata as metadata

from packaging.requirements import Requirement

# What `import lerobot.model.kinematics` loads besides placo.
IMPORT_NEEDS = {"numpy", "draccus", "huggingface-hub", "tqdm"}
print(f"lerobot=={metadata.version('lerobot')}")
for line in metadata.requires("lerobot"):
    requirement = Requirement(line)
    marker = requirement.marker
    if marker is None:
        if requirement.name in IMPORT_NEEDS:
            print(f"{requirement.name}{requirement.specifier}")
    elif marker.evaluate({"extra": "placo-dep"}) and not marker.evaluate({"extra": ""}):
        print(f"{requirement.name}{requirement.specifier}")
PY
)
if [[ "${#wanted[@]}" -ne 8 ]]; then
  echo "expected LeRobot, 4 packages its import needs and 3 of its extra placo-dep; found: ${wanted[*]}" >&2
  exit 1
fi
lerobot="${wanted[0]}"
others=("${wanted[@]:1}")

if [[ ! -x .venv-placo/bin/python ]]; then
  uv venv --python 3.12 .venv-placo
fi
python=.venv-placo/bin/python

echo "== 1 of 2: placo and what LeRobot's import needs, in LeRobot's own version ranges: ${others[*]}"
# scipy is not LeRobot's requirement: the measurement scripts use its rotations.
uv pip install --system-certs --python "$python" "${others[@]}" scipy

echo "== 2 of 2: $lerobot without its other requirements"
uv pip install --system-certs --python "$python" --no-deps "$lerobot"

echo "== installed versions"
"$python" - <<'PY'
import importlib.metadata as m

from lerobot.model.kinematics import RobotKinematics  # noqa: F401  (what this environment is for)

for name in (
    "lerobot", "placo", "cmeel-urdfdom", "cmeel-tinyxml2",
    "numpy", "scipy", "draccus", "huggingface-hub", "tqdm",
):
    print(f"{name}=={m.version(name)}")
PY
echo "setup_placo_env: done"
