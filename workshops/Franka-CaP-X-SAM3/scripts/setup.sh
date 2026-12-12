#!/usr/bin/env bash
# Sets up the workshop's own Python environment (.venv) for the live
# cube-stacking demo: its voice control, its client and its notebook.
# notebooks/run_notebooks.sh runs this script itself when that environment
# lacks something it needs.
#
#   1. uv (a Python package installer); when it is not on the PATH, a copy is
#      installed inside the workshop (.tools/uv), nowhere else;
#   2. .venv with Python 3.12;
#   3. the packages of franka_capx_sam3.voice (sounddevice for the microphone,
#      onnxruntime for the Silero voice detector, numpy and scipy for the
#      microphone's offset filter, the level and 48 kHz microphones), of the
#      demo's client (websockets for CaP-X's event stream, pillow for the
#      camera frames) and of the notebook (ipykernel, ipywidgets, and
#      jupyterlab for notebooks/run_notebooks.sh);
#   4. the Silero VAD model (voice activity detection, MIT licensed,
#      https://github.com/snakers4/silero-vad, the file of release v6.2.3),
#      beside the voice code, checked against its SHA-256 sum.
#
# After setup_voice.sh of the project listening_and_seeing, commit 1777151.
# Changed: the paths are this workshop's, websockets and pillow are added, and
# uv is told to trust this computer's own certificate store (--system-certs),
# which a network that inspects TLS needs.
#
# Not done here, because they are system installs: FastFlowLM (flm) with the
# model gemma4e-flash:e4b ("flm pull gemma4e-flash:e4b"), the NPU's driver,
# and the audio library ("sudo apt install libportaudio2"). The script ends by
# saying which of them it does not find.
# Not done here either: the demo's server side, which is the Ryzers clone, the
# environment .venv-ryzers with the `ryzers` command, and the container image
# (README, "Environment").
#
#   bash scripts/setup.sh
#
# Runs again without doing work that is done.
set -Eeuo pipefail

workshop="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
venv_dir="$workshop/.venv"
uv_local="$workshop/.tools/uv"
model_path="$workshop/src/franka_capx_sam3/voice/silero_vad.onnx"
model_url='https://github.com/snakers4/silero-vad/raw/v6.2.3/src/silero_vad/data/silero_vad.onnx'
model_sha256='1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3'
flm_model='gemma4e-flash:e4b'
# The first release that holds an answer to a pattern (voice/commands.py, response_format).
flm_min_version='1.0.10'

echo '== 1 of 4: uv'
if command -v uv >/dev/null 2>&1; then
    uv_bin="$(command -v uv)"
elif [[ -x "$uv_local/uv" ]]; then
    uv_bin="$uv_local/uv"
else
    command -v curl >/dev/null 2>&1 || {
        echo 'curl is required. Install with: sudo apt install curl' >&2
        exit 1
    }
    installer="$(mktemp)"
    trap 'rm -f -- "$installer"' EXIT
    echo 'Installing uv inside the workshop (.tools/uv)...'
    curl --fail --show-error --location https://astral.sh/uv/install.sh -o "$installer"
    UV_INSTALL_DIR="$uv_local" UV_NO_MODIFY_PATH=1 sh "$installer"
    uv_bin="$uv_local/uv"
fi
echo "using $uv_bin ($("$uv_bin" --version))"

echo '== 2 of 4: .venv with Python 3.12'
if [[ -e "$venv_dir" || -L "$venv_dir" ]]; then
    [[ -f "$venv_dir/pyvenv.cfg" && -x "$venv_dir/bin/python" ]] || {
        echo "Existing $venv_dir is not a usable virtual environment; resolve it before rerunning." >&2
        exit 1
    }
    echo "using the existing environment: $venv_dir"
else
    "$uv_bin" venv --python 3.12 "$venv_dir"
fi

echo '== 3 of 4: the packages'
# The interpreter is named, so nothing is installed into another environment that is active.
"$uv_bin" pip install --system-certs --python "$venv_dir/bin/python" \
    sounddevice onnxruntime numpy scipy websockets pillow ipykernel ipywidgets jupyterlab

echo '== 4 of 4: the Silero VAD model'
if [[ ! -f "$model_path" ]]; then
    echo "downloading $model_url"
    curl --fail --location --show-error "$model_url" -o "$model_path"
fi
model_sha="$(sha256sum "$model_path" | cut -d ' ' -f 1)"
if [[ "$model_sha" != "$model_sha256" ]]; then
    echo "Unexpected Silero VAD model checksum: $model_sha" >&2
    echo "Delete $model_path and run this script again." >&2
    exit 1
fi
echo "present, checksum as expected: $model_path"

"$venv_dir/bin/python" - <<'PY'
import sys
assert sys.version_info >= (3, 10), 'Python 3.10+ is required'
import sounddevice
import onnxruntime
import numpy
import scipy.signal
import websockets
import PIL
print('The packages import: sounddevice %s, onnxruntime %s, numpy %s, scipy %s, websockets %s, pillow %s.' % (
    sounddevice.__version__, onnxruntime.__version__, numpy.__version__, scipy.__version__,
    websockets.__version__, PIL.__version__))
PY

# What this script does not install. Each line says what is missing and how to get it.
missing=0
if ! command -v flm >/dev/null 2>&1; then
    echo "MISSING: FastFlowLM (flm) is not on the PATH; $flm_min_version or later is needed" >&2
    missing=1
else
    flm_version="$(flm version -j | /usr/bin/python3 -c 'import json, sys; print(json.load(sys.stdin)["version"])')"
    if [[ "$(printf '%s\n%s\n' "$flm_min_version" "$flm_version" | sort -V | head -n1)" != "$flm_min_version" ]]; then
        echo "MISSING: FastFlowLM $flm_version is installed; $flm_min_version or later is needed" >&2
        missing=1
    elif ! flm list -j | /usr/bin/python3 -c '
import json, sys
tag = sys.argv[1]
sys.exit(0 if any(m.get("model") == tag and m.get("installed") for m in json.load(sys.stdin)["models"]) else 1)' "$flm_model"; then
        echo "MISSING: the model $flm_model is not in FastFlowLM's store; run: flm pull $flm_model" >&2
        missing=1
    else
        echo "present: FastFlowLM $flm_version with the model $flm_model"
    fi
fi
if [[ -e /dev/accel/accel0 ]]; then
    echo 'present: the NPU device /dev/accel/accel0'
else
    echo 'MISSING: the NPU device /dev/accel/accel0 (the amdxdna driver)' >&2
    missing=1
fi
if [[ $missing -ne 0 ]]; then
    echo 'setup: the Python side is set up; what is listed as MISSING above is still needed.' >&2
    exit 1
fi
printf '\nsetup: done. List the microphones with:\n  PYTHONPATH=src %q -m franka_capx_sam3.voice.gemma_robot_voice --list-devices\n' \
    "$venv_dir/bin/python"
