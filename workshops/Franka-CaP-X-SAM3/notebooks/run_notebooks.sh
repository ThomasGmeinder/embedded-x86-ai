#!/usr/bin/env bash
# =============================================================================
# run_notebooks.sh - open the notebooks of this directory.
#
# Every notebook here runs in one Jupyter kernel:
#     name     franka-capx-sam3-notebooks
#     shown as "Franka CaP-X SAM 3 notebooks"
# The kernel is the workshop's own Python (../.venv) with the workshop's
# package on its path (PYTHONPATH=../src). It needs ipykernel in that
# environment, and JupyterLab for the browser. ../scripts/setup.sh is
# what installs them; when the environment lacks one of them, this script
# runs that setup first, in every mode below. The notebooks name this kernel,
# so it is preselected where it is known.
#
# After run_notebooks.sh of the workshop SO-101_SmolVLA_SAM3 (this repository,
# branch SO-101_SmolVLA_SAM3, commit a155311). Left out: that workshop's
# simulator setup and its server extension.
#
# Usage:
#   ./run_notebooks.sh                register the kernel, start JupyterLab in
#                                     this directory and open the browser
#   ./run_notebooks.sh --no-browser   the same without a browser; JupyterLab
#                                     prints its address with the access token
#   ./run_notebooks.sh --kernel-only  register the kernel and stop
#   ./run_notebooks.sh --port N       serve on port N (default: JUPYTER_PORT or 8888)
#
# VS Code / Cursor, either way:
#   a) ./run_notebooks.sh --kernel-only   (once), open the notebook, then
#      "Select Kernel" -> "Jupyter Kernel..." -> "Franka CaP-X SAM 3 notebooks".
#   b) ./run_notebooks.sh --no-browser, then "Select Kernel" ->
#      "Existing Jupyter Server..." and paste the printed address. The same
#      kernel is offered there.
# The Jupyter extension of VS Code and Cursor reads the kernel folders when it
# starts and does not watch them (microsoft/vscode-jupyter, issue 11815). A
# kernel registered while a window is open is listed after the refresh button
# of that kernel list, or after "Developer: Reload Window".
# =============================================================================
set -euo pipefail

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSHOP="$(cd "$HERE/.." && pwd)"
KERNEL_NAME="franka-capx-sam3-notebooks"
KERNEL_DISPLAY="Franka CaP-X SAM 3 notebooks"
PORT="${JUPYTER_PORT:-8888}"
KERNEL_ONLY=0
LAB_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --kernel-only) KERNEL_ONLY=1 ;;
    --no-browser)  LAB_ARGS+=(--no-browser) ;;
    --port)        [[ $# -ge 2 ]] || die "--port needs a number"; PORT="$2"; shift ;;
    -h|--help)     sed -n '/^# run_notebooks.sh/,/^# =====/p' "$0"; exit 0 ;;
    *)             die "unknown option: $1 (see --help)" ;;
  esac
  shift
done

# --- Readiness: the workshop's Python with what this mode needs ---------------
# The kernel needs ipykernel, its registration jupyter_client, the browser
# JupyterLab. scripts/setup.sh is the one place that installs them (and
# makes .venv); it is run here when one of them is missing, and it does no
# work that is done. Its exit status also covers what it does not install
# (FastFlowLM, the NPU's driver), so what decides here is the same check,
# asked once more after it.
VENV="$WORKSHOP/.venv"
SETUP="$WORKSHOP/scripts/setup.sh"
NEEDED="ipykernel, jupyter_client"
[[ "$KERNEL_ONLY" -eq 1 ]] || NEEDED="$NEEDED, jupyterlab"
if ! { [[ -x "$VENV/bin/python" ]] && "$VENV/bin/python" -c "import $NEEDED" 2>/dev/null; }; then
  echo "The workshop's environment ($VENV) lacks one of: $NEEDED. Running scripts/setup.sh"
  bash "$SETUP" || echo "scripts/setup.sh ended with status $?; its lines above say what is missing" >&2
  [[ -x "$VENV/bin/python" ]] || die "after scripts/setup.sh there is still no Python at $VENV/bin/python"
  "$VENV/bin/python" -c "import $NEEDED" \
    || die "after scripts/setup.sh, $VENV still lacks one of: $NEEDED"
fi

# --- The kernel: the workshop's Python, its package on the path --------------
# The start command is the interpreter itself, so interrupting a cell reaches
# the process Jupyter started; it does not change directory, so a notebook
# starts where it lies.
SPEC_DIR="$(mktemp -d)"
trap 'rm -rf "$SPEC_DIR"' EXIT
"$VENV/bin/python" - "$SPEC_DIR/kernel.json" "$KERNEL_NAME" "$KERNEL_DISPLAY" "$VENV/bin/python" "$WORKSHOP/src" <<'PYEOF'
import json
import sys

path, name, display, python, source = sys.argv[1:]
spec = {
    "argv": [python, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
    "display_name": display,
    "language": "python",
    "env": {"PYTHONPATH": source},
    "metadata": {"debugger": True},
}
with open(path, "w", encoding="utf-8") as fh:
    json.dump(spec, fh, indent=1)
    fh.write("\n")
PYEOF
"$VENV/bin/jupyter" kernelspec install --user --replace --name "$KERNEL_NAME" "$SPEC_DIR"
rm -rf "$SPEC_DIR"
trap - EXIT

if [[ "$KERNEL_ONLY" -eq 1 ]]; then
  echo "Kernel registered. In VS Code / Cursor: \"Select Kernel\" -> \"Select Another Kernel...\" -> \"Jupyter Kernel...\" -> \"$KERNEL_DISPLAY\"."
  echo "If a window was open before this registration, press the refresh button of that kernel list, or run \"Developer: Reload Window\"."
  exit 0
fi

# --- JupyterLab, serving this directory --------------------------------------
# JupyterLab saves its layout (open tabs, the file browser's folder) per user,
# by default in one directory that every JupyterLab server of the user shares.
# This launcher keeps its own, so the browser does not reopen the tabs of
# another project's notebooks, which do not exist here.
WORKSPACES="$("$VENV/bin/jupyter" --config-dir)/lab/workspaces-$KERNEL_NAME"
echo "Starting JupyterLab in $HERE (kernel: $KERNEL_DISPLAY)"
exec "$VENV/bin/jupyter" lab --ServerApp.root_dir="$HERE" --port "$PORT" \
  --MultiKernelManager.default_kernel_name="$KERNEL_NAME" \
  --LabApp.workspaces_dir="$WORKSPACES" "${LAB_ARGS[@]}"
