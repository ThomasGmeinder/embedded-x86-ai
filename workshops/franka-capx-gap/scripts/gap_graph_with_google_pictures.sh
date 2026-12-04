#!/usr/bin/env bash
# Starts gap_shipped_graph_in_ryzers.sh in its "google" form: GaP's picture
# questions go to Google's Gemini API instead of the model on this computer.
# It runs ON THE COMPUTER, not in a container.
#
# This departs from the Ryzers GaP README, which sends the picture questions
# to OpenRouter with an OpenRouter key. It is here only to compare the local
# model with Gemini.
#
# The one thing this script does is hand the key over without ever printing
# it or writing it anywhere:
# - The key is read from ~/.config/gemini/key (one line GEMINI_API_KEY=...,
#   readable only by its owner).
# - Ryzers passes exactly one key variable into the GaP container,
#   OPENROUTER_API_KEY, by name and without a value on the command line
#   (third_party/Ryzers/packages/robotics/gap/config.yaml,
#   docker_extra_run_flags: "-e HF_TOKEN -e OPENROUTER_API_KEY"). The key
#   travels under that name, so no file of Ryzers is changed; the script in
#   the container moves it to GAP_VLM_API_KEY at once.
#
# Usage (the words after the script's name are those of
# gap_shipped_graph_in_ryzers.sh after "google"):
#
#   scripts/gap_graph_with_google_pictures.sh <quickstart|grocery> <runs>
#   scripts/gap_graph_with_google_pictures.sh outputs/<name>/task_00 <runs> <suite>/<task>
set -u

key_file="$HOME/.config/gemini/key"
ryzers_folder="$(cd "$(dirname "$0")/../third_party/Ryzers" && pwd)" || exit 3

if [ $# -lt 2 ]; then
    echo "usage: $0 <quickstart|grocery> <runs>   or   $0 outputs/<name>/task_00 <runs> <suite>/<task>"
    exit 2
fi
if [ ! -f "$key_file" ]; then
    echo "SETUP FAILURE: there is no key file $key_file"
    exit 3
fi
if [ "$(stat -c %a "$key_file")" != 600 ]; then
    echo "REFUSED: $key_file can be read by others than its owner (mode $(stat -c %a "$key_file"), wanted 600)"
    exit 2
fi
set -a
# shellcheck disable=SC1090
. "$key_file"
set +a
if [ -z "${GEMINI_API_KEY:-}" ]; then
    echo "SETUP FAILURE: $key_file does not set GEMINI_API_KEY"
    exit 3
fi
export OPENROUTER_API_KEY="$GEMINI_API_KEY"
unset GEMINI_API_KEY

cd "$ryzers_folder" || exit 3
exec ../../.venv-ryzers/bin/ryzers run --name gap "bash /ryzers/graph-as-policy/outputs/gap_shipped_graph_in_ryzers.sh google $*"
