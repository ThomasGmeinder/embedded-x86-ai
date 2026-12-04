#!/usr/bin/env bash
# Cube stacking with CaP-X (Code-as-Policy) on a simulated Franka Panda arm,
# with SAM 3 finding the cubes, Gemini 3.1 Flash-Lite writing the program that
# moves the arm, and the picture comparison (CaP-X's image differencing,
# use_img_differencing) answered by Gemma 4 E4B on this computer.
# It runs INSIDE the image that `ryzers build capx llamacpp` makes.
#
# The settings file is CaP-X's own franka_robosuite_cube_stack_multiturn_vdm.yaml,
# used unchanged. Nothing of CaP-X is edited; the run only sets the command
# line options that choose the models.
#
# This script does not hold the Google key. The host script
# (capx_cubes_gemini_writer_gemma_pictures.sh) starts a relay on this computer
# that holds the key, adds it to every request, and sends the request to
# Google's Gemini API; the writer below reaches that relay at
# http://127.0.0.1:11436 (the container shares the computer's network). The
# Gemma picture server is started by the host script at http://127.0.0.1:8131.
#
# Usage, from the Ryzers folder on the computer (the script is copied to
# llamacpp_cache, which Ryzers maps to /root/.cache, by the host script):
#
#   ryzers run --name ryzerdocker "bash /root/.cache/capx_cubes_gemini_writer_in_ryzers.sh <trials, 1 to 10> <run name>"
#
# The results go to packages/robotics/capx/outputs/gemini-3.1-flash-lite/
# (CaP-X puts the model's name into the folder, capx/envs/runner.py,
# _setup_output_dir). The script refuses if that folder already exists.
#
# Labels to keep in mind when reading the results:
# - The picture comparison is asked of Gemma 4 E4B, but CaP-X accepts the
#   name only from its fixed list of hosted models (capx/envs/trial.py,
#   "Image/video differencing model must be in the list of VLM models";
#   VLM_MODELS in capx/llm/client.py). So the option is set to
#   google/gemini-3.1-pro-preview, which is on that list, and the request
#   goes to the local Gemma server. CaP-X's log therefore names
#   google/gemini-3.1-pro-preview for the picture comparison; the host
#   script's run record names the server that really answered.
set -u

usage="usage: $0 <number of trials, 1 to 10> <run name> <results folder name>"
trials="${1:-}"
run="${2:-}"
expected_results_name="${3:-}"
case "$trials" in
    ''|*[!0-9]*) echo "$usage"; exit 2 ;;
esac
if [ "$trials" -lt 1 ] || [ "$trials" -gt 10 ] || [ -z "$run" ] || [ -z "$expected_results_name" ]; then
    echo "$usage"; exit 2
fi

config="env_configs/cube_stack/franka_robosuite_cube_stack_multiturn_vdm.yaml"
writer=gemini-3.1-flash-lite
writer_url=http://127.0.0.1:11436/v1beta/openai/chat/completions
picture_model=google/gemini-3.1-pro-preview
picture_url=http://127.0.0.1:8131/v1/chat/completions
hub=/root/.cache/huggingface/hub
logs=/ryzers/cap-x/outputs/run-logs

echo "================ readiness check ================"
if [ ! -d "$hub/models--facebook--sam3" ]; then
    echo "SETUP FAILURE: $hub does not show this computer's Hugging Face cache (facebook/sam3 is not in it)"
    exit 3
fi
if [ ! -f "/ryzers/cap-x/$config" ]; then
    echo "SETUP FAILURE: /ryzers/cap-x/$config is missing"
    exit 3
fi
if ! grep -q '^use_img_differencing: *true' "/ryzers/cap-x/$config"; then
    echo "SETUP FAILURE: $config does not turn image differencing on; this run is meant for it"
    exit 3
fi
results_name="$(sed -n 's|^output_dir: \./outputs/||p' "/ryzers/cap-x/$config")"
if [ -z "$results_name" ]; then
    echo "SETUP FAILURE: /ryzers/cap-x/$config names no folder under ./outputs in its line output_dir"
    exit 3
fi
if [ "$results_name" != "$expected_results_name" ]; then
    echo "SETUP FAILURE: the config's output folder is '$results_name' but the host watcher expects '$expected_results_name'"
    exit 3
fi
results="/ryzers/cap-x/outputs/$writer/$results_name"
if [ -e "$results" ]; then
    # CaP-X would write this run into the same folder, so the earlier results
    # are moved aside (kept, not deleted) under a name that says so.
    earlier="/ryzers/cap-x/outputs/$writer/earlier-runs-$(date +%Y%m%d-%H%M%S)-$results_name"
    mv "$results" "$earlier" || { echo "SETUP FAILURE: could not move the earlier results of outputs/$writer/$results_name"; exit 3; }
    echo "earlier results moved, kept: outputs/$writer/${earlier##*/}"
fi
mkdir -p "$logs" || exit 3
start_mark="$logs/started-$run"
date > "$start_mark" || exit 3

echo "run:                 $run"
echo "task settings:       $config (CaP-X's file, unchanged)"
echo "trials:              $trials, one at a time"
echo "perception:          SAM 3 (CaP-X's own server, started by CaP-X)"
echo "program written by:  $writer through $writer_url (the host's relay adds the key)"
echo "picture comparison:  $picture_model name, answered by the server at $picture_url"
echo "results folder:      outputs/$writer/$results_name"
echo "models in the Hugging Face cache before the run: $(ls "$hub" | grep -c '^models--')"

echo "================ cube stacking ================"
date +started-%H:%M:%S
cd /ryzers/cap-x || exit 3
python3 capx/envs/launch.py \
    --config-path "$config" \
    --model "$writer" \
    --server-url "$writer_url" \
    --api-key relay-adds-the-key \
    --max-tokens 4096 --temperature 1.0 \
    --visual-differencing-model "$picture_model" \
    --visual-differencing-model-server-url "$picture_url" \
    --visual-differencing-model-api-key not-needed \
    --total-trials "$trials" --num-workers 1
code=$?
date +ended-%H:%M:%S
echo "capx/envs/launch.py ended with exit status $code"

echo "================ what the run left ================"
find /ryzers/cap-x/outputs -maxdepth 2 -newer "$start_mark" -not -path '*/run-logs*' | sort
if [ -f "$results/summaries.txt" ]; then
    echo "--- CaP-X's own summary (outputs/$writer/$results_name/summaries.txt)"
    cat "$results/summaries.txt"
else
    echo "--- INCOMPLETE: CaP-X wrote no summaries.txt in outputs/$writer/$results_name"
    [ "$code" -ne 0 ] || code=7
fi
exit "$code"
