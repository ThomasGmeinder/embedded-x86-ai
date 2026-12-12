#!/usr/bin/env bash
# Cube stacking with CaP-X (Code-as-Policy) on a simulated Franka Panda arm,
# with SAM 3 finding the cubes, Gemini 3.1 Flash-Lite writing the program that
# moves the arm, and the picture comparison (CaP-X's image differencing,
# use_img_differencing) answered by Gemma 4 E4B on this computer.
# It runs INSIDE the image that `ryzers build capx llamacpp` makes.
#
# Nothing of CaP-X is edited. The kind of run (the fourth argument) chooses
# the settings file:
#   capx             CaP-X's own franka_robosuite_cube_stack_multiturn_vdm.yaml,
#                    unchanged; the run only sets the command line options
#                    that choose the models.
#   position-check   Settings that capx_stack_check_config.py writes from that
#                    file when the run starts: every program ends with a
#                    measurement of both cubes, and the writer may finish only
#                    on that measurement. Same models.
#   position-check-rules
#                    The same as position-check, and the first prompt also
#                    holds three rules for moving the cube. Same models.
#   measure, measure-beside, measure-truth, measure-sam3, measure-truth-base-box,
#   measure-truth-top-grasp
#                    Settings from the same generator that run a fixed program
#                    ending with the same measurement, with CaP-X's option
#                    --use-oracle-code. No model is named on the command line
#                    and none is asked. measure-sam3 also writes records of
#                    the pictures and SAM 3's masks into the results folder;
#                    after the run capx_sam3_probe_report.py reads them here,
#                    because this image has open3d, which CaP-X fits its box
#                    with. measure-truth-base-box takes the cube position
#                    from the box along the robot base's axes in place of
#                    CaP-X's fitted box; SAM 3 is asked as before.
#                    measure-truth-top-grasp does the same and also takes the
#                    grasp straight down at that position in place of CaP-X's
#                    grasp planner (CaP-X still starts the planner's server).
#   gpt-oss-fixes    GPT-OSS-20B, started here on llama.cpp as in
#                    capx_stack_cubes_in_ryzers.sh, writes one program per
#                    trial. The settings are written by the generator from
#                    CaP-X's franka_robosuite_cube_stack.yaml: the program
#                    gets the cube position and the grasp of
#                    measure-truth-top-grasp under CaP-X's own function names
#                    (capx_franka_api_with_fixes.py, which CaP-X loads from
#                    /root/.cache). The prompt is the one of CaP-X's task
#                    file with one rule added to its "Key rules": after
#                    releasing the cube, move the gripper straight up before
#                    any other motion. No picture model, no relay, no request
#                    to Google. Results in outputs/gpt-oss-20b/.
#
# This script does not hold the Google key. The host script
# (capx_cubes_gemini_writer_gemma_pictures.sh) starts a relay on this computer
# that holds the key, adds it to every request, and sends the request to
# Google's Gemini API; the writer below reaches that relay at
# http://127.0.0.1:11436 (the container shares the computer's network). The
# Gemma picture server is started by the host script at http://127.0.0.1:8131.
#
# Usage, from the Ryzers folder on the computer (this script and the generator
# are copied to llamacpp_cache, which Ryzers maps to /root/.cache, by the host
# script):
#
#   ryzers run --name ryzerdocker "bash /root/.cache/capx_cubes_gemini_writer_in_ryzers.sh <trials, 1 to 10> <run name> <results folder name> [kind of run] [solver-patch]"
#
# Every run first checks that CaP-X's goto_pose is as released in this image
# (capx_solver_patch_in_ryzers.sh check). With the word solver-patch (only
# for gpt-oss-fixes and measure-truth-top-grasp) that script then applies
# issues/capx-goto-pose-repeat-solver.patch to CaP-X in this container:
# goto_pose gives its solver the joints the arm holds when it has no previous
# answer, and asks its solver again until the answer no longer changes. That
# is the one case in which something of CaP-X is changed, and only until the
# container ends.
#
# The results go to packages/robotics/capx/outputs/gemini-3.1-flash-lite/, and
# for a fixed program to packages/robotics/capx/outputs/oracle/ (CaP-X puts
# the model's name, or "oracle", into the folder: capx/envs/runner.py). Earlier
# results of the same name are moved aside and kept.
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

usage="usage: $0 <number of trials, 1 to 10> <run name> <results folder name> [capx|position-check|position-check-rules|measure|measure-beside|measure-truth|measure-sam3|measure-truth-base-box|measure-truth-top-grasp|gpt-oss-fixes, default capx] [solver-patch]"
trials="${1:-}"
run="${2:-}"
expected_results_name="${3:-}"
kind="${4:-capx}"
change="${5:-}"
case "$trials" in
    ''|*[!0-9]*) echo "$usage"; exit 2 ;;
esac
case "$change" in
    ''|solver-patch) ;;
    *) echo "$usage"; exit 2 ;;
esac
if [ "$trials" -lt 1 ] || [ "$trials" -gt 10 ] || [ -z "$run" ] || [ -z "$expected_results_name" ]; then
    echo "$usage"; exit 2
fi
case "$kind" in
    capx|position-check|position-check-rules) asks_models=yes ;;
    measure|measure-beside|measure-truth|measure-sam3|measure-truth-base-box|measure-truth-top-grasp) asks_models=no ;;
    gpt-oss-fixes) asks_models=local ;;
    *) echo "$usage"; exit 2 ;;
esac

# CaP-X's settings file the run's settings are made from: the one for several
# turns with picture comparison, and for gpt-oss-fixes the one for one program
# per trial.
base_config="env_configs/cube_stack/franka_robosuite_cube_stack_multiturn_vdm.yaml"
if [ "$asks_models" = local ]; then base_config="env_configs/cube_stack/franka_robosuite_cube_stack.yaml"; fi
task_file="capx/envs/tasks/franka/franka_pick_place.py"
generator=/root/.cache/capx_stack_check_config.py
probe_report=/root/.cache/capx_sam3_probe_report.py
fixes_module=/root/.cache/capx_franka_api_with_fixes.py
solver_patch_script=/root/.cache/capx_solver_patch_in_ryzers.sh
writer=gemini-3.1-flash-lite
writer_url=http://127.0.0.1:11436/v1beta/openai/chat/completions
picture_model=google/gemini-3.1-pro-preview
picture_url=http://127.0.0.1:8131/v1/chat/completions
local_writer=gpt-oss-20b
local_writer_url=http://127.0.0.1:8132/v1/chat/completions
hub=/root/.cache/huggingface/hub
logs=/ryzers/cap-x/outputs/run-logs
# The folder CaP-X names after who wrote the program.
case "$asks_models" in
    yes) owner="$writer" ;;
    local) owner="$local_writer" ;;
    *) owner=oracle ;;
esac

echo "================ readiness check ================"
if [ ! -d "$hub/models--facebook--sam3" ]; then
    echo "SETUP FAILURE: $hub does not show this computer's Hugging Face cache (facebook/sam3 is not in it)"
    exit 3
fi
if [ ! -f "/ryzers/cap-x/$base_config" ]; then
    echo "SETUP FAILURE: /ryzers/cap-x/$base_config is missing"
    exit 3
fi
mkdir -p "$logs" || exit 3
# CaP-X's goto_pose: as released, or with this workshop's patch applied now.
if [ ! -f "$solver_patch_script" ]; then
    echo "SETUP FAILURE: $solver_patch_script is missing"
    exit 3
fi
if [ -n "$change" ]; then
    bash "$solver_patch_script" apply || exit 3
else
    bash "$solver_patch_script" check || exit 3
fi
if [ "$kind" = capx ]; then
    # Which other kinds can be run with the word is the generator's to say (below).
    if [ -n "$change" ]; then echo "SETUP FAILURE: the kind capx has no run with $change"; exit 3; fi
    config="/ryzers/cap-x/$base_config"
    config_label="$base_config (CaP-X's file, unchanged)"
else
    if [ ! -f "$generator" ] || [ ! -f "/ryzers/cap-x/$task_file" ]; then
        echo "SETUP FAILURE: $generator or /ryzers/cap-x/$task_file is missing"
        exit 3
    fi
    config="$logs/$run-settings.yaml"
    config_label="outputs/run-logs/$run-settings.yaml (written now by capx_stack_check_config.py $kind from CaP-X's $base_config)"
    # shellcheck disable=SC2086  # $change is one word or nothing
    python3 "$generator" "$kind" "/ryzers/cap-x/$base_config" "/ryzers/cap-x/$task_file" "$config" $change \
        || { echo "SETUP FAILURE: capx_stack_check_config.py $kind $change wrote no settings file"; exit 3; }
fi
if [ "$asks_models" = yes ] && ! grep -q '^use_img_differencing: *true' "$config"; then
    echo "SETUP FAILURE: $config does not turn image differencing on; this run is meant for it"
    exit 3
fi
if [ "$asks_models" != yes ] && grep -q -e '^use_img_differencing: *true' -e '^use_visual_feedback: *true' -e 'multi_turn_prompt:' "$config"; then
    echo "SETUP FAILURE: $config would ask a picture model or ask a writer again after each turn; this kind of run has neither"
    exit 3
fi
if [ "$asks_models" = local ]; then
    # Ryzers' own llama.cpp test adds this folder to the search path
    # (packages/llm/llamacpp/test.sh); the image itself does not.
    export PATH=/ryzers/llamacpp/build/bin:$PATH
    if ! command -v llama-server >/dev/null; then
        echo "SETUP FAILURE: llama-server is not in the image; build with: ryzers build capx llamacpp"
        exit 3
    fi
    if [ ! -d "$hub/models--ggml-org--gpt-oss-20b-GGUF" ]; then
        echo "SETUP FAILURE: GPT-OSS-20B is not in the Hugging Face cache ($hub)"
        exit 3
    fi
    if [ ! -f "$fixes_module" ]; then
        echo "SETUP FAILURE: $fixes_module is missing; the settings name the environment class through it"
        exit 3
    fi
    # CaP-X loads the module named in the settings' _target_ by its name
    # (capx/envs/configs/instantiate.py:185-187); its folder must be on
    # Python's search path. The module loads the generator from the same folder.
    export PYTHONPATH="/root/.cache${PYTHONPATH:+:$PYTHONPATH}"
fi
results_name="$(sed -n 's|^output_dir: \./outputs/||p' "$config")"
if [ -z "$results_name" ]; then
    echo "SETUP FAILURE: $config names no folder under ./outputs in its line output_dir"
    exit 3
fi
if [ "$results_name" != "$expected_results_name" ]; then
    echo "SETUP FAILURE: the settings' output folder is '$results_name' but the host watcher expects '$expected_results_name'"
    exit 3
fi
results="/ryzers/cap-x/outputs/$owner/$results_name"
if [ "$kind" = measure-sam3 ]; then
    if [ ! -f "$probe_report" ]; then
        echo "SETUP FAILURE: $probe_report is missing"
        exit 3
    fi
    python3 -c 'import open3d' || { echo "SETUP FAILURE: this image's python3 has no open3d; the report could not fit CaP-X's box"; exit 3; }
    # The program's helper writes its records where this variable says: into
    # the results folder, so that the host's watcher counts each record as a
    # written file. CaP-X makes the folder before it runs the program.
    export SAM3_PROBE_DIR="$results"
fi
if [ -e "$results" ]; then
    # CaP-X would write this run into the same folder, so the earlier results
    # are moved aside (kept, not deleted) under a name that says so.
    earlier="/ryzers/cap-x/outputs/$owner/earlier-runs-$(date +%Y%m%d-%H%M%S)-$results_name"
    mv "$results" "$earlier" || { echo "SETUP FAILURE: could not move the earlier results of outputs/$owner/$results_name"; exit 3; }
    echo "earlier results moved, kept: outputs/$owner/${earlier##*/}"
fi
start_mark="$logs/started-$run"
date > "$start_mark" || exit 3

echo "run:                 $run"
echo "kind of run:         $kind"
echo "task settings:       $config_label"
if [ -n "$change" ]; then
    echo "CaP-X itself:        goto_pose changed by this workshop's patch (see the readiness check above); all else as released"
else
    echo "CaP-X itself:        as released"
fi
echo "trials:              $trials, one at a time"
echo "perception:          SAM 3 (CaP-X's own server, started by CaP-X)"
if [ "$asks_models" = yes ]; then
    echo "program written by:  $writer through $writer_url (the host's relay adds the key)"
    echo "picture comparison:  $picture_model name, answered by the server at $picture_url"
elif [ "$asks_models" = local ]; then
    echo "program written by:  $local_writer on llama.cpp in this container, $local_writer_url; one program per trial"
    echo "program's functions: CaP-X's, with the cube position and the grasp from $fixes_module"
    echo "prompt:              CaP-X's task prompt with one rule added to its Key rules (the settings' prompt)"
    echo "picture comparison:  none"
else
    echo "program:             fixed, the settings' oracle_code (no program writer, no picture comparison)"
fi
echo "results folder:      outputs/$owner/$results_name"
echo "models in the Hugging Face cache before the run: $(ls "$hub" | grep -c '^models--')"

if [ "$asks_models" = local ]; then
    echo "================ program writer: GPT-OSS-20B on llama.cpp ================"
    llama_log="$logs/llama-server-$run.log"
    echo "model server's log:  outputs/run-logs/llama-server-$run.log"
    date +started-%H:%M:%S
    # The log exists before the server starts, so that reading it below cannot
    # begin before the file is there.
    : > "$llama_log" || exit 3
    # The command of the Ryzers CaP-X README ("Local LLM: llama.cpp"), as in
    # capx_stack_cubes_in_ryzers.sh. The port is 8132 where the README has
    # 11434: on this computer the editor Cursor listens on 11434 (found on
    # 12 December 2026), and the container shares the computer's network.
    llama-server -hf ggml-org/gpt-oss-20b-GGUF \
      --host 127.0.0.1 --port 8132 \
      --n-gpu-layers 999 --ctx-size 8192 --parallel 1 \
      --jinja --flash-attn on \
      --reasoning-format auto --temp 1.0 --top-p 1.0 --top-k 0 \
      >"$llama_log" 2>&1 &
    server_pid=$!
    trap 'kill "$server_pid" 2>/dev/null' EXIT
    # One blocking read of the server's log. It ends when the server prints
    # that it listens, when the server process ends, or after 73 s: the six
    # starts of 4 December 2026 took 2.5 to 36.3 s until that line
    # (outputs/run-logs/llama-server-*-model-20261204-*.log), limit = 36.3 x 2.
    ready=no
    while IFS= read -r line; do
        case "$line" in
            *"listening on http://127.0.0.1:8132"*) ready=yes; break ;;
        esac
    done < <(timeout 73 tail --pid="$server_pid" -n +1 -f "$llama_log")
    if [ "$ready" != yes ]; then
        echo "FAILED: the model server was not ready within 73 s. The end of its log:"
        tail -n 40 "$llama_log"
        exit 4
    fi
    date +ready-%H:%M:%S
fi

echo "================ cube stacking ================"
date +started-%H:%M:%S
cd /ryzers/cap-x || exit 3
if [ "$asks_models" = local ]; then
    # The command of the Ryzers CaP-X README ("Local LLM + SAM3"), with this
    # run's settings file and number of trials.
    python3 capx/envs/launch.py \
        --config-path "$config" \
        --model "$local_writer" \
        --server-url "$local_writer_url" \
        --max-tokens 4096 --temperature 1.0 \
        --total-trials "$trials" --num-workers 1
elif [ "$asks_models" = yes ]; then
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
else
    python3 capx/envs/launch.py \
        --config-path "$config" \
        --use-oracle-code True \
        --total-trials "$trials" --num-workers 1
fi
code=$?
date +ended-%H:%M:%S
echo "capx/envs/launch.py ended with exit status $code"

echo "================ what the run left ================"
find /ryzers/cap-x/outputs -maxdepth 2 -newer "$start_mark" -not -path '*/run-logs*' | sort
if [ -f "$results/summaries.txt" ]; then
    echo "--- CaP-X's own summary (outputs/$owner/$results_name/summaries.txt)"
    cat "$results/summaries.txt"
else
    echo "--- INCOMPLETE: CaP-X wrote no summaries.txt in outputs/$owner/$results_name"
    [ "$code" -ne 0 ] || code=7
fi
if [ "$kind" = measure-sam3 ]; then
    echo "================ what SAM 3's masks hold (capx_sam3_probe_report.py) ================"
    python3 "$probe_report" "$results"
    report_code=$?
    echo "capx_sam3_probe_report.py ended with exit status $report_code"
    if [ "$report_code" -ne 0 ] && [ "$code" -eq 0 ]; then code=11; fi
fi
exit "$code"
