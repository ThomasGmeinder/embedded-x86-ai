#!/usr/bin/env bash
# Cube stacking with CaP-X (Code-as-Policy) on a simulated Franka Panda arm,
# exactly as AMD's Ryzers package ships it, with every model on this computer.
# It runs INSIDE the image that `ryzers build capx llamacpp` makes.
#
# This script only holds the commands of the Ryzers CaP-X README
# (third_party/Ryzers/packages/robotics/capx/README.md, sections "Local LLM:
# llama.cpp", "SAM2 + OWLv2: no HF token" and "Run with different
# configurations") in their order, so that a run is one logged job instead of
# typing into a shell. Nothing of CaP-X is changed and no program, prompt or
# grasp logic is added.
#
# Usage, from the Ryzers folder on the computer (the script is copied to
# llamacpp_cache, which Ryzers maps to /root/.cache):
#
#   ryzers run --name ryzerdocker "bash /root/.cache/capx_stack_cubes_in_ryzers.sh <configuration> [model|reference]"
#
#   <configuration>: the name of one of CaP-X's shipped task settings files
#         in /ryzers/cap-x/env_configs/cube_stack/, for example
#         franka_robosuite_cube_stack_sam2.yaml. The file is used unchanged.
#         What the run needs is read from the file itself: which models find
#         the cubes (its lines under api_servers) and where the results go
#         (its line output_dir).
#
#   Second word, who writes the program that moves the arm:
#   model (the default): GPT-OSS-20B writes the program. This is the README's
#         command "Local LLM + SAM3" or "Local LLM + (SAM2 + OWLv2)" with the
#         named settings file.
#   reference: no language model. CaP-X runs its own human-written reference
#         program for this task (ORACLE_CODE in
#         capx/envs/tasks/franka/franka_pick_place.py) with its flag
#         --use-oracle-code (CaP-X docs/configuration.md, "CLI flags"). CaP-X
#         then names the model "oracle" and writes to outputs/oracle/.
#
# Settings files this script refuses, because as shipped they need a model
# from a hosted service:
#   use_img_differencing: true   CaP-X stops unless the model that compares
#         the pictures is in its fixed list of hosted models
#         (capx/envs/trial.py, "Image/video differencing model must be in the
#         list of VLM models"; the list is VLM_MODELS in capx/llm/client.py).
#   use_visual_feedback: true    CaP-X sends pictures only to a program-writing
#         model from that same list (capx/envs/trial.py, needs_visual). With
#         GPT-OSS-20B the run would go through with no picture sent, which is
#         not what the settings file is for.
#
# Every model runs on this computer. Every downloaded model must be in the
# computer's Hugging Face cache, which Ryzers maps to /root/.cache/huggingface;
# the script stops if that is not so.
set -u

usage="usage: $0 <settings file name in env_configs/cube_stack> [model|reference]"
name="${1:-}"
program="${2:-model}"
case "$name" in
    ""|*/*) echo "$usage"; exit 2 ;;
esac
config="env_configs/cube_stack/$name"
case "$program" in
    model) results_owner=gpt-oss-20b ;;
    reference) results_owner=oracle ;;
    *) echo "$usage"; exit 2 ;;
esac
run="${name%.yaml}-$program-$(date +%Y%m%d-%H%M%S)"

hub=/root/.cache/huggingface/hub
logs=/ryzers/cap-x/outputs/run-logs
llama_log="$logs/llama-server-$run.log"

echo "================ readiness check ================"
# The computer's Hugging Face cache already holds SAM 3. Seeing it here proves
# that the cache is the one mapped into the container.
if [ ! -d "$hub/models--facebook--sam3" ]; then
    echo "SETUP FAILURE: $hub does not show this computer's Hugging Face cache (facebook/sam3 is not in it)"
    exit 3
fi
if [ ! -d /ryzers/cap-x/outputs ] || [ ! -f "/ryzers/cap-x/$config" ]; then
    echo "SETUP FAILURE: /ryzers/cap-x/outputs or /ryzers/cap-x/$config is missing"
    exit 3
fi
for setting in use_img_differencing use_visual_feedback; do
    if grep -q "^$setting: *true" "/ryzers/cap-x/$config"; then
        echo "REFUSED: $config has '$setting: true'. As shipped that needs a model from a hosted service (see this script's header)."
        exit 2
    fi
done
if [ "$program" = model ]; then
    # Ryzers' own llama.cpp test adds this folder to the search path
    # (packages/llm/llamacpp/test.sh); the image itself does not.
    export PATH=/ryzers/llamacpp/build/bin:$PATH
    if ! command -v llama-server >/dev/null; then
        echo "SETUP FAILURE: llama-server is not in the image; build with: ryzers build capx llamacpp"
        exit 3
    fi
fi
# CaP-X puts the results into outputs/<the model's name>/ ("oracle" for its
# reference program; capx/envs/runner.py, _setup_output_dir), and the folder's
# name there is the task settings' own (their line "output_dir"). An earlier
# run's folder would be mixed with this run's.
results_name="$(sed -n 's|^output_dir: \./outputs/||p' "/ryzers/cap-x/$config")"
if [ -z "$results_name" ]; then
    echo "SETUP FAILURE: /ryzers/cap-x/$config names no folder under ./outputs in its line output_dir"
    exit 3
fi
if [ -e "/ryzers/cap-x/outputs/$results_owner/$results_name" ]; then
    echo "SETUP FAILURE: results of an earlier run exist: outputs/$results_owner/$results_name"
    exit 3
fi
mkdir -p "$logs" || exit 3
start_mark="$logs/started-$run"
date > "$start_mark" || exit 3
echo "run:                $run"
echo "task settings:      $config"
echo "program written by: $program"
echo "results folder:     outputs/$results_owner/$results_name (on the computer: packages/robotics/capx/outputs/$results_owner)"
if [ "$program" = model ]; then
    echo "model server's log: $llama_log (on the computer: packages/robotics/capx/outputs/run-logs)"
fi
echo "models in the Hugging Face cache before the run: $(ls "$hub" | grep -c '^models--')"

if [ "$program" = reference ]; then
    echo "================ [1/4] language model: none, CaP-X's own reference program is run ================"
else
    echo "================ [1/4] language model: GPT-OSS-20B on llama.cpp ================"
    date +started-%H:%M:%S
    # The log exists before the server starts, so that reading it below cannot
    # begin before the file is there.
    : > "$llama_log" || exit 3
    # README, "Local LLM: llama.cpp". Two things differ: the log's place
    # (/tmp/llama.log there), so that the log outlives the container, and the
    # port (11434 there, 8132 here): on this computer the editor Cursor
    # listens on 11434 (found on 12 December 2026), and the container shares
    # the computer's network.
    llama-server -hf ggml-org/gpt-oss-20b-GGUF \
      --host 127.0.0.1 --port 8132 \
      --n-gpu-layers 999 --ctx-size 8192 --parallel 1 \
      --jinja --flash-attn on \
      --reasoning-format auto --temp 1.0 --top-p 1.0 --top-k 0 \
      >"$llama_log" 2>&1 &
    server_pid=$!
    trap 'kill "$server_pid" 2>/dev/null' EXIT

    # One blocking read of the server's log. It ends when the server prints
    # the line the README names, or when the server process ends.
    ready=no
    while IFS= read -r line; do
        case "$line" in
            *"listening on http://127.0.0.1:8132"*) ready=yes; break ;;
        esac
    done < <(tail --pid="$server_pid" -n +1 -f "$llama_log")
    if [ "$ready" != yes ]; then
        echo "FAILED: the model server ended before it was ready. The end of its log:"
        tail -n 40 "$llama_log"
        exit 4
    fi
    date +ready-%H:%M:%S
    grep -E "listening on|offloaded|model size|general.name|using device|ggml_vulkan|ROCm|HIP" "$llama_log" | cut -c1-200

    if [ ! -d "$hub/models--ggml-org--gpt-oss-20b-GGUF" ]; then
        echo "FAILED: GPT-OSS-20B is not in the Hugging Face cache ($hub). What is under /root/.cache:"
        ls -la /root/.cache
        exit 5
    fi
    echo "GPT-OSS-20B in the Hugging Face cache: $(du -sh "$hub/models--ggml-org--gpt-oss-20b-GGUF" | cut -f1)"
fi

echo "================ [2/4] models that find the cubes ================"
# Which models the settings file starts is read from its lines under
# api_servers.
if grep -q 'launch_sam2_server' "/ryzers/cap-x/$config"; then
    # README, "SAM2 + OWLv2: no HF token".
    for model in facebook/sam2.1-hiera-base-plus google/owlv2-large-patch14-ensemble; do
        date +started-%H:%M:%S
        hf download "$model" || { echo "FAILED: hf download $model"; exit 6; }
        folder="$hub/models--${model//\//--}"
        if [ ! -d "$folder" ]; then
            echo "FAILED: $model is not in the Hugging Face cache ($hub)"
            exit 5
        fi
        echo "$model in the Hugging Face cache: $(du -sh "$folder" | cut -f1)"
    done
elif grep -q 'launch_sam3_server' "/ryzers/cap-x/$config"; then
    # The README gives no download command for SAM 3, so there is none here.
    # CaP-X's SAM 3 server fetches config.json and the checkpoint of
    # facebook/sam3 itself when it starts
    # (capx/third_party/sam3/sam3/model_builder.py, download_ckpt_from_hf).
    # That needs approved access to facebook/sam3 and the computer's Hugging
    # Face token file, which sits in the mapped cache folder.
    echo "no download here: CaP-X's SAM 3 server fetches facebook/sam3 itself when it starts"
    echo "facebook/sam3 in the Hugging Face cache now: $(du -sh "$hub/models--facebook--sam3" | cut -f1)"
else
    echo "none: this settings file starts no model that finds the cubes (privileged: the cubes' places come from the simulator)"
fi

echo "================ [3/4] cube stacking, 10 trials ================"
date +started-%H:%M:%S
cd /ryzers/cap-x || exit 3
if [ "$program" = reference ]; then
    # CaP-X docs/configuration.md, "CLI flags": "--use-oracle-code: Run
    # human-written reference solutions". No language model is asked
    # (capx/envs/trial.py, "Initial code generation").
    python3 capx/envs/launch.py \
        --config-path "$config" \
        --use-oracle-code True \
        --total-trials 10 --num-workers 1
else
    # README, "Run with different configurations": "Local LLM + (SAM2 +
    # OWLv2)" and "Local LLM + SAM3", with the port of the server started
    # above (8132 where the README has 11434).
    python3 capx/envs/launch.py \
        --config-path "$config" \
        --model gpt-oss-20b \
        --server-url http://127.0.0.1:8132/v1/chat/completions \
        --max-tokens 4096 --temperature 1.0 \
        --total-trials 10 --num-workers 1
fi
code=$?
date +ended-%H:%M:%S
echo "capx/envs/launch.py ended with exit status $code"

echo "================ [4/4] what the run left ================"
echo "--- results (on the computer: third_party/Ryzers/packages/robotics/capx/outputs)"
find /ryzers/cap-x/outputs -maxdepth 2 -newer "$start_mark" -not -path '*/earlier-runs-*' | sort
if [ -f "/ryzers/cap-x/outputs/$results_owner/$results_name/summaries.txt" ]; then
    echo "--- CaP-X's own summary (outputs/$results_owner/$results_name/summaries.txt)"
    cat "/ryzers/cap-x/outputs/$results_owner/$results_name/summaries.txt"
else
    echo "--- INCOMPLETE: CaP-X wrote no summaries.txt in outputs/$results_owner/$results_name"
    [ "$code" -ne 0 ] || code=7
fi
echo "--- models in the Hugging Face cache after the run: $(ls "$hub" | grep -c '^models--')"
exit "$code"
