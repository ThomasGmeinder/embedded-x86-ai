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
#   demo-red-on-green, demo-green-on-red
#                    The settings of gpt-oss-fixes for the live demo, one kind
#                    per order of the two cubes: the simulation is this
#                    workshop's subclass of CaP-X's (capx_demo_scene.py) and
#                    the task class one of the two in capx_demo_tasks.py;
#                    CaP-X loads both from /root/.cache. For green on red the
#                    prompt is CaP-X's with the two colour words exchanged.
#                    With the word reference-program after the kind no
#                    program writer is started: CaP-X runs the task's
#                    reference program (its own; for green on red its own
#                    with the colour words exchanged) with its option
#                    --use-oracle-code, through the same functions a written
#                    program gets. Results then in outputs/oracle/.
#   demo             Only with the word "serve" (below): both demo kinds at
#                    once, one settings file per order.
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
#   ryzers run --name ryzerdocker "bash /root/.cache/capx_cubes_gemini_writer_in_ryzers.sh <trials, 1 to 10> <run name> <results folder name> [kind of run] [solver-patch] [reference-program]"
#
# With the word "serve" in place of the number of trials (only with the kind
# demo) the script runs no trials of its own. After the same checks, the
# settings files of both demo kinds and the same start of GPT-OSS-20B it
# starts CaP-X's three model servers with CaP-X's own launcher
# (capx/serving/launch_servers.py --config-path <a settings file>) and then
# the demo's web server (capx_demo_server_in_ryzers.py) at
# http://127.0.0.1:8200: CaP-X's own web application, with the cube scene
# built and its first layout drawn before any trial, and without CaP-X's 3D
# viewer. It stays up until the container is stopped (docker stop) or one of
# these programs ends. A trial is started by a request to that web server
# (POST /api/start-trial with the path that the settings file of the wanted
# order has in the container); the live demo's client sends it
# (src/franka_capx_sam3/capx_client.py). The side of the computer is
# scripts/capx_demo_server.sh. CaP-X's web application puts each trial's
# results into outputs/<results folder name>/<model>/<time stamp>/
# (capx/web/server.py, start_trial), so no earlier results are moved aside.
# The third argument is then the two results folder names, the one of red on
# green first, with a comma between them.
#
# Every run first checks that CaP-X's goto_pose is as released in this image
# (capx_solver_patch_in_ryzers.sh check). With the word solver-patch (only
# for gpt-oss-fixes, measure-truth-top-grasp and the two demo kinds; the
# generator refuses it for the others) that script then applies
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

usage="usage: $0 <number of trials, 1 to 10, or the word serve (only with the kind demo)> <run name> <results folder name; with the kind demo the two names, red on green first, with a comma between> [capx|position-check|position-check-rules|measure|measure-beside|measure-truth|measure-sam3|measure-truth-base-box|measure-truth-top-grasp|gpt-oss-fixes|demo-red-on-green|demo-green-on-red|demo (only with serve), default capx] [solver-patch] [reference-program, only with demo-red-on-green and demo-green-on-red]"
trials="${1:-}"
run="${2:-}"
expected_results_name="${3:-}"
kind="${4:-capx}"
# The words after the kind, in any order: solver-patch (CaP-X's goto_pose
# with this workshop's patch) and reference-program (the task's reference
# program in place of a written one).
change=""
program_by=writer
for word in "${@:5}"; do
    case "$word" in
        solver-patch) change=solver-patch ;;
        reference-program) program_by=reference ;;
        *) echo "$usage"; exit 2 ;;
    esac
done
# batch: this script runs the trials. serve: the demo's web server (CaP-X's
# web application) runs a trial when it is asked for one.
mode=batch
case "$trials" in
    serve) mode=serve ;;
    ''|*[!0-9]*) echo "$usage"; exit 2 ;;
esac
if [ -z "$run" ] || [ -z "$expected_results_name" ]; then echo "$usage"; exit 2; fi
if [ "$mode" = batch ] && { [ "$trials" -lt 1 ] || [ "$trials" -gt 10 ]; }; then
    echo "$usage"; exit 2
fi
# asks_models: yes = a hosted writer and a picture model; no = a fixed
# program from the generator; local = the settings for one program per trial
# with this workshop's functions (written by GPT-OSS-20B here, or with the
# word reference-program the task's reference program).
demo=no
case "$kind" in
    capx|position-check|position-check-rules) asks_models=yes ;;
    measure|measure-beside|measure-truth|measure-sam3|measure-truth-base-box|measure-truth-top-grasp) asks_models=no ;;
    gpt-oss-fixes) asks_models=local ;;
    demo-red-on-green|demo-green-on-red|demo) asks_models=local; demo=yes ;;
    *) echo "$usage"; exit 2 ;;
esac
if [ "$program_by" = reference ] && { [ "$demo" != yes ] || [ "$kind" = demo ]; }; then echo "$usage"; exit 2; fi
# serve and the kind demo go together and with nothing else.
if [ "$mode" = serve ] && [ "$kind" != demo ]; then echo "$usage"; exit 2; fi
if [ "$mode" = batch ] && [ "$kind" = demo ]; then echo "$usage"; exit 2; fi

# CaP-X's settings file the run's settings are made from: the one for several
# turns with picture comparison, and for gpt-oss-fixes the one for one program
# per trial.
base_config="env_configs/cube_stack/franka_robosuite_cube_stack_multiturn_vdm.yaml"
if [ "$asks_models" = local ]; then base_config="env_configs/cube_stack/franka_robosuite_cube_stack.yaml"; fi
task_file="capx/envs/tasks/franka/franka_pick_place.py"
generator=/root/.cache/capx_stack_check_config.py
probe_report=/root/.cache/capx_sam3_probe_report.py
fixes_module=/root/.cache/capx_franka_api_with_fixes.py
scene_module=/root/.cache/capx_demo_scene.py
tasks_module=/root/.cache/capx_demo_tasks.py
server_launcher=/root/.cache/capx_demo_server_in_ryzers.py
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
if [ "$program_by" = reference ]; then owner=oracle; fi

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
    if [ "$kind" = demo ]; then
        # One settings file per order; a trial request names the one it wants.
        config="$logs/$run-settings-red-on-green.yaml"
        config_green="$logs/$run-settings-green-on-red.yaml"
        config_label="outputs/run-logs/$run-settings-red-on-green.yaml and outputs/run-logs/$run-settings-green-on-red.yaml (written now by capx_stack_check_config.py demo-red-on-green and demo-green-on-red from CaP-X's $base_config)"
        for order in red-on-green green-on-red; do
            # shellcheck disable=SC2086  # $change is one word or nothing
            python3 "$generator" "demo-$order" "/ryzers/cap-x/$base_config" "/ryzers/cap-x/$task_file" "$logs/$run-settings-$order.yaml" $change \
                || { echo "SETUP FAILURE: capx_stack_check_config.py demo-$order $change wrote no settings file"; exit 3; }
        done
    else
        config="$logs/$run-settings.yaml"
        config_label="outputs/run-logs/$run-settings.yaml (written now by capx_stack_check_config.py $kind from CaP-X's $base_config)"
        # shellcheck disable=SC2086  # $change is one word or nothing
        python3 "$generator" "$kind" "/ryzers/cap-x/$base_config" "/ryzers/cap-x/$task_file" "$config" $change \
            || { echo "SETUP FAILURE: capx_stack_check_config.py $kind $change wrote no settings file"; exit 3; }
    fi
fi
if [ "$asks_models" = yes ] && ! grep -q '^use_img_differencing: *true' "$config"; then
    echo "SETUP FAILURE: $config does not turn image differencing on; this run is meant for it"
    exit 3
fi
for file in "$config" ${config_green:+"$config_green"}; do
    if [ "$asks_models" != yes ] && grep -q -e '^use_img_differencing: *true' -e '^use_visual_feedback: *true' -e 'multi_turn_prompt:' "$file"; then
        echo "SETUP FAILURE: $file would ask a picture model or ask a writer again after each turn; this kind of run has neither"
        exit 3
    fi
done
if [ "$asks_models" = local ] && [ "$program_by" = writer ]; then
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
fi
if [ "$asks_models" = local ]; then
    if [ "$demo" = yes ] && { [ ! -f "$scene_module" ] || [ ! -f "$tasks_module" ]; }; then
        echo "SETUP FAILURE: $scene_module or $tasks_module is missing; the settings name the simulation and the task class through them"
        exit 3
    fi
    if [ "$mode" = serve ] && [ ! -f "$server_launcher" ]; then
        echo "SETUP FAILURE: $server_launcher is missing; it starts the demo's web server"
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
named="$results_name"
if [ "$kind" = demo ]; then
    results_name_green="$(sed -n 's|^output_dir: \./outputs/||p' "$config_green")"
    if [ -z "$results_name_green" ]; then
        echo "SETUP FAILURE: $config_green names no folder under ./outputs in its line output_dir"
        exit 3
    fi
    named="$results_name,$results_name_green"
fi
if [ "$named" != "$expected_results_name" ]; then
    echo "SETUP FAILURE: the settings' output folder is '$named' but the host expects '$expected_results_name'"
    exit 3
fi
results="/ryzers/cap-x/outputs/$owner/$results_name"
results_label="outputs/$owner/$results_name"
if [ "$mode" = serve ]; then
    # CaP-X's web application names the two folders the other way round and
    # makes a folder of its own for each trial (capx/web/server.py, start_trial).
    results="/ryzers/cap-x/outputs/$results_name/$owner"
    results_label="outputs/$results_name/$owner/<time stamp of each trial> (red on green), outputs/$results_name_green/$owner/<time stamp of each trial> (green on red)"
fi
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
if [ "$mode" = batch ] && [ -e "$results" ]; then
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
if [ "$mode" = serve ]; then
    echo "trials:              none of this script's own; the demo's web server at http://127.0.0.1:8200 runs one when asked"
    echo "settings file for a red-on-green trial request (its path in this container): $config"
    echo "settings file for a green-on-red trial request (its path in this container): $config_green"
else
    echo "trials:              $trials, one at a time"
fi
echo "perception:          SAM 3 (CaP-X's own server, started by CaP-X)"
if [ "$asks_models" = yes ]; then
    echo "program written by:  $writer through $writer_url (the host's relay adds the key)"
    echo "picture comparison:  $picture_model name, answered by the server at $picture_url"
elif [ "$asks_models" = local ]; then
    if [ "$program_by" = reference ]; then
        echo "program:             the task's reference program (CaP-X's own; for green on red with the colour words exchanged), run with --use-oracle-code; no program writer"
    else
        echo "program written by:  $local_writer on llama.cpp in this container, $local_writer_url; one program per trial"
        echo "prompt:              CaP-X's task prompt with one rule added to its Key rules (the settings' prompt)"
    fi
    echo "program's functions: CaP-X's, with the cube position and the grasp from $fixes_module"
    if [ "$kind" = demo ]; then
        echo "simulation and task: the live demo's ($scene_module, $tasks_module), both orders, one settings file each"
    elif [ "$demo" = yes ]; then
        echo "simulation and task: the live demo's ($scene_module, $tasks_module), order ${kind#demo-}"
    fi
    echo "picture comparison:  none"
else
    echo "program:             fixed, the settings' oracle_code (no program writer, no picture comparison)"
fi
echo "results folder:      $results_label"
echo "models in the Hugging Face cache before the run: $(ls "$hub" | grep -c '^models--')"

if [ "$asks_models" = local ] && [ "$program_by" = writer ]; then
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
    # One option is added to that command: --reasoning-effort low, the
    # server's own setting for how long GPT-OSS thinks before it writes (its
    # default is medium; CaP-X sends no effort for this model,
    # capx/llm/client.py, query_model_streaming). Measured on 12 December 2026
    # with this task's real prompt (870 tokens), three requests each, sent
    # with the same level in the request: medium took 21.3 to 34.8 s, 925 to
    # 1,708 tokens of thinking and 347 to 386 of program; low took 6.6 to
    # 7.9 s, 3 to 64 tokens of thinking and 354 to 453 of program. The
    # programs of all six parsed and called all six functions; whether they
    # stack the cubes as often as medium does is measured by the batch run
    # (README).
    llama-server -hf ggml-org/gpt-oss-20b-GGUF \
      --host 127.0.0.1 --port 8132 \
      --n-gpu-layers 999 --ctx-size 8192 --parallel 1 \
      --jinja --flash-attn on \
      --reasoning-format auto --reasoning-effort low --temp 1.0 --top-p 1.0 --top-k 0 \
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

if [ "$mode" = serve ]; then
    # A stop of the container (docker stop) sends SIGTERM to this script, the
    # container's first process. From here on that signal ends the programs
    # started here, and the script ends with status 0.
    stop_requested=no
    models_pid=""
    web_pid=""
    follow_pid=""
    trap 'stop_requested=yes' TERM INT HUP
    end_programs() {
        local pid
        for pid in "$follow_pid" "$web_pid" "$models_pid" "$server_pid"; do
            [ -n "$pid" ] && kill "$pid" 2>/dev/null
        done
        # CaP-X's launcher ends its three servers itself before it ends
        # (capx/serving/launch_servers.py, _shutdown).
        for pid in "$web_pid" "$models_pid" "$server_pid"; do
            [ -n "$pid" ] && wait "$pid" 2>/dev/null
        done
    }
    trap end_programs EXIT
    cd /ryzers/cap-x || exit 3

    echo "================ CaP-X's model servers: SAM 3, Contact-GraspNet, PyRoKI ================"
    models_log="$logs/launch-servers-$run.log"
    echo "launcher's log:      outputs/run-logs/launch-servers-$run.log"
    echo "the servers' logs:   outputs/run-logs/servers-$run/"
    date +started-%H:%M:%S
    : > "$models_log" || exit 3
    # CaP-X's own launcher for the servers that a settings file names. It
    # prints "All servers are ready." or "Some servers did not become ready"
    # and then stays up with the servers (launch_servers.py, main).
    python3 capx/serving/launch_servers.py --config-path "$config" --log-dir "$logs/servers-$run" \
        >"$models_log" 2>&1 &
    models_pid=$!
    # One blocking read of the launcher's log. It ends at one of those two
    # lines, when the launcher ends, or after 52 s. In the batch run of
    # 12 December 2026 CaP-X had started the same three servers and made its
    # results folder 26 s after its own start
    # (runs/capx-gpt-oss-fixes-solver-patch-20261212-111710: container.log
    # "started-10:17:22", watch.log "[11:17:48] CaP-X made the results
    # folder"; the container's clock is one hour behind). Limit = 26 x 2.
    models_ready=no
    while IFS= read -r line; do
        echo "$line"
        case "$line" in
            *"All servers are ready."*) models_ready=yes; break ;;
            *"did not become ready"*) break ;;
        esac
    done < <(timeout 52 tail --pid="$models_pid" -n +1 -f "$models_log")
    if [ "$stop_requested" = yes ]; then echo "stop requested during the start"; exit 0; fi
    if [ "$models_ready" != yes ]; then
        echo "FAILED: CaP-X's model servers were not ready within 52 s. The end of the launcher's log:"
        tail -n 40 "$models_log"
        exit 4
    fi
    date +ready-%H:%M:%S

    echo "================ the demo's web server (CaP-X's web application, scene drawn ahead) ================"
    web_log="$logs/web-server-$run.log"
    echo "web server's log:    outputs/run-logs/web-server-$run.log (shown here as it is written)"
    date +started-%H:%M:%S
    : > "$web_log" || exit 3
    # CaP-X's web application, started by this workshop's launcher on this
    # computer's own address only: it builds the cube scene and draws the
    # first layout before it listens, and the scene answers CaP-X's request
    # for its 3D viewer with "no viewer" (capx_demo_server_in_ryzers.py,
    # capx_demo_scene.py). PYTHONUNBUFFERED: what a trial prints is in the
    # log when it is printed.
    PYTHONUNBUFFERED=1 python3 "$server_launcher" 8200 >"$web_log" 2>&1 &
    web_pid=$!
    # Everything the web server writes, from its first line, for as long as it runs.
    tail --pid="$web_pid" -n +1 -f "$web_log" &
    follow_pid=$!
    # One blocking read of the web server's log. It ends at the line with
    # which the server says that it listens, when the server ends, or after
    # 16 s: in the first start on 12 December 2026 this stage took 8 s
    # (runs/demo-start-1/job.log: "started-11:50:55" under this heading,
    # "ready-11:51:03" after uvicorn's line; it loads CaP-X's code, builds
    # the cube simulation and draws the first layout), x 2.
    web_ready=no
    while IFS= read -r line; do
        case "$line" in
            *"Uvicorn running on"*"127.0.0.1:8200"*) web_ready=yes; break ;;
        esac
    done < <(timeout 16 tail --pid="$web_pid" -n +1 -f "$web_log")
    if [ "$stop_requested" = yes ]; then echo "stop requested during the start"; exit 0; fi
    if [ "$web_ready" != yes ]; then
        echo "FAILED: the demo's web server was not ready within 16 s (its log is shown above)"
        exit 4
    fi
    date +ready-%H:%M:%S
    echo "DEMO SERVER READY: the demo's web server listens on http://127.0.0.1:8200; settings files $config (red on green) and $config_green (green on red)"

    # Stays here until one of the three programs ends or a stop is requested.
    wait -n "$server_pid" "$models_pid" "$web_pid"
    ended=$?
    date +ended-%H:%M:%S
    if [ "$stop_requested" = yes ]; then
        echo "stop requested: ending the web server, the model servers and the program writer"
        exit 0
    fi
    echo "FAILED: one of the three programs (program writer, CaP-X's server launcher, the demo's web server) ended on its own, with status $ended"
    exit 5
fi

echo "================ cube stacking ================"
date +started-%H:%M:%S
cd /ryzers/cap-x || exit 3
if [ "$asks_models" = local ] && [ "$program_by" = writer ]; then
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
