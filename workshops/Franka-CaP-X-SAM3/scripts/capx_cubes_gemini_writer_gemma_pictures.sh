#!/usr/bin/env bash
# Starts capx_cubes_gemini_writer_in_ryzers.sh on the computer, with the three
# parts it needs: the picture model (Gemma 4 E4B, served here), the relay that
# holds the Google key, and the container. It runs ON THE COMPUTER, not in a
# container.
#
# What it starts, and what it stops again when it ends:
# - Gemma 4 E4B on llama.cpp at http://127.0.0.1:8131, with thinking turned
#   off (--chat-template-kwargs), so that a picture answer is short and is
#   written into the answer itself. Each picture gets the token budget 560
#   (--image-min-tokens and --image-max-tokens; Google's model card names 70,
#   140, 280, 560 and 1120 as the supported budgets). Without these options
#   llama.cpp gives a picture 40 to 280 tokens (tools/mtmd/clip.cpp, "gemma4v"),
#   and CaP-X's 512x512 picture then takes 121. With 560, llama.cpp enlarges
#   the picture to 1152x1152, which makes 24x24 = 576 picture tokens (measured
#   2026-12-04: 578 prompt tokens per picture with its two markers). All of a
#   picture's tokens must fit into one physical batch, so -ub is raised from
#   its default 512 to 1024; without that the server aborts on the first
#   picture (llama-context.cpp, "non-causal attention requires n_ubatch >=
#   n_tokens").
# - picture_request_relay.py at http://127.0.0.1:11436, forwarding to Google's
#   OpenAI-compatible Gemini address. It adds the key from
#   ~/.config/gemini/key to each request. The key is never printed, never put
#   on a command line and never given to the container.
# - The container (ryzerdocker), which runs the CaP-X job and reaches both
#   servers at 127.0.0.1 (Ryzers runs containers with --network=host).
#
# Each run has a time limit (the second argument, default 1080 seconds = 18
# minutes); when it expires the container is stopped and the run is reported as
# failed.
#
# While the container runs, capx_run_watch.py (on the computer, not in the
# container) prints a progress line when a trial starts, when its first
# program is there, when a turn is saved and when a trial ends ("ended k of n", with the
# projected end). Every file CaP-X writes counts as progress. The watcher stops
# the run when a wait passes its limit with nothing written: 120 s until the
# first file, 60 s from one written file to the next (for the kind
# gpt-oss-fixes 123 s and 73 s, see where they are set below). After CaP-X
# writes its completion flag it stops CaP-X's leftover child processes and
# waits 30 s for the container to end.
#
# The container is started under "timeout --foreground": without --foreground,
# timeout puts the Ryzers launcher in a background process group, the launcher
# is stopped when "docker run -it" touches the terminal, none of the
# container's output reaches the log, and the launcher never ends (measured
# 2026-12-04, /tmp/capx-logtest-200435.log).
#
# Usage:
#   scripts/capx_cubes_gemini_writer_gemma_pictures.sh <trials, 1 to 10> [time limit in seconds] [kind of run] [solver-patch] [reference-program]
#
# The word reference-program (after the kind; only for the two demo kinds)
# makes the run without a program writer: CaP-X runs the task's reference
# program, see the kinds below.
#
# The word solver-patch (after the kind; only for the kinds gpt-oss-fixes,
# measure-truth-top-grasp and the two demo kinds) makes the run with this workshop's one change
# to CaP-X itself: goto_pose gives its inverse-kinematics solver the joints
# the arm holds when it has no previous answer, and asks the solver again
# until the answer no longer changes (issues/capx-goto-pose-repeat-solver.patch).
# The container script applies the patch to CaP-X inside the container, which
# Ryzers removes after the run, so the image stays as built. Such a run has
# "solver-patch" in its name and a results folder of its own. Every run,
# with or without the word, first checks that CaP-X's goto_pose in the image
# is as released and stops with "SETUP FAILURE" if it is not.
#
# The kind of run (the third argument, default capx):
#   capx             CaP-X's settings file unchanged; Gemini writes, Gemma
#                    describes the pictures. Results in outputs/gemini-3.1-flash-lite/.
#   position-check   The same, with settings written by
#                    capx_stack_check_config.py: every program ends with a
#                    measurement of both cubes, and the writer may finish only
#                    on that measurement.
#   position-check-rules
#                    The same as position-check, and the first prompt also
#                    holds three rules for moving the cube (MOTION_RULES in
#                    capx_stack_check_config.py). Results in their own folder.
#   measure, measure-beside, measure-truth, measure-sam3, measure-truth-base-box,
#   measure-truth-top-grasp
#                    No model at all: CaP-X runs a fixed program that ends with
#                    the same measurement (its own reference program, or that
#                    program changed to set the red cube down beside the green
#                    one, or the reference program with a line of the
#                    simulator's own positions printed after each step; read
#                    that run's container.log with capx_truth_report.py; or
#                    the reference program with records of the pictures and of
#                    SAM 3's masks, which capx_sam3_probe_report.py reads in
#                    the container at the run's end, its report is in
#                    container.log; or the program of measure-truth with the
#                    cube position taken from the box along the robot base's
#                    axes in place of CaP-X's fitted box, read with
#                    capx_truth_report.py as well; or that last program with
#                    a straight-down grasp at the measured cube center in
#                    place of CaP-X's grasp planner, read the same way).
#                    Neither Gemma nor the relay is started and the key
#                    file is not read, so a request to a model could only
#                    fail. Results in outputs/oracle/, CaP-X's folder for runs
#                    of a fixed program.
#   gpt-oss-fixes    GPT-OSS-20B writes one program per trial. The container
#                    script starts it on llama.cpp inside the container (port
#                    8132), so this script starts neither Gemma nor the relay
#                    and does not read the key file. The program gets the cube
#                    position and the grasp of measure-truth-top-grasp under
#                    CaP-X's own function names (capx_franka_api_with_fixes.py).
#                    The prompt is CaP-X's with one rule added to its "Key
#                    rules": after releasing the cube, move the gripper
#                    straight up before any other motion (RETRACT_RULE in
#                    capx_stack_check_config.py). Results in
#                    outputs/gpt-oss-20b/.
#   demo-red-on-green, demo-green-on-red
#                    The same as gpt-oss-fixes on the live demo's simulation
#                    and with the live demo's task for that order of the two
#                    cubes (capx_demo_scene.py, capx_demo_tasks.py): the
#                    success check answers for the order asked, and for green
#                    on red the prompt is CaP-X's with the two colour words
#                    exchanged. With the word reference-program no writer is
#                    started; CaP-X runs the task's reference program (its
#                    own, for green on red with the colour words exchanged)
#                    through the same functions. Results then in
#                    outputs/oracle/.
#
# The logs of this side (Gemma, relay, watcher, container output) and a run
# record go to runs/<run name>/ in this workshop folder. The container writes
# its own log to packages/robotics/capx/outputs/run-logs/.
set -u

key_file="$HOME/.config/gemini/key"
here="$(cd "$(dirname "$0")" && pwd)"
ryzers_folder="$(cd "$here/../third_party/Ryzers" && pwd)" || exit 3
# The Ryzers outputs folder belongs to root (the container made it), so the
# logs of this computer's side go to a folder of the user's own.
runs_base="$here/../runs"
generator="$here/capx_stack_check_config.py"
gemma_gguf=/home/tgmeinde/.cache/huggingface/hub/models--ggml-org--gemma-4-E4B-it-GGUF/snapshots/8903cb408c7df39cde2ed15fac397e6d7be92951/gemma-4-E4B-it-Q4_0.gguf
gemma_mmproj=/home/tgmeinde/.cache/huggingface/hub/models--ggml-org--gemma-4-E4B-it-GGUF/snapshots/8903cb408c7df39cde2ed15fac397e6d7be92951/mmproj-gemma-4-E4B-it-Q8_0.gguf
llama_server=/home/tgmeinde/llama.cpp/build/bin/llama-server
# Gemma 4's token budget per picture (see the header).
picture_tokens=560
relay="$here/picture_request_relay.py"
fixes_module="$here/capx_franka_api_with_fixes.py"
scene_module="$here/capx_demo_scene.py"
tasks_module="$here/capx_demo_tasks.py"
solver_patch="$here/../issues/capx-goto-pose-repeat-solver.patch"
solver_patch_script="$here/capx_solver_patch_in_ryzers.sh"
# The port and container checks, shared with capx_demo_server.sh.
. "$here/capx_host_checks.sh" || exit 3

usage="usage: $0 <number of trials, 1 to 10> [time limit in seconds, default 1080] [capx|position-check|position-check-rules|measure|measure-beside|measure-truth|measure-sam3|measure-truth-base-box|measure-truth-top-grasp|gpt-oss-fixes|demo-red-on-green|demo-green-on-red, default capx] [solver-patch, only for gpt-oss-fixes, measure-truth-top-grasp and the two demo kinds] [reference-program, only for the two demo kinds]"
trials="${1:-}"
limit="${2:-1080}"
kind="${3:-capx}"
# The words after the kind, in any order.
change=""
program_by=writer
for word in "${@:4}"; do
    case "$word" in
        solver-patch) change=solver-patch ;;
        reference-program) program_by=reference ;;
        *) echo "$usage"; exit 2 ;;
    esac
done
case "$trials" in
    ''|*[!0-9]*) echo "$usage"; exit 2 ;;
esac
if [ "$trials" -lt 1 ] || [ "$trials" -gt 10 ]; then echo "$usage"; exit 2; fi
case "$limit" in
    ''|*[!0-9]*) echo "$usage"; exit 2 ;;
esac
# Which kinds can be run with the change is the generator's to say.
if [ -n "$change" ] && ! python3 "$generator" results-name "$kind" "$change" >/dev/null; then
    echo "$usage"; exit 2
fi
# Who answers in this kind of run, where CaP-X puts the results (it names the
# folder after the program writer, "oracle" for a fixed program), and the name
# of the results folder. The container script checks that name against the
# settings' output_dir and refuses to run if they differ.
case "$kind" in
    capx)
        asks_models=yes; run_label=capx-gemini-writer-gemma-pictures
        # The name in CaP-X's franka_robosuite_cube_stack_multiturn_vdm.yaml.
        results_name=franka_robosuite_cube_stack_multiturn_vdm ;;
    position-check|position-check-rules)
        asks_models=yes; run_label="capx-$kind"
        results_name="$(python3 "$generator" results-name "$kind")" || exit 3 ;;
    measure|measure-beside|measure-truth|measure-sam3|measure-truth-base-box|measure-truth-top-grasp)
        asks_models=no; run_label="capx-position-$kind${change:+-$change}"
        # shellcheck disable=SC2086  # $change is one word or nothing
        results_name="$(python3 "$generator" results-name "$kind" $change)" || exit 3 ;;
    gpt-oss-fixes|demo-red-on-green|demo-green-on-red)
        asks_models=local; run_label="capx-$kind${change:+-$change}"
        # shellcheck disable=SC2086
        results_name="$(python3 "$generator" results-name "$kind" $change)" || exit 3 ;;
    *) echo "$usage"; exit 2 ;;
esac
demo=no
case "$kind" in
    demo-red-on-green|demo-green-on-red) demo=yes ;;
esac
program_word=""
if [ "$program_by" = reference ]; then
    if [ "$demo" != yes ]; then echo "$usage"; exit 2; fi
    program_word=reference-program
    run_label="$run_label-reference-program"
    # No program writer: for the watcher and the results folder the run is
    # one of a fixed program, like the measure kinds.
    asks_models=reference
fi
# The watcher's two limits: until CaP-X's first written file, and from one
# written file to the next.
first_limit=120
between_limit=60
case "$asks_models" in
    yes) results_parent="$ryzers_folder/packages/robotics/capx/outputs/gemini-3.1-flash-lite" ;;
    local)
        results_parent="$ryzers_folder/packages/robotics/capx/outputs/gpt-oss-20b"
        # Before CaP-X starts, the container starts the model server: 2.5 to
        # 36.3 s in the six starts of 4 December 2026
        # (outputs/run-logs/llama-server-*-model-20261204-*.log). CaP-X made its
        # results folder 25 s after the container's start on 6 December 2026
        # (runs/capx-position-measure-truth-top-grasp-20261206-105732/watch.log).
        # Limit = (36.3 + 25) x 2.
        first_limit=123
        # Between the trial's first prompt and its first program lies the
        # writer's answer: 15.4 to 36.2 s in the 20 answers of two runs of 4
        # December 2026 (the same logs, "total time"). Limit = 36.2 x 2.
        between_limit=73 ;;
    *) results_parent="$ryzers_folder/packages/robotics/capx/outputs/oracle" ;;
esac

echo "================ readiness check ================"
if [ "$asks_models" = yes ]; then
    if [ ! -f "$key_file" ]; then
        echo "SETUP FAILURE: there is no key file $key_file"
        exit 3
    fi
    if [ "$(stat -c %a "$key_file")" != 600 ]; then
        echo "REFUSED: $key_file can be read by others than its owner (mode $(stat -c %a "$key_file"), wanted 600)"
        exit 2
    fi
    # Only whether the line is there is checked; the value is not shown.
    if ! grep -q '^GEMINI_API_KEY=.' "$key_file"; then
        echo "SETUP FAILURE: $key_file has no line GEMINI_API_KEY=..."
        exit 3
    fi
    for file in "$gemma_gguf" "$gemma_mmproj" "$llama_server" "$relay"; do
        if [ ! -f "$file" ]; then echo "SETUP FAILURE: $file is missing"; exit 3; fi
    done
    ports_must_be_free 8131 11436 || exit 3
fi
if [ "$asks_models" = local ] || [ "$asks_models" = reference ]; then
    if [ ! -f "$fixes_module" ]; then echo "SETUP FAILURE: $fixes_module is missing"; exit 3; fi
fi
if [ "$demo" = yes ]; then
    for file in "$scene_module" "$tasks_module"; do
        if [ ! -f "$file" ]; then echo "SETUP FAILURE: $file is missing"; exit 3; fi
    done
fi
if [ "$asks_models" = local ]; then
    # The container shares this computer's network; its model server listens there.
    ports_must_be_free 8132 || exit 3
fi
if [ ! -f "$generator" ]; then echo "SETUP FAILURE: $generator is missing"; exit 3; fi
for file in "$solver_patch_script" "$solver_patch"; do
    if [ ! -f "$file" ]; then echo "SETUP FAILURE: $file is missing"; exit 3; fi
done
if [ ! -d "$results_parent" ]; then echo "SETUP FAILURE: $results_parent is missing; the watcher needs it"; exit 3; fi
# The watcher could not tell two containers of the image apart.
no_container_of_image ryzerdocker || exit 3
run="$run_label-$(date +%Y%m%d-%H%M%S)"
logs="$runs_base/$run"
mkdir -p "$logs" || exit 3
record="$logs/record.txt"
gemma_log="$logs/gemma.log"
relay_log="$logs/relay.log"
container_log="$logs/container.log"
fifo="$(mktemp -u "/tmp/relay-ready-$run.XXXX")"

gemma_pid=""
relay_pid=""
watch_pid=""
cleanup() {
    [ -n "$watch_pid" ] && kill "$watch_pid" 2>/dev/null
    [ -n "$relay_pid" ] && kill "$relay_pid" 2>/dev/null
    [ -n "$gemma_pid" ] && kill "$gemma_pid" 2>/dev/null
    # The script returns only when both servers have ended, so that their
    # ports are free for a run that is started right after this one.
    [ -n "$relay_pid" ] && wait "$relay_pid" 2>/dev/null
    [ -n "$gemma_pid" ] && wait "$gemma_pid" 2>/dev/null
    rm -f "$fifo"
}
trap cleanup EXIT

echo "run:          $run"
echo "kind of run:  $kind"
echo "trials:       $trials, time limit $limit s"
echo "logs:         runs/$run/ (this side), packages/robotics/capx/outputs/run-logs/ (the container)"

if [ "$asks_models" = yes ]; then
mkfifo "$fifo" || exit 3
echo "================ [1/3] picture model: Gemma 4 E4B on llama.cpp ================"
date +started-%H:%M:%S
"$llama_server" -m "$gemma_gguf" --mmproj "$gemma_mmproj" \
    --host 127.0.0.1 --port 8131 -ngl 99 -c 8192 --jinja --parallel 1 \
    --image-min-tokens "$picture_tokens" --image-max-tokens "$picture_tokens" -ub 1024 \
    --chat-template-kwargs '{"enable_thinking":false}' >"$gemma_log" 2>&1 &
gemma_pid=$!
ready=no
while IFS= read -r line; do
    case "$line" in
        *"listening on http://127.0.0.1:8131"*) ready=yes; break ;;
    esac
done < <(timeout 180 tail --pid="$gemma_pid" -n +1 -f "$gemma_log")
if [ "$ready" != yes ]; then
    echo "FAILED: the Gemma server was not ready within 180 s. The end of its log:"
    tail -n 40 "$gemma_log"
    exit 4
fi
date +ready-%H:%M:%S

echo "================ [2/3] relay to Google (holds the key) ================"
python3 "$relay" --target https://generativelanguage.googleapis.com --port 11436 \
    --key-file "$key_file" --key-name GEMINI_API_KEY --deadline 100 --per-try 30 \
    --ready "$fifo" >"$relay_log" 2>&1 &
relay_pid=$!
ready_line="$(timeout 60 cat "$fifo")"
if [ "$ready_line" != "listening 11436" ]; then
    echo "FAILED: the relay did not start (its log, which holds no key):"
    tail -n 20 "$relay_log"
    exit 4
fi
date +ready-%H:%M:%S
echo "relay is listening on 127.0.0.1:11436 (its log: $relay_log)"

cat > "$record" <<EOF
run:              $run
kind of run:      $kind
trials:           $trials
time limit:      $limit s
program writer:   gemini-3.1-flash-lite, Google Gemini API via the relay (the relay adds the key)
picture answers: Gemma 4 E4B (gemma-4-E4B-it-Q4_0.gguf with mmproj-gemma-4-E4B-it-Q8_0.gguf), llama.cpp on 127.0.0.1:8131, thinking off, token budget per picture $picture_tokens
CaP-X's name for the picture model: google/gemini-3.1-pro-preview (CaP-X's allow-list; the server is the local Gemma, see capx_cubes_gemini_writer_in_ryzers.sh)
started: $(date +%Y-%m-%d_%H:%M:%S)
EOF
elif [ "$asks_models" = local ]; then
echo "================ [1/3] and [2/3] no picture model and no relay: the program writer is started inside the container ================"
cat > "$record" <<EOF
run:              $run
kind of run:      $kind
trials:           $trials
time limit:      $limit s
program writer:   gpt-oss-20b (ggml-org/gpt-oss-20b-GGUF), llama.cpp inside the container on 127.0.0.1:8132, one program per trial
program's functions: CaP-X's FrankaControlApi with get_object_pose and sample_grasp_pose from capx_franka_api_with_fixes.py
prompt:           CaP-X's task prompt with one rule added to its Key rules (move the gripper straight up after releasing the cube; RETRACT_RULE in capx_stack_check_config.py)
picture answers: none (no picture model, no relay, no request to Google)
watcher limits:   $first_limit s until the first written file, $between_limit s between two written files
started: $(date +%Y-%m-%d_%H:%M:%S)
EOF
elif [ "$asks_models" = reference ]; then
echo "================ [1/3] and [2/3] no picture model, no relay, no program writer: CaP-X runs the task's reference program ================"
cat > "$record" <<EOF
run:              $run
kind of run:      $kind $program_word
trials:           $trials
time limit:      $limit s
program:          the reference program of the task class in capx_demo_tasks.py (CaP-X's own; for green on red with the colour words exchanged), run with CaP-X's option --use-oracle-code (no program writer, no picture model, no request to Google)
program's functions: CaP-X's FrankaControlApi with get_object_pose and sample_grasp_pose from capx_franka_api_with_fixes.py
started: $(date +%Y-%m-%d_%H:%M:%S)
EOF
else
echo "================ [1/3] and [2/3] no picture model and no relay: this kind of run asks no model ================"
cat > "$record" <<EOF
run:              $run
kind of run:      $kind
trials:           $trials
time limit:      $limit s
program:          fixed, from capx_stack_check_config.py $kind (no program writer, no picture model, no request to Google)
started: $(date +%Y-%m-%d_%H:%M:%S)
EOF
fi
if [ "$demo" = yes ]; then
    echo "simulation and task: the live demo's (capx_demo_scene.py, capx_demo_tasks.py), order ${kind#demo-}; the success check answers for that order" | tee -a "$record"
fi
if [ -n "$change" ]; then
    capx_state="changed inside the container by issues/${solver_patch##*/}, sha256 $(sha256sum "$solver_patch" | cut -d' ' -f1) (goto_pose gives its solver the joints the arm holds when it has no previous answer, and asks again until the answer no longer changes)"
else
    capx_state="as released (checked in the container before the run)"
fi
echo "CaP-X's goto_pose: $capx_state" | tee -a "$record"

echo "================ [3/3] container: CaP-X cube stacking ================"
cp "$here/capx_cubes_gemini_writer_in_ryzers.sh" "$generator" "$here/capx_sam3_probe_report.py" "$fixes_module" \
    "$scene_module" "$tasks_module" "$solver_patch_script" "$solver_patch" "$ryzers_folder/llamacpp_cache/" || exit 3
date +started-%H:%M:%S
cd "$ryzers_folder" || exit 3
snapshot="$logs/stall-snapshot.txt"
watch_log="$logs/watch.log"
echo "watcher: progress lines per trial start, first program, saved turn and trial end; logs runs/$run/watch.log"
python3 -u "$here/capx_run_watch.py" "$results_parent" "$results_name" "$snapshot" \
    --trials "$trials" --first "$first_limit" --between "$between_limit" --stop 30 --image ryzerdocker \
    > >(tee -a "$watch_log") 2>&1 &
watch_pid=$!
start_s=$(date +%s)
timeout --foreground --kill-after=30 "$limit" ../../.venv-ryzers/bin/ryzers run --name ryzerdocker \
    "bash /root/.cache/capx_cubes_gemini_writer_in_ryzers.sh $trials $run $results_name $kind $change $program_word" 2>&1 | tee "$container_log"
code="${PIPESTATUS[0]}"
elapsed=$(( $(date +%s) - start_s ))
date +ended-%H:%M:%S
if [ "$code" -eq 124 ] || { [ "$code" -eq 137 ] && [ "$elapsed" -ge $((limit - 1)) ]; }; then
    echo "TIME LIMIT: the run passed its $limit s limit and is reported as failed"
    kill "$watch_pid" 2>/dev/null
    wait "$watch_pid" 2>/dev/null
    docker ps -q --filter ancestor=ryzerdocker | xargs -r docker kill >/dev/null
    code=8
else
    wait "$watch_pid"
    watch_code=$?
    if [ "$watch_code" -eq 3 ]; then
        echo "STALLED: the watcher saw no file written within its limit and stopped the run (watch log: runs/$run/watch.log); the container's exit status was $code"
        code=9
    elif [ "$watch_code" -ne 0 ]; then
        echo "WATCHER FAILED: the watcher itself ended with exit status $watch_code (watch log: runs/$run/watch.log); the container's exit status was $code. The run has no trusted progress record."
        code=10
    fi
fi
echo "run $run ended with exit status $code (logs in packages/robotics/capx/outputs/run-logs)"
echo "ended: $(date +%Y-%m-%d_%H:%M:%S) exit status $code" >> "$record"
exit "$code"
