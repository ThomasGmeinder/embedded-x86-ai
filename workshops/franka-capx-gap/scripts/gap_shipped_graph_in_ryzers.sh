#!/usr/bin/env bash
# One of the two graphs that GaP (Graph-as-Policy) ships, run several times on
# a simulated Franka Panda arm, exactly as AMD's Ryzers package for GaP ships
# it, with the picture questions answered by a model on this computer or, for
# the comparison, by Google's Gemini.
# It runs INSIDE the image that `ryzers build gap` makes.
#
# This script only holds the commands of the Ryzers GaP README
# (third_party/Ryzers/packages/robotics/gap/README.md, "Run an existing graph"
# and "Grocery packing") so that the runs are one logged job. Nothing of GaP
# is changed and no graph, prompt or motion code is added.
#
# Usage, from the Ryzers folder on the computer (the script is copied to
# packages/robotics/gap/outputs, which Ryzers maps to
# /ryzers/graph-as-policy/outputs):
#
#   ryzers run --name gap "bash /ryzers/graph-as-policy/outputs/gap_shipped_graph_in_ryzers.sh <local|google> <quickstart|grocery> <runs>"
#
#   local:  the picture questions go to the model server on this computer.
#   google: they go to Google's Gemini API (see "The picture model" below);
#         start this form through gap_graph_with_google_pictures.sh, which
#         reads the key.
#   quickstart: examples/libero_quickstart/graph on libero_object_all_variance/0
#         (a soup can is grasped and placed in a basket).
#   grocery:    examples/grocery_packing_pyroki/packing_graph on
#         libero_object_packing/0 (groceries are packed into a basket).
#   <runs>: how many `gap run` calls follow one another; 0 does the readiness
#         check only. `gap run` has no option for a seed or a number of
#         trials; by GaP's code every call starts from the same scene
#         (gap/cli/run.py, the call gap.connector.sim without a seed).
#
# A second form runs a graph that GaP's own generator wrote
# (gap_generate_graph_in_ryzers.sh), with the same commands (README,
# "Generate and run a graph": `gap run outputs/<name>/task_00 --sim
# <suite>/<task>`):
#
#   ryzers run --name gap "bash /ryzers/graph-as-policy/outputs/gap_shipped_graph_in_ryzers.sh <local|google> outputs/<name>/task_00 <runs> <suite>/<task>"
#
# The picture model: GaP's picture tool asks an OpenAI-compatible server when
# GAP_VLM_BASE_URL is set (GaP docs/source/examples/libero-quickstart.md, "VLM
# provider": "pointing at any other such endpoint ... just needs a base-URL
# override", with GAP_VLM_MODEL and, "only if the endpoint requires one",
# GAP_VLM_API_KEY).
# - local: the server is the one gap_model_server_in_ryzers.sh starts. The
#   model's name is read from the server's own answer, and no key is set.
# - google: the server is Google's OpenAI-compatible address of the Gemini API
#   (https://ai.google.dev/gemini-api/docs/openai) and the model is
#   gemini-3.1-flash-lite, the model Google names as the replacement of GaP's
#   default gemini-3.1-flash-lite-preview. This departs from the Ryzers
#   README, which sends the questions to OpenRouter. The key reaches the
#   container under the name OPENROUTER_API_KEY, because that is the one key
#   variable Ryzers passes in (packages/robotics/gap/config.yaml,
#   docker_extra_run_flags); this script moves it to GAP_VLM_API_KEY at once.
#   The key is never printed.
#   The requests go through picture_request_relay.py, started by this script
#   in the container: Google's free tier refuses requests under load, GaP's
#   picture tool gives up after three tries, and the relay sends a refused
#   request again until it is answered. Its lines in the job's log begin with
#   "relay:".
#
# GaP's defaults are left as they are. One of them matters for repeated runs:
# the perception skill keeps its answers in a cache keyed on the picture and
# the model (GaP docs/source/reference/faq.md, "Perception returns stale
# results when I re-run the same scene"), so a later run of the same scene
# replays the first run's answer instead of asking the picture model again.
# GaP says so itself in each run's log ("perceiving-objects cache MISS" when
# it asks, "cache HIT" when it replays); the script counts those lines.
set -u

usage="usage: $0 <local|google> <quickstart|grocery> <number of runs, 0 = readiness check only>
   or: $0 <local|google> outputs/<name>/task_00 <number of runs, 0 = readiness check only> <suite>/<task>"
pictures="${1:-}"
which="${2:-}"
count="${3:-}"
case "$pictures" in
    local|google) ;;
    *) echo "$usage"; exit 2 ;;
esac
case "$which" in
    quickstart) graph=examples/libero_quickstart/graph; sim=libero_object_all_variance/0; label=quickstart ;;
    grocery) graph=examples/grocery_packing_pyroki/packing_graph; sim=libero_object_packing/0; label=grocery ;;
    outputs/*/task_00)
        graph="$which"
        sim="${4:-}"
        label="$(basename "$(dirname "$which")")-runs"
        case "$sim" in
            */*) ;;
            *) echo "$usage"; exit 2 ;;
        esac
        ;;
    *) echo "$usage"; exit 2 ;;
esac
case "$count" in
    ""|*[!0-9]*) echo "$usage"; exit 2 ;;
esac

hub=/root/.cache/huggingface/hub
run="$label-$pictures-$(date +%Y%m%d-%H%M%S)"
out="outputs/$run"
# Python writes each line when it is printed, so the job's log is live.
export PYTHONUNBUFFERED=1

cd /ryzers/graph-as-policy || exit 3

echo "================ readiness check ================"
if [ ! -f "$graph/workflow.json" ]; then
    echo "SETUP FAILURE: there is no graph at $graph (no workflow.json in it)"
    exit 3
fi
for model in facebook/sam3 IDEA-Research/grounding-dino-base; do
    if [ ! -d "$hub/models--${model//\//--}" ]; then
        echo "SETUP FAILURE: $model is not in this computer's Hugging Face cache ($hub)"
        exit 3
    fi
done
# Another provider set in the container would send the pictures somewhere else
# than to the one server this run names.
for variable in GAP_VLM_PROVIDER GAP_LLM_PROVIDER; do
    if [ -n "${!variable:-}" ]; then
        echo "REFUSED: $variable is set in the container; the picture questions must go to the one server of this run"
        exit 2
    fi
done
if [ "$pictures" = local ]; then
    # No hosted service: with a key set, GaP could send it along.
    for variable in OPENROUTER_API_KEY GAP_VLM_API_KEY; do
        if [ -n "${!variable:-}" ]; then
            echo "REFUSED: $variable is set in the container; the picture questions must stay on this computer"
            exit 2
        fi
    done
    server=http://127.0.0.1:11434/v1
    if ! models="$(curl -sS --max-time 10 "$server/models")"; then
        echo "SETUP FAILURE: no model server answers at $server (start gap_model_server_in_ryzers.sh first)"
        exit 3
    fi
    if ! model_id="$(printf '%s' "$models" | python3 -c 'import json, sys; print(json.load(sys.stdin)["data"][0]["id"])')"; then
        echo "SETUP FAILURE: the server at $server names no model. Its answer: $models"
        exit 3
    fi
else
    if [ -z "${OPENROUTER_API_KEY:-}" ]; then
        echo "SETUP FAILURE: no key reached the container; start this form through gap_graph_with_google_pictures.sh"
        exit 3
    fi
    # GaP's picture tool reads GAP_VLM_API_KEY first. The other name is unset,
    # so that nothing in the container can take it for an OpenRouter key.
    export GAP_VLM_API_KEY="$OPENROUTER_API_KEY"
    unset OPENROUTER_API_KEY
    google=https://generativelanguage.googleapis.com/v1beta/openai
    model_id=gemini-3.1-flash-lite
    # Google's free tier refuses requests under load ("503 ... high demand"),
    # and GaP's picture tool gives up a run after three tries. The relay
    # stands between the two and sends a refused request again; it changes
    # neither the request nor the answer (picture_request_relay.py).
    relay_script="$(dirname "$0")/picture_request_relay.py"
    relay_port=11435
    if [ ! -f "$relay_script" ]; then
        echo "SETUP FAILURE: $relay_script is not there (copy it beside this script)"
        exit 3
    fi
    mkdir -p "$out" || exit 3
    # The relay writes one line into this named pipe when it listens; the
    # script waits for that line. Opened for reading and writing, so that
    # neither side blocks on the other's opening.
    ready="$out/relay.ready"
    mkfifo "$ready" || exit 3
    exec 9<>"$ready"
    python3 "$relay_script" --target "$google" --port "$relay_port" --ready "$ready" &
    relay_pid=$!
    trap 'kill "$relay_pid" 2>/dev/null' EXIT
    if ! read -r -t 20 -u 9 line || [ "$line" != "listening $relay_port" ]; then
        echo "SETUP FAILURE: the relay did not start on port $relay_port"
        exit 3
    fi
    exec 9<&-
    rm -f "$ready"
    server="http://127.0.0.1:$relay_port"
    echo "the relay at $server sends every picture request to $google"
    if ! models="$(curl -sS --max-time 120 -H "Authorization: Bearer $GAP_VLM_API_KEY" "$server/models")"; then
        echo "SETUP FAILURE: Google's address $google does not answer through the relay"
        exit 3
    fi
    if ! printf '%s' "$models" | python3 -c 'import json, sys; sys.exit(0 if any(m.get("id") == "models/" + sys.argv[1] for m in json.load(sys.stdin).get("data", [])) else 1)' "$model_id"; then
        answer="${models//$GAP_VLM_API_KEY/<key hidden>}"
        echo "SETUP FAILURE: Google's model list for this key does not name $model_id. The start of its answer: ${answer:0:300}"
        exit 3
    fi
fi
export GAP_VLM_BASE_URL="$server"
export GAP_VLM_MODEL="$model_id"
mkdir -p "$out" || exit 3
echo "run:           $run"
echo "graph:         $graph"
echo "simulator:     $sim"
echo "picture model: $GAP_VLM_MODEL at $GAP_VLM_BASE_URL"
echo "results:       $out (on the computer: third_party/Ryzers/packages/robotics/gap/$out)"

echo "--- GaP's own check with a one-token request to the picture model (gap check --probe); the whole text is in $out/gap-check-probe.txt"
gap check --probe > "$out/gap-check-probe.txt" 2>&1
echo "gap check --probe ended with exit status $?"
sed '/^registries/q' "$out/gap-check-probe.txt"
grep -E '^\[registry|grounding-dino:|sam3:|vlm:|bundle\(s\)' "$out/gap-check-probe.txt"

echo "--- one real picture request through GaP's own picture tool (open-robot-skills/tools/vlm/tools.py, query)"
if ! python3 - <<'EOF'
import sys

import numpy as np

sys.path.insert(0, "/ryzers/open-robot-skills/tools/vlm")
import tools

picture = np.zeros((384, 384, 3), dtype=np.uint8)
picture[..., 0] = 255
answer = tools.query("What colour fills this picture? Answer with one word.", image=picture)["text"]
print("the model's answer:", repr(answer))
if not isinstance(answer, str) or not answer.strip():
    sys.exit("the server returned no text in message.content, which is the only field GaP reads")
EOF
then
    echo "SETUP FAILURE: the picture model did not answer a picture request"
    exit 3
fi

echo "--- the graph is valid and its tools are present (gap run --validate-only)"
if ! gap run "$graph" --sim "$sim" --validate-only; then
    echo "SETUP FAILURE: gap run --validate-only failed for $graph"
    exit 3
fi
if [ "$count" -eq 0 ]; then
    echo "readiness check only: no run was asked for"
    exit 0
fi

for i in $(seq 1 "$count"); do
    n="$(printf %02d "$i")"
    echo "================ run $n of $count ================"
    date +started-%H:%M:%S
    # README, "Run an existing graph" / "Grocery packing". --trace-dir is
    # GaP's own option; it keeps each run's video and trace in its own folder.
    gap run "$graph" --sim "$sim" --trace-dir "$out/run_$n" 2>&1 | tee "$out/run_$n.log"
    code="${PIPESTATUS[0]}"
    date +ended-%H:%M:%S
    echo "gap run ended with exit status $code"
    echo "$code" > "$out/run_$n.exit"
    echo "GaP's perception cache in this run: $(grep -c 'cache MISS' "$out/run_$n.log") asked (MISS), $(grep -c 'cache HIT' "$out/run_$n.log") replayed (HIT)"
done

echo "================ what the runs left ================"
# Counted is the line GaP prints after a run (gap/cli/run.py):
# "reward: <number>  success=True|False".
succeeded=0
reported=0
summary="$out/summary.txt"
{
    echo "graph: $graph"
    echo "simulator task: $sim"
    echo "picture model: $GAP_VLM_MODEL"
} > "$summary"
for i in $(seq 1 "$count"); do
    n="$(printf %02d "$i")"
    result="$(grep -E '^reward: .* success=(True|False)' "$out/run_$n.log" | tail -n 1)"
    graph_result="$(grep -E '^(SUCCESS|FAILURE) \(exit=' "$out/run_$n.log" | tail -n 1)"
    video=no
    [ -f "$out/run_$n/run_video.mp4" ] && video=yes
    if [ -n "$result" ]; then
        reported=$((reported + 1))
        case "$result" in
            *success=True*) succeeded=$((succeeded + 1)) ;;
        esac
    fi
    echo "run $n: ${result:-no result line} | ${graph_result:-no graph line} | gap run exit status $(cat "$out/run_$n.exit") | video: $video | perception asked $(grep -c 'cache MISS' "$out/run_$n.log"), replayed $(grep -c 'cache HIT' "$out/run_$n.log")" >> "$summary"
done
echo "success=True in $succeeded of $count runs; $reported of $count runs printed a result line" >> "$summary"
cat "$summary"
if [ "$reported" -ne "$count" ]; then
    echo "INCOMPLETE: $((count - reported)) run(s) printed no result line"
    exit 7
fi
exit 0
