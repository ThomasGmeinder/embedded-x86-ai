#!/usr/bin/env bash
# GaP (Graph-as-Policy) writes a graph for one task sentence with its own
# generator, `gap generate`, exactly as AMD's Ryzers package for GaP ships it,
# with the writing model on this computer. Then GaP checks the graph itself.
# It runs INSIDE the image that `ryzers build gap` makes.
#
# This script only holds the commands of the Ryzers GaP README
# (third_party/Ryzers/packages/robotics/gap/README.md, "Generate and run a
# graph": `gap generate "<sentence>" ... --out <folder>`, then
# `gap run <folder>/task_00 --validate-only`) so that they are one logged job.
# Nothing of GaP is changed and no graph, prompt or motion code is added.
#
# Usage, from the Ryzers folder on the computer (the script is copied to
# packages/robotics/gap/outputs, which Ryzers maps to
# /ryzers/graph-as-policy/outputs):
#
#   ryzers run --name gap "bash /ryzers/graph-as-policy/outputs/gap_generate_graph_in_ryzers.sh <name> <task sentence>"
#
#   <name>: the new folder outputs/<name> that GaP writes the graph into; the
#         graph itself lands in outputs/<name>/task_00 (GaP
#         docs/source/authoring/generation.md, "The output lands in a task_00
#         subdirectory"). This job's own files (the writer's settings, the
#         logs, the exit statuses) go to outputs/<name>-generate.
#   <task sentence>: the words of the task. Ryzers hands the command over word
#         by word, so the script joins every word after <name> with one space.
#
# The writing model: the README names OpenRouter with a hosted model. Here the
# writer is the server that gap_model_server_in_ryzers.sh starts on this
# computer. GaP documents that route: a settings file with `provider:
# openrouter`, the model and `endpoint: http://host:port/v1`, "local
# OpenAI-compatible server, no key needed" (GaP
# docs/source/authoring/llm-providers.md, "openrouter (default; any
# OpenAI-compatible endpoint)"). The file this script writes holds those three
# lines and nothing else, so every other setting is GaP's default. The model's
# name is read from the server's own answer, and no key is set.
#
# Exit status: 0 = GaP wrote a graph and its own check passed;
# 10 = `gap generate` wrote no graph (its own exit status is in
# outputs/<name>-generate/generate.exit); 11 = a graph was written, and
# `gap run --validate-only` did not pass; 2 = refused; 3 = setup failure.
set -u

usage="usage: $0 <name of the new folder under outputs/> <task sentence>"
name="${1:-}"
case "$name" in
    ""|*[!A-Za-z0-9_-]*) echo "$usage"; exit 2 ;;
esac
shift
sentence="$*"
if [ -z "$sentence" ]; then
    echo "$usage"
    exit 2
fi

server=http://127.0.0.1:11434/v1
out="outputs/$name"
job="outputs/$name-generate"
settings="$job/writer.yaml"
# Python writes each line when it is printed, so the job's log is live.
export PYTHONUNBUFFERED=1

cd /ryzers/graph-as-policy || exit 3

echo "================ readiness check ================"
# No hosted service: with a key or another provider set, GaP could send the
# task somewhere else than to this computer. With a cache folder set, GaP
# would replay an earlier answer instead of asking the model.
for variable in OPENROUTER_API_KEY GAP_LLM_PROVIDER GAP_LLM_CACHE_DIR; do
    if [ -n "${!variable:-}" ]; then
        echo "REFUSED: $variable is set in the container; the writer must be the model on this computer, asked anew"
        exit 2
    fi
done
for folder in "$out" "$job"; do
    if [ -e "$folder" ]; then
        echo "REFUSED: $folder is already there; a new graph gets a new name, so that no earlier result is mixed in"
        exit 2
    fi
done
if ! models="$(curl -sS --max-time 10 "$server/models")"; then
    echo "SETUP FAILURE: no model server answers at $server (start gap_model_server_in_ryzers.sh first)"
    exit 3
fi
if ! model_id="$(printf '%s' "$models" | python3 -c 'import json, sys; print(json.load(sys.stdin)["data"][0]["id"])')"; then
    echo "SETUP FAILURE: the server at $server names no model. Its answer: $models"
    exit 3
fi
mkdir -p "$job" || exit 3
# GaP docs/source/authoring/llm-providers.md, the example "vllm.yaml".
cat > "$settings" <<EOF
llm:
  provider: openrouter
  model: $model_id
  endpoint: $server
EOF
echo "task sentence: $sentence"
echo "graph folder:  $out/task_00 (on the computer: third_party/Ryzers/packages/robotics/gap/$out/task_00)"
echo "job folder:    $job"
echo "writing model: $model_id at $server"
echo "--- the writer's settings file, $settings"
cat "$settings"

echo "--- one real request through GaP's own writer code (gap/agent/config.py, PipelineConfig.from_yaml; gap/agent/llm.py, complete)"
if ! python3 - "$settings" <<'EOF'
import asyncio
import sys

from gap.agent import PipelineConfig, llm

writer = PipelineConfig.from_yaml(sys.argv[1]).llm
print(
    "GaP read from the file: provider", writer.provider, "| model", writer.model,
    "| endpoint", writer.endpoint, "| temperature", writer.temperature,
    "| answer tokens at most", writer.max_tokens,
    "| requests at once", writer.max_concurrent_requests,
)
answer = asyncio.run(llm.complete(
    writer,
    system="You answer with one word.",
    messages=[{"role": "user", "content": "Which colour is a ripe banana?"}],
))
print("the model's answer:", repr(answer))
if not isinstance(answer, str) or not answer.strip():
    sys.exit("the server returned no text")
EOF
then
    echo "SETUP FAILURE: the writing model did not answer a request sent by GaP's own writer code"
    exit 3
fi

echo "================ gap generate ================"
date +started-%H:%M:%S
started="$(date +%s)"
# README, "Generate and run a graph". --config stands where the README has
# --provider and --model, because the local endpoint can only be named there.
gap generate "$sentence" --config "$settings" --out "$out" 2>&1 | tee "$job/generate.log"
code="${PIPESTATUS[0]}"
date +ended-%H:%M:%S
echo "gap generate ended with exit status $code after $(($(date +%s) - started)) seconds"
echo "$code" > "$job/generate.exit"
if [ "$code" -ne 0 ]; then
    echo "RESULT: GaP's generator wrote no graph with this model (exit status $code; 1 means generation failed, GaP docs/source/authoring/generation.md, \"Exit codes\")"
    exit 10
fi
echo "--- what GaP wrote"
find "$out" -type f | sort

echo "================ gap run --validate-only ================"
# README, "Generate and run a graph"; GaP's documentation says to always do
# this, because generation can end well with errors left in the graph
# (docs/source/authoring/generation.md, "Generation can succeed with residual
# validation errors").
gap run "$out/task_00" --validate-only 2>&1 | tee "$job/validate.log"
code="${PIPESTATUS[0]}"
echo "gap run --validate-only ended with exit status $code"
echo "$code" > "$job/validate.exit"
if [ "$code" -ne 0 ]; then
    echo "RESULT: GaP's generator wrote a graph, and GaP's own check does not pass it"
    exit 11
fi
echo "RESULT: GaP's generator wrote a graph and GaP's own check passes it: $out/task_00"
exit 0
