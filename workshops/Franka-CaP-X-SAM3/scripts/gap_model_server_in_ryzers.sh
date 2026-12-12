#!/usr/bin/env bash
# The model server for GaP (Graph-as-Policy): llama.cpp's llama-server with a
# model from this computer's Hugging Face cache. It runs INSIDE the image that
# `ryzers build capx llamacpp` makes, because that image holds llama.cpp; the
# GaP image holds none. GaP runs in its own container and reaches this server
# at http://127.0.0.1:8132/v1, because Ryzers starts every container with
# --network=host.
#
# The command is the one of the Ryzers CaP-X README
# (third_party/Ryzers/packages/robotics/capx/README.md, "Local LLM:
# llama.cpp") with three values taken from this script's arguments: the model,
# the context size and the number of slots. The README's values are
# ggml-org/gpt-oss-20b-GGUF, 8192 and 1. The port is 8132 where the README has
# 11434: on this computer the editor Cursor listens on 11434 (found on
# 12 December 2026). The server stays in the foreground
# and writes to the job's log; it ends when its container is stopped.
#
# Usage, from the Ryzers folder on the computer (the script is copied to
# llamacpp_cache, which Ryzers maps to /root/.cache):
#
#   ryzers run --name ryzerdocker "bash /root/.cache/gap_model_server_in_ryzers.sh <repository[:quantisation]> <context size> <slots>"
#
#   <repository[:quantisation]>: a GGUF repository on Hugging Face that is
#         already in this computer's Hugging Face cache, for example
#         ggml-org/gemma-4-E4B-it-GGUF:Q4_0. llama-server takes the picture
#         file of the repository (its "mmproj" projector) by itself.
#   <context size>: tokens for all slots together (llama-server --ctx-size).
#   <slots>: how many requests the server answers at once (--parallel).
#
# Every model runs on this computer; the script stops if the repository is
# not in the cache, so that a start downloads no model unseen.
set -u

usage="usage: $0 <Hugging Face repository[:quantisation]> <context size in tokens> <number of slots>"
model="${1:-}"
context="${2:-}"
slots="${3:-}"
case "$model" in
    ""|*" "*) echo "$usage"; exit 2 ;;
esac
case "$context" in
    ""|*[!0-9]*) echo "$usage"; exit 2 ;;
esac
case "$slots" in
    ""|*[!0-9]*) echo "$usage"; exit 2 ;;
esac

hub=/root/.cache/huggingface/hub
repository="${model%%:*}"
folder="$hub/models--${repository//\//--}"

echo "================ readiness check ================"
# The computer's Hugging Face cache already holds SAM 3. Seeing it here proves
# that the cache is the one mapped into the container.
if [ ! -d "$hub/models--facebook--sam3" ]; then
    echo "SETUP FAILURE: $hub does not show this computer's Hugging Face cache (facebook/sam3 is not in it)"
    exit 3
fi
if [ ! -d "$folder" ]; then
    echo "SETUP FAILURE: $repository is not in the Hugging Face cache ($folder)"
    exit 3
fi
# Ryzers' own llama.cpp test adds this folder to the search path
# (packages/llm/llamacpp/test.sh); the image itself does not.
export PATH=/ryzers/llamacpp/build/bin:$PATH
if ! command -v llama-server >/dev/null; then
    echo "SETUP FAILURE: llama-server is not in the image; build with: ryzers build capx llamacpp"
    exit 3
fi
echo "model:        $model"
echo "in the cache: $(du -shL "$folder/snapshots" | cut -f1) in $folder"
echo "context size: $context tokens for $slots slot(s)"
echo "address:      http://127.0.0.1:8132/v1"

echo "================ llama-server ================"
date +started-%H:%M:%S
exec llama-server -hf "$model" \
  --host 127.0.0.1 --port 8132 \
  --n-gpu-layers 999 --ctx-size "$context" --parallel "$slots" \
  --jinja --flash-attn on \
  --reasoning-format auto --temp 1.0 --top-p 1.0 --top-k 0
