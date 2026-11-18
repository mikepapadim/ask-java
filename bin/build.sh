#!/usr/bin/env bash
# Builds the Quarkus app (target/quarkus-app). The dependencies that are not released yet must be in ~/.m2 first:
# see README.md, "Dependencies that are not released yet".
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ASK_ROOT"
# The jitLLM provider resolves the chat model at build time, in its cache layout under models/:
# <owner>_<name>/<name>-<quantization>.gguf plus a .finished marker. Point it at the local GGUF.
[ -f "$ASK_CHAT_MODEL" ] || { echo "no chat model at $ASK_CHAT_MODEL (set ASK_CHAT_MODEL)" >&2; exit 1; }
mkdir -p models/local_Qwen3.8-27B
ln -sf "$ASK_CHAT_MODEL" models/local_Qwen3.8-27B/Qwen3.8-27B-Q4_0.gguf
touch models/local_Qwen3.8-27B/.finished
mvn -q -DskipTests clean package
echo "built $ASK_ROOT/target/quarkus-app/quarkus-run.jar"
