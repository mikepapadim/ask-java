#!/usr/bin/env bash
# Starts the app on http://<host>:8080 : the JVector graph is built on the GPU, both models are loaded on the GPU.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ASK_ROOT"
[ -f data/vectors.f32 ] || { echo "no index yet: run bin/index.sh first" >&2; exit 1; }
[ -f target/quarkus-app/quarkus-run.jar ] || bash bin/build.sh
# the extension finds the chat model in the models/ cache layout: <owner>_<name>/<name>-<quant>.gguf + .finished
mkdir -p models/local_Qwen3.8-27B
ln -sf "$ASK_CHAT_MODEL" models/local_Qwen3.8-27B/Qwen3.8-27B-Q4_0.gguf
touch models/local_Qwen3.8-27B/.finished
exec java "${ASK_JVM[@]}" -jar target/quarkus-app/quarkus-run.jar
