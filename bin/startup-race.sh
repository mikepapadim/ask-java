#!/usr/bin/env bash
# Starts the app twice, without and with the Leyden AOT cache, and prints for each how long it took from `java` to
# ready, and how long the first question took to its first answer token (which loads the 27B model and compiles its
# GPU kernels: much more Java code runs there than at start-up). Needs build/ask.aot (bin/train-aot.sh) and a free GPU.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ASK_ROOT"
[ -f build/ask.aot ] || { echo "no AOT cache: run bin/train-aot.sh first" >&2; exit 1; }
PORT=${ASK_RACE_PORT:-8089}
start() {   # $1 = label, then extra JVM flags
  local label=$1 log=$ASK_ROOT/build/race-$1.log; shift
  mkdir -p "$ASK_ROOT/build/run" && cd "$ASK_ROOT/build/run"
  java "${ASK_JVM[@]}" "$@" -Dquarkus.http.port="$PORT" -jar "$ASK_ROOT/target/quarkus-app/quarkus-run.jar" > "$log" 2>&1 &
  local pid=$!
  until grep -q "Listening on" "$log"; do kill -0 $pid 2>/dev/null || { tail -20 "$log" >&2; exit 1; }; sleep 0.2; done
  local ready ttft
  ready=$(grep -o "ready [0-9,]* ms" "$log" | grep -o "[0-9,]*")
  ttft=$(curl -sN --max-time 600 "localhost:$PORT/api/ask?q=What%20are%20virtual%20threads%3F" | grep -o '"ttftMillis":[0-9]*' | grep -o "[0-9]*$")
  printf "  %-18s ready %6s ms    first question, first token %'7d ms\n" "$label" "$ready" "$ttft"
  kill -TERM $pid; wait $pid || true
  cd "$ASK_ROOT"
}
echo "From \`java\` to ready (GPU index build and embedding model included), then the first question's first token"
echo "(loading Qwen3.8-27B and compiling its GPU kernels included):"
start "plain JVM"
start "Leyden AOT cache" -XX:AOTCache="$ASK_ROOT/build/ask.aot"
