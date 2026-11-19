#!/usr/bin/env bash
# Starts the app twice, without and with the Leyden AOT cache, and prints how long each took from `java` to ready.
# Needs build/ask.aot (bin/train-aot.sh). Each start includes the GPU index build and the embedding model load.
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
  printf "  %-22s %s\n" "$label" "$(grep -o "ready [0-9,]* ms after" "$log")"
  kill -TERM $pid; wait $pid || true
  cd "$ASK_ROOT"
}
echo "From \`java\` to ready (GPU index build and embedding model load included):"
start "plain JVM"
start "Leyden AOT cache" -XX:AOTCache="$ASK_ROOT/build/ask.aot"
