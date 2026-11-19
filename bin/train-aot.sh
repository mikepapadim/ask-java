#!/usr/bin/env bash
# Project Leyden (JDK 25): records an AOT cache from one training run of the app, so later starts skip finding, reading,
# verifying and linking the classes that run used.
#   bin/train-aot.sh        -> build/ask.aot, used by bin/run.sh from then on (until the next bin/build.sh)
# The training run starts the app (GPU index build, embedding model), asks one question (so the 27B model, the Quarkus
# LangChain4j AI service and the REST stream are exercised too), and stops it; the JVM writes the cache as it exits.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ASK_ROOT"
[ -f data/vectors.f32 ] || { echo "no index yet: run bin/index.sh first" >&2; exit 1; }
[ -f target/quarkus-app/quarkus-run.jar ] || bash bin/build.sh
PORT=${ASK_TRAIN_PORT:-8089}
LOG=$ASK_ROOT/build/train-aot.log
rm -f build/ask.aot
mkdir -p build/run-train && cd build/run-train      # empty: the argfile puts "." on the module path
echo "training run (port $PORT, log $LOG)..."
java "${ASK_JVM[@]}" -XX:AOTCacheOutput="$ASK_ROOT/build/ask.aot" -Dquarkus.http.port="$PORT" \
  -jar "$ASK_ROOT/target/quarkus-app/quarkus-run.jar" > "$LOG" 2>&1 &
PID=$!
until grep -q "Listening on" "$LOG"; do
  kill -0 $PID 2>/dev/null || { echo "the training run stopped:" >&2; tail -20 "$LOG" >&2; exit 1; }
  sleep 1
done
echo "  started; asking one question through all four steps..."
curl -sN --max-time 600 "localhost:$PORT/api/ask?q=What%20are%20virtual%20threads%3F" > /dev/null
echo "  stopping; the JVM writes the AOT cache as it exits..."
kill -TERM $PID
wait $PID || true
[ -f "$ASK_ROOT/build/ask.aot" ] || { echo "no AOT cache was written:" >&2; grep -i aot "$LOG" | tail -5 >&2; exit 1; }
ls -la "$ASK_ROOT/build/ask.aot"
echo "bin/run.sh now starts with it."
