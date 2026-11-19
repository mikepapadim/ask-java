#!/usr/bin/env bash
# Starts the app on http://<host>:8080 : the JVector graph is built on the GPU, both models are loaded on the GPU.
# Uses the Leyden AOT cache (build/ask.aot, from bin/train-aot.sh) when there is one for this build; ASK_AOT=0 skips it.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ASK_ROOT"
[ -f data/vectors.f32 ] || { echo "no index yet: run bin/index.sh first" >&2; exit 1; }
[ -f target/quarkus-app/quarkus-run.jar ] || bash bin/build.sh
AOT=()
if [ "${ASK_AOT:-1}" != 0 ]; then
  if [ build/ask.aot -nt target/quarkus-app/quarkus-run.jar ]; then
    AOT=(-XX:AOTCache="$ASK_ROOT/build/ask.aot")
  else
    echo "(no Leyden AOT cache for this build: bin/train-aot.sh makes one)" >&2
  fi
fi
# an empty working directory: the TornadoVM argfile puts "." on the module path, and an AOT cache needs it empty
mkdir -p build/run && cd build/run
exec java "${ASK_JVM[@]}" "${AOT[@]}" "$@" -jar "$ASK_ROOT/target/quarkus-app/quarkus-run.jar"
