#!/usr/bin/env bash
# Builds the knowledge base once: JEP pages (fetched if missing) -> chunks -> Qwen3-Embedding vectors on the GPU.
#   bin/index.sh [jeps-dir] [markdown-dir...]      writes data/chunks.tsv and data/vectors.f32
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ASK_ROOT"
JEPS=${1:-$ASK_ROOT/corpus/jeps}; shift || true
[ -s "$JEPS/list.txt" ] || bash tools/fetch-jeps.sh "$JEPS"
[ -f target/quarkus-app/quarkus-run.jar ] || bash bin/build.sh
CP="target/quarkus-app/app/*:target/quarkus-app/lib/main/*"
exec java "${ASK_JVM[@]}" -cp "$CP" javaone.ask.Indexer "$ASK_EMBEDDING_MODEL" "$ASK_ROOT/data" "$JEPS" "$@"
