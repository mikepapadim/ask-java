#!/usr/bin/env bash
# Builds the Quarkus app (target/quarkus-app). The dependencies that are not released yet must be in ~/.m2 first:
# see README.md, "Dependencies that are not released yet".
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ASK_ROOT"
mvn -q -DskipTests package
echo "built $ASK_ROOT/target/quarkus-app/quarkus-run.jar"
