#!/usr/bin/env bash
# Fetches the OpenJDK JEP index and every JEP page (politely: one at a time, a pause between requests) into
# ~/javaone/corpus/jeps/NNN.html. Pages already on disk are skipped.
set -euo pipefail
OUT=${1:-$(cd "$(dirname "$0")/.." && pwd)/corpus/jeps}
mkdir -p "$OUT"
curl -s -A "javaone-demo-corpus" https://openjdk.org/jeps/0 -o "$OUT/index.html"
grep -oE 'href="[0-9]+"' "$OUT/index.html" | grep -oE '[0-9]+' | sort -n -u > "$OUT/list.txt"
echo "$(wc -l < "$OUT/list.txt") JEPs listed"
while read -r n; do
  [ -s "$OUT/$n.html" ] && continue
  curl -s -A "javaone-demo-corpus" --max-time 30 "https://openjdk.org/jeps/$n" -o "$OUT/$n.html" || rm -f "$OUT/$n.html"
  sleep 0.3
done < "$OUT/list.txt"
echo "fetched $(ls "$OUT" | grep -c '^[0-9]*\.html$') JEP pages"
