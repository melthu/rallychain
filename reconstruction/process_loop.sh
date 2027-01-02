#!/bin/bash
# Process any downloaded video (features, then delete). Runs until data/STOP exists and the queue is empty.
cd "$(dirname "$0")/.."
while true; do
  for v in data/videos/*.mp4; do
    [ -e "$v" ] || continue
    m=$(basename "$v" .mp4)
    [ -f data/work/$m/clip.done ] && { rm -f "$v"; continue; }
    echo "$(date) start $m"; .venv/bin/python reconstruction/features.py $m --clip-only 2>&1 | grep -E "Error|error|SystemExit|failed" | tail -3
    if [ -f data/work/$m/clip.done ]; then echo "$(date) done $m"; else echo "$(date) FAILED $m"; mkdir -p data/failed; mv "$v" data/failed/ 2>/dev/null; fi
  done
  [ -f data/STOP ] && [ -z "$(ls data/videos/*.mp4 2>/dev/null)" ] && break
  sleep 30
done
echo "$(date) processor stopped"
