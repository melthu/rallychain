#!/bin/bash
# Keep the video cache topped up (fetch.py backs off on YouTube errors). Tuning first, then canary.
cd "$(dirname "$0")/.."
for role in tuning canary; do
  while true; do
    out=$(.venv/bin/python reconstruction/fetch.py --n 1 --role $role 2>&1); echo "$out"
    echo "$out" | grep -q " ok" || { echo "$out" | grep -q "cache full" && { sleep 120; continue; }; break; }
  done
done
echo "$(date) downloads finished"
