#!/bin/bash
# Fetch + extract features for all tuning then canary matches, rolling (video deleted after features).
cd "$(dirname "$0")/.."
for role in tuning canary; do
  while true; do
    .venv/bin/python reconstruction/fetch.py --n 2 --role $role
    todo=$(ls data/videos/*.mp4 2>/dev/null | xargs -n1 basename 2>/dev/null | sed 's/.mp4$//')
    [ -z "$todo" ] && break
    for m in $todo; do
      [ -f data/work/$m/features.done ] && { rm -f data/videos/$m.mp4; continue; }
      echo "$(date) start $m"; .venv/bin/python reconstruction/features.py $m || echo "$(date) FAILED $m"
      [ -f data/work/$m/features.done ] || { mkdir -p data/failed; mv data/videos/$m.mp4 data/failed/ 2>/dev/null; }
    done
  done
done
echo "$(date) all done"
