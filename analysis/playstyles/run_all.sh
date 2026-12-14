#!/usr/bin/env bash
# Playstyle case study (goal 4), first pass. Development matches only: the locked
# 14-match test set is dropped in prep.py and never read.
# Outputs (pickles, JSON) are written to this folder and are git-ignored;
# out/*.json are the files behind the results page.
#   prep.py           load + dedupe, drop test matches            -> dev.pkl
#   build.py          court zones, direction, rally outcome, score -> feat.pkl
#   profile.py        per-player shot mix, serve/return, outcomes  -> profiles.json
#   predictability.py LightGBM next shot, with/without player id   -> predictability.json
#   value.py          VAEP-style win-probability value per shot    -> value.pkl
#   cluster.py        style features, PCA, Ward clusters (k=4)     -> clusters.json
#   reliab.py         split-half stability of style measures       -> reliab.json
#   pressure.py       score-situation effects, match bootstrap     -> pressure.json
#   grids.py          landing heatmaps per player                  -> grids.json
#   export.py         page datasets                                -> out/*.json
set -euo pipefail
cd "$(dirname "$0")"
for s in prep build profile predictability value cluster reliab pressure grids; do python -W ignore "$s.py"; done
mkdir -p out && python export.py
