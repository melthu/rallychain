#!/usr/bin/env bash
# Rescore the next-shot models on a new x̂ + 3D stroke file: check, boosted trees and flight model, at the hit and 0.3 s before.
#
#   scripts/eval/rescore_3d.sh XHAT.csv TAG MOVEMENT_DIR TRACKS_DIR PERCEPTION_DIR [JOBS]
#
# Matches flagged damaged_clip are left out. TRACKS_DIR holds each match's court matrix (H.npy), so it and MOVEMENT_DIR
# must come from the same perception version as XHAT.csv. PERCEPTION_DIR = perception/ of that commit.
# STEPS="hit", "early" or "hit early" (default) picks the forecasts; TRACKS_DIR and PERCEPTION_DIR are only read for "early".
# An existing $W/cut0.3.npz is reused. Each job uses one core; logs and the filtered file go to ${WORK:-/tmp/rescore_TAG}. About 2 h on 4 cores.
set -euo pipefail
X=$(realpath "$1"); TAG=$2; MV=$(realpath "$3"); TR=$(realpath -m "$4"); PC=$(realpath -m "$5"); J=${6:-4}; STEPS=" ${STEPS:-hit early} "
cd "$(dirname "$0")/../.."; W=${WORK:-/tmp/rescore_$TAG}; mkdir -p "$W"; export OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
python3 - "$X" "$W/x.csv" <<'P'
import sys
import pandas as pd
x = pd.read_csv(sys.argv[1]); n = x.match.nunique()
if "damaged_clip" in x:
    x = x[~x.damaged_clip.astype(bool)].drop(columns="damaged_clip")
x.to_csv(sys.argv[2], index=False); print(f"{len(x)} strokes, {x.match.nunique()} of {n} matches")
P
[[ $STEPS != *" early "* || -f $W/cut0.3.npz ]] || python3 scripts/eval/cut_refit.py --file "$W/x.csv" --tracks "$TR" --move-dir "$MV" --perception "$PC" --cut 0.3 --out "$W/cut0.3.npz" --procs "$J"

FLIGHT="python3 scripts/eval/flight_next.py --file $W/x.csv --threads 1 --mem --layers 2 --lr 0.003 --name-w 0.5 --lags 4 --drop 0.3 --epochs 28 --head-avg --move pose --move-dir $MV"
HIT="$FLIGHT --tag ${TAG}_pose_cut0.1 --move-cut 0.1"
EARLY="$FLIGHT --tag ${TAG}_early0.3_pose --move-cut 0.3 --early --cut-file $W/cut0.3.npz"
TREE="python3 scripts/eval/xhat_gap.py --splits A --threads 1 --no-landing --xhat $TAG --file A=$W/x.csv --move-dir $MV --move-cut 0.1 --cut-file $W/cut{cut}.npz"
{
  if [[ $STEPS == *" hit "* ]]; then
    for arm in xhat3dpose xhat3d; do echo "$TREE --arms $arm > $W/tree_$arm.log 2>&1"; done
    for f in 0 1 2 3 4; do echo "$HIT --folds $f > $W/hit_$f.log 2>&1"; done
  fi
  if [[ $STEPS == *" early "* ]]; then
    for arm in early0.3pose early0.3; do echo "$TREE --arms $arm > $W/tree_$arm.log 2>&1"; done
    for f in 0 1 2 3 4; do echo "$EARLY --folds $f > $W/early_$f.log 2>&1"; done
  fi
} | xargs -P "$J" -d '\n' -n 1 bash -c

L=lgbm_fe5_tuned; T=$L@xhat3dpose_$TAG; F=flightnet@${TAG}_pose_cut0.1; TE=$L@early0.3pose_$TAG; FE=flightnet@${TAG}_early0.3_pose
M=(); P=()
if [[ $STEPS == *" hit "* ]]; then $HIT --merge | tail -1; M+=("$L@xhat3d_$TAG" "$T" "$F" "$T+$F"); P+=("$T=$F"); fi
if [[ $STEPS == *" early "* ]]; then $EARLY --merge | tail -1; M+=("$L@early0.3_$TAG" "$TE" "$FE" "$TE+$FE"); P+=("$TE=$FE"); fi
python3 scripts/eval/old_new_3d.py --file "$W/x.csv" --models "${M[@]}" --pairs "${P[@]}" --out "results/flight/${TAG}_A.csv"
