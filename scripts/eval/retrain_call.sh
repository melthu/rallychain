#!/usr/bin/env bash
# Next call from video, all models on one stroke file: trees, flight model and whole-rally network, at the hit and 0.3 s before, then their mix.
#
#   scripts/eval/retrain_call.sh XHAT.csv TAG MOVEMENT_DIR TRACKS_DIR PERCEPTION_DIR
#
# Matches flagged damaged_clip are left out. The stroke file must use a shot's flight, landing and type only from video up to
# the end of that shot (end_refit.py takes out what the shuttle tracker sees up to 2 frames later); cut_rule_check.py runs first and must report 0 inputs that change. The shot still in the air is refitted
# here from the tracks, 0.3 s before the hit (cut0.3.npz) and at every 0.1 s step (live.npz). One core per job, JOBS=4 at once
# (NETS=3 for the whole-rally network, which needs ~4 GB each). Every step skips what is already in $W. REF_HIT, REF_EARLY: saved calls to compare with.
set -euo pipefail
X=$(realpath "$1"); TAG=$2; MV=$(realpath "$3"); TR=$(realpath "$4"); PC=$(realpath "$5"); J=${JOBS:-4}; SEEDS=${SEEDS:-0 1 2}; NETSEEDS=${NETSEEDS:-0}
cd "$(dirname "$0")/../.."; W=${WORK:-/tmp/retrain_$TAG}; mkdir -p "$W"; export OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
[[ -f $W/raw.csv ]] || python3 - "$X" "$W/raw.csv" <<'P'
import sys
import pandas as pd
x = pd.read_csv(sys.argv[1]); n = x.match.nunique()
if "damaged_clip" in x:
    x = x[~x.damaged_clip.astype(bool)].drop(columns="damaged_clip")
x.to_csv(sys.argv[2], index=False); print(f"{len(x)} strokes, {x.match.nunique()} of {n} matches")
P
if [[ -n ${REFIT_ALL:-} && ! -f $W/x.csv ]]; then     # the file's flights were fitted with other settings than the refits here
  python3 scripts/eval/end_refit.py --file "$W/raw.csv" --tracks "$TR" --move-dir "$MV" --perception "$PC" --all --block 1 --out "$W/all.csv" --procs "$J"; mv "$W/all.csv" "$W/raw.csv"
fi
[[ -f $W/x.csv ]] || python3 scripts/eval/end_refit.py --file "$W/raw.csv" --tracks "$TR" --move-dir "$MV" --perception "$PC" --out "$W/x.csv" --procs "$J"
python3 scripts/eval/cut_rule_check.py --file "$W/x.csv" --rounds 4 --procs "$J" | tee "$W/check.log"
[[ $(grep -c ", 0 inputs change" "$W/check.log") == 4 ]] || { echo "inputs use what is not known yet"; exit 1; }
[[ -f $W/cut0.3.npz ]] || python3 scripts/eval/cut_refit.py --file "$W/x.csv" --tracks "$TR" --move-dir "$MV" --perception "$PC" --cut 0.3 --out "$W/cut0.3.npz" --procs "$J"
[[ -f $W/live.npz ]] || python3 scripts/eval/track_live.py --file "$W/x.csv" --tracks "$TR" --move-dir "$MV" --perception "$PC" --out "$W/live.npz" --procs "$J"

FL="python3 scripts/eval/flight_next.py --file $W/x.csv --threads 1 --mem --layers 2 --lr 0.003 --name-w 0.5 --lags 4 --drop 0.3 --epochs 28 --head-avg --dir-w 1 --move pose --move-dir $MV"
FH="$FL --tag $TAG --move-cut 0.1"; FE="$FL --tag ${TAG}_early0.3 --move-cut 0.3 --early --cut-file $W/cut0.3.npz"
TREE="python3 scripts/eval/xhat_gap.py --splits A --threads 1 --no-landing --xhat $TAG --file A=$W/x.csv --move-dir $MV --move-cut 0.1 --cut-file $W/cut{cut}.npz"
DIR="python3 scripts/eval/call_video.py --file $W/x.csv --move-dir $MV --tag $TAG --threads 1"; L=lgbm_fe5_tuned
NET="python3 scripts/eval/rally_next.py --file $W/x.csv --live $W/live.npz --tag $TAG --heads flight motion hit outcome --end-w 0.5 --pre 10 --pre-aug 0.1 --epochs 16"
job() { echo "[[ -f $W/$1.ok ]] || { $2 > $W/$1.log 2>&1 && touch $W/$1.ok; }"; }     # finished jobs are not run again
{
  job tree_hit "$TREE --arms xhat3dpose && $DIR --models $L@xhat3dpose_$TAG"; job tree_early "$TREE --arms early0.3pose && $DIR --early 0.3 --cut-file $W/cut0.3.npz --models $L@early0.3pose_$TAG"
  for s in $SEEDS; do for f in 0 1 2 3 4; do job "hit_s${s}_$f" "$FH --seed $s --folds $f"; job "early_s${s}_$f" "$FE --seed $s --folds $f"; done; done
} | xargs -P "$J" -d '\n' -n 1 bash -c
for s in $NETSEEDS; do for f in 0 1 2 3 4; do job "net_s${s}_$f" "$NET --seed $s --folds $f"; done; done | xargs -P "${NETS:-3}" -d '\n' -n 1 bash -c

for s in $SEEDS; do $FH --seed "$s" --merge | tail -1; $FE --seed "$s" --merge | tail -1; done
for s in $NETSEEDS; do $NET --seed "$s" --merge | tail -4; done
S=:${SEEDS// /,}; N=:${NETSEEDS// /,}; POOL="python3 scripts/eval/call_pool.py --file $W/x.csv"
for u in "" _untold; do
  $POOL --name "calls_video${u}@${TAG}_hit" --types $L@xhat3dpose_$TAG flightnet@$TAG$S rallynet@${TAG}_hit$u$N \
    --dirs lgbm_dir_video@${TAG}_hit flightnet@$TAG$S#head flightnet@$TAG$S#flight "rallynet@${TAG}_hit$u$N#head" ${REF_HIT:+--ref $REF_HIT}
  $POOL --name "calls_video${u}@${TAG}_early0.3" --types $L@early0.3pose_$TAG flightnet@${TAG}_early0.3$S rallynet@${TAG}_early$u$N \
    --dirs lgbm_dir_video@${TAG}_early0.3 flightnet@${TAG}_early0.3$S#head flightnet@${TAG}_early0.3$S#flight "rallynet@${TAG}_early$u$N#head" ${REF_EARLY:+--ref $REF_EARLY}
done | tee "$W/calls.log"
