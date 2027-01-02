#!/usr/bin/env bash
# Who's winning on one stroke file: inputs, look-ahead check, today's label model on the same matches, 3D models, mixes, scores.
#
#   scripts/eval/win_all.sh NEXTSHOT_DIR WEIGHTS OUT      (~25 min on 4 cores)
#
# NEXTSHOT_DIR: x.csv and live.npz of scripts/eval/retrain_call.sh. WEIGHTS: its whole-rally network, with {f} for the fold,
# e.g. /tmp/rallynet/TAG_s0_f{f}.pt.
set -euo pipefail
N=$(realpath "$1"); W=$2; O=$3; cd "$(dirname "$0")/../.."; mkdir -p "$O"; export OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore; P=$O/prep.pkl
[[ -f $P ]] || python3 scripts/eval/win_prep.py --file "$N/x.csv" --live "$N/live.npz" --out "$P"
python3 scripts/eval/win_check.py --prep "$P"
{
  for a in 3d_nobody labels_noscore labels; do [[ -f $O/${a}_s0.npz ]] || echo "python3 scripts/eval/win_trees.py --prep $P --out $O --arms $a"; done
  for f in 0 1 2 3 4; do [[ -f $O/state_s0_fold$f.npz ]] || echo "python3 scripts/eval/win_probe.py --prep $P --start '$W' --out $O --tag state --folds $f"; done
} | xargs -r -P 4 -d '\n' -n 1 bash -c
python3 scripts/eval/win_probe.py --prep "$P" --start "$W" --out "$O" --tag state --merge
S="python3 scripts/eval/win_stack.py --prep $P --dir $O"
$S --name score --score; $S --name 3d_score --score --runs state_s0; $S --name 3d_labels --score --runs state_s0 labels_s0
R="python3 scripts/eval/win_score.py --prep $P --dir $O"
$R --ref labels_s0 --runs state_s0 3d_nobody_s0 labels_noscore_s0 score 3d_score 3d_labels; $R --ref labels_noscore_s0 --runs state_s0
