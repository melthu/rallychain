#!/bin/bash
# Every 20 min: for finished tuning matches with a kept rally clip and no export yet -> shuttle labels -> tn_export;
# then re-version the private Kaggle dataset rallychain-tnft (one tar per match). Canary/test matches are skipped.
cd "$(dirname "$0")/.."
K=/private/tmp/claude-501/s/362201318868/kg/tnft
while true; do
  new=0
  for d in data/work/*/; do
    m=$(basename $d)
    [ -f $d/features.done ] && [ -f $d/rallies.mp4 ] && [ ! -f data/tn_ft/$m/meta.json ] || continue
    .venv/bin/python -c "import pandas as pd,sys; f=pd.read_csv('splits/folds.csv'); t=set(pd.read_csv('splits/test_matches.csv').match); sys.exit(0 if '$m' in set(f.match) and '$m' not in t else 1)" || continue
    .venv/bin/python reconstruction/shuttle_labels.py $m && .venv/bin/python reconstruction/tn_export.py $m && tar cf $K/$m.tar -C data/tn_ft $m && new=1
  done
  if [ $new = 1 ]; then KAGGLE_API_TOKEN=$(cat ~/.kaggle/access_token) .venv/bin/kaggle datasets version -p $K -m "add matches $(date +%F-%H%M)"; fi
  sleep 1200
done
