#!/bin/bash
# Every 10 min: rally clips that are cut (clip.done, or kept from the Dec batch) and not yet on Kaggle -> one new private
# dataset melvinthu/rc-clips-<stamp> (one tar per match: rallies.mp4, framemap.csv, H.npy, fps.txt, offset/align info).
# After Kaggle reports it ready, mark clip.uploaded (with the dataset id) and delete the local clip (mel: Mac only downloads/uploads).
cd "$(dirname "$0")/.."; export COPYFILE_DISABLE=1
export KAGGLE_API_TOKEN=$(cat ~/.kaggle/access_token)
while true; do
  st=$(date +%m%d%H%M); D=data/upload/rc-clips-$st; ms=()
  for d in data/work/*/; do
    m=$(basename $d)
    [ -f $d/rallies.mp4 ] && [ -f $d/H.npy ] && [ ! -f $d/clip.uploaded ] && { [ -f $d/clip.done ] || [ -f $d/features.done ]; } || continue
    ms+=($m)
  done
  if [ ${#ms[@]} -gt 0 ]; then
    mkdir -p $D
    for m in "${ms[@]}"; do
      tar cf $D/$m.tar -C data/work $(cd data/work && ls -d $m/rallies.mp4 $m/framemap.csv $m/H.npy $m/fps.txt $m/offset.txt $m/align.txt $m/rallies_ball.csv 2>/dev/null)
    done
    echo "{\"title\":\"rc-clips-$st\",\"id\":\"melvinthu/rc-clips-$st\",\"licenses\":[{\"name\":\"other\"}]}" > $D/dataset-metadata.json
    if .venv/bin/kaggle datasets create -p $D; then
      for i in $(seq 30); do sleep 60; .venv/bin/kaggle datasets status melvinthu/rc-clips-$st | grep -q ready && break; done
      if .venv/bin/kaggle datasets status melvinthu/rc-clips-$st | grep -q ready; then
        for m in "${ms[@]}"; do echo melvinthu/rc-clips-$st > data/work/$m/clip.uploaded; [ "$KEEP_CLIPS" = 1 ] || rm -f data/work/$m/rallies.mp4; done
        rm -rf $D; echo "$(date) uploaded ${ms[*]} -> rc-clips-$st"
      fi
    fi
  fi
  sleep 600
done
