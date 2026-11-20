#!/usr/bin/env bash
# Score every checkpoint the Gaussian-render run produces, on GPU 1 so the
# training on GPU 0 is not disturbed.
cd /home/athena/code/GaussianFusion
source /home/athena/miniconda3/etc/profile.d/conda.sh
set +u
conda activate gaussianfusion
set -u

OUT=save/run_gauss_v1/eval_curves.txt
mkdir -p save/run_gauss_v1
touch "$OUT"

while true; do
  for f in save/run_gauss_v1/epoch_*.pth save/run_gauss_v1/best.pth; do
    [ -e "$f" ] || continue
    if grep -q "$f" "$OUT" 2>/dev/null; then continue; fi
    echo "### $f  $(date '+%m-%d %H:%M')" >> "$OUT"
    CUDA_VISIBLE_DEVICES=1 python experiments/diag/eval_gauss.py \
        --ckpt "$f" 2>&1 | grep -E "^(==|  ALL12|  RIGID|  WARN)" >> "$OUT"
  done
  if ! pgrep -f 'train-m3svd-gauss' > /dev/null; then
    echo "### training finished $(date '+%m-%d %H:%M')" >> "$OUT"
    break
  fi
  sleep 90
done
