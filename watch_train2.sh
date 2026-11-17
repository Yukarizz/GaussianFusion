#!/usr/bin/env bash
# Score every epoch as soon as it lands, on GPU 1, so the trainer on GPU 0 is
# never disturbed. Stops when the trainer releases its lock.
cd /home/athena/code/GaussianFusion
source /home/athena/miniconda3/etc/profile.d/conda.sh
set +u
conda activate gaussianfusion
set -u

export OVERFIT_REGRESS_OUT=1
export CUDA_VISIBLE_DEVICES=1
OUT=save/run_irmid2_v1/eval_curves.txt

# the baseline first, once
if [ ! -f "$OUT" ]; then
  echo "== baseline run_reg_v1" >> "$OUT"
  python experiments/diag/eval_ckpt.py --cfg configs/train/train-m3svd-irmid2.yaml \
    --ckpt save/run_reg_v1/best.pth 2>&1 | grep -E 'ALL12|RIGID' >> "$OUT"
fi

for i in $(seq 1 480); do
  for e in 1 2 3 4 5 6; do
    f=save/run_irmid2_v1/epoch_${e}.pth
    if [ -f "$f" ] && ! grep -q "epoch_${e}.pth" "$OUT" 2>/dev/null; then
      echo "== epoch_${e}.pth  ($(date +%H:%M))" >> "$OUT"
      python experiments/diag/eval_ckpt.py --cfg configs/train/train-m3svd-irmid2.yaml \
        --ckpt "$f" 2>&1 | grep -E 'ALL12|RIGID' >> "$OUT"
    fi
  done
  if flock -n /tmp/run_irmid2.lock true 2>/dev/null; then break; fi
  sleep 60
done
echo "watch done $(date +%H:%M)" >> "$OUT"
