#!/usr/bin/env bash
# Score each epoch as it lands, on GPU 1, so the trainer on GPU 0 is untouched.
# If an eval fails (GPU 1 is also shared), nothing is recorded and it retries.
cd /home/athena/code/GaussianFusion
source /home/athena/miniconda3/etc/profile.d/conda.sh
set +u
conda activate gaussianfusion
set -u

export OVERFIT_REGRESS_OUT=1
export CUDA_VISIBLE_DEVICES=1
OUT=save/run_tc0_v1/eval_curves.txt
TMP=/tmp/tc0_eval.$$
mkdir -p save/run_tc0_v1

score() {  # $1 = ckpt, $2 = label
  python experiments/diag/eval_ckpt.py --cfg configs/train/train-m3svd-tc0.yaml \
    --ckpt "$1" > "$TMP" 2>&1
  if grep -qE 'ALL12' "$TMP"; then
    echo "== $2  $(date +%H:%M)" >> "$OUT"
    grep -E 'ALL12|RIGID' "$TMP" >> "$OUT"
    return 0
  fi
  return 1
}

if [ ! -f "$OUT" ]; then
  score save/run_reg_v1/best.pth "baseline run_reg_v1"
fi

for i in $(seq 1 600); do
  for e in 1 2 3 4 5 6; do
    f=save/run_tc0_v1/epoch_${e}.pth
    if [ -f "$f" ] && ! grep -q "epoch_${e}.pth" "$OUT" 2>/dev/null; then
      score "$f" "epoch_${e}.pth"
    fi
  done
  if flock -n /tmp/run_tc0.lock true 2>/dev/null; then break; fi
  sleep 120
done
echo "watch done $(date +%H:%M)" >> "$OUT"
rm -f "$TMP"
