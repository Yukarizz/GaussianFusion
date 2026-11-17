#!/usr/bin/env bash
# Wait for the run_irmid training to finish, then score every checkpoint on the
# clean-motion windows with the same judge used for the baseline.
cd /home/athena/code/GaussianFusion
source /home/athena/miniconda3/etc/profile.d/conda.sh
set +u
conda activate gaussianfusion
set -u

export OVERFIT_REGRESS_OUT=1

# the trainer holds an exclusive lock on /tmp/run_irmid.lock; poll until free
for i in $(seq 1 600); do
  if flock -n /tmp/run_irmid.lock true 2>/dev/null; then
    break
  fi
  sleep 60
done
sleep 10

CKPTS=""
for f in save/run_irmid_v1/epoch_1.pth save/run_irmid_v1/epoch_2.pth \
         save/run_irmid_v1/epoch_3.pth save/run_irmid_v1/best.pth; do
  [ -f "$f" ] && CKPTS="$CKPTS $f"
done
echo "checkpoints:$CKPTS"

python experiments/diag/eval_ckpt.py \
  --ckpt save/run_reg_v1/best.pth $CKPTS \
  --json save/run_irmid_v1/eval.json \
  > save/run_irmid_v1/eval.txt 2>&1
echo "eval exit=$?"
grep -E '^==|ALL12|RIGID' save/run_irmid_v1/eval.txt
