#!/usr/bin/env bash
# Round 28: train the output path that is actually used at inference time.
#   output = maxY(aux_vis, ir_mid),  ir_mid = frozen RIFE warp of the IR anchors
# so the only learnable part of the output is aux_vis; lambda_aux_ir is off
# because with ir_mid_warp_blend=1.0 that branch never reaches the loss.
set -e
# one instance only: two copies writing the same save_dir corrupt each other
exec 9>/tmp/run_irmid.lock
flock -n 9 || { echo "another run_irmid is already active"; exit 1; }

cd /home/athena/code/GaussianFusion
source /home/athena/miniconda3/etc/profile.d/conda.sh
set +u
conda activate gaussianfusion
set -u

export OVERFIT_REGRESS_OUT=1
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1

python train.py \
  --config configs/train/train-m3svd-irmid.yaml \
  --save_dir save/run_irmid_v1 \
  --init_weights save/run_reg_v1/best.pth \
  --gpu 0 \
  --batch_size ${BATCH:-4} \
  --wandb_offline \
  > save/run_irmid_v1.log 2>&1
