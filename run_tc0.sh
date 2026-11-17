#!/usr/bin/env bash
# Round 30: isolate the one suspect that can be tested inside the memory that is
# left. lambda_tc 5.0 -> 0.0. tc carried 5/9 of the loss weight and it pulls two
# DIFFERENT tau outputs toward each other, i.e. it asks for temporal blur; it is
# also the second full forward in train.py:790 that caused the OOM at batch 6/8.
# lr 3e-5 -> 1e-5 so a short warm-started run cannot drift.
set -e
exec 9>/tmp/run_tc0.lock
flock -n 9 || { echo "another run_tc0 is already active"; exit 1; }

cd /home/athena/code/GaussianFusion
source /home/athena/miniconda3/etc/profile.d/conda.sh
set +u
conda activate gaussianfusion
set -u

export OVERFIT_REGRESS_OUT=1
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

python train.py \
  --config configs/train/train-m3svd-tc0.yaml \
  --save_dir save/run_tc0_v1 \
  --init_weights save/run_reg_v1/best.pth \
  --gpu 0 \
  --batch_size ${BATCH:-3} \
  --wandb_offline \
  > save/run_tc0_v1.log 2>&1
