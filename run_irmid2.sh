#!/usr/bin/env bash
# Round 30: same output path as round 28, but the two suspects are removed.
#   lambda_tc 5.0 -> 0.0  : tc was 5/9 of the loss and it pushes two DIFFERENT
#                           tau outputs to be equal, i.e. it asks for blur.
#                           It also skips the second full forward (train.py:790).
#   patch 224 -> 320      : training crops were 224^2 while inference is
#                           640x480; the renderer's motion stats scale with it.
# lr 3e-5 -> 1e-5 so a short warm-started run cannot drift far.
set -e
exec 9>/tmp/run_irmid2.lock
flock -n 9 || { echo "another run_irmid2 is already active"; exit 1; }

cd /home/athena/code/GaussianFusion
source /home/athena/miniconda3/etc/profile.d/conda.sh
set +u
conda activate gaussianfusion
set -u

export OVERFIT_REGRESS_OUT=1
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1

python train.py \
  --config configs/train/train-m3svd-irmid2.yaml \
  --save_dir save/run_irmid2_v1 \
  --init_weights save/run_reg_v1/best.pth \
  --gpu 0 \
  --batch_size ${BATCH:-4} \
  --wandb_offline \
  > save/run_irmid2_v1.log 2>&1
