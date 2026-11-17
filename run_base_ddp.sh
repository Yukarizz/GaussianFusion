#!/bin/bash
# Naive-baseline run: warp-and-fuse + zero-init residual, trained from scratch.
#
# Why from scratch: the whole point is a *guaranteed* floor.  With res_head's
# last conv zero-initialised and base_fuse=mean, step 0 of this run is exactly
#     out = 0.5*warp(vis_0) + 0.5*warp(vis_N)
# i.e. the `average` row of eval_tau.py (verified: max|base-average| = 0).  Warm
# starting from r48 would inject a non-zero res_head and a non-zero flow residual
# and destroy that floor before training even begins.
#
# OVERFIT_REGRESS_OUT is deliberately NOT set: with it on, the delivered frame is
# replaced by max-Y(aux_vis, aux_ir) and the warp path is multiplied by 0.0,
# which is how r51 ended up 8 dB below the naive baseline.
set -e
source /home/athena/miniconda3/etc/profile.d/conda.sh
conda activate gaussianfusion
cd /home/athena/code/GaussianFusion

export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29541
export OMP_NUM_THREADS=4
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=0

NGPU=${NGPU:-2}
CFG=${CFG:-configs/train/train-m3svd-base.yaml}
SAVE=${SAVE:-save/run_base}
BS=${BS:-2}
LOG=${SAVE}

mkdir -p "$LOG"

for ((RANK=0; RANK<NGPU; RANK++)); do
  CUDA_VISIBLE_DEVICES=$RANK \
  RANK=$RANK LOCAL_RANK=0 WORLD_SIZE=$NGPU \
  python train.py \
      --config "$CFG" \
      --save_dir "$SAVE" \
      --gpu 0 \
      --batch_size "$BS" \
      --wandb_offline \
      > "$LOG/rank${RANK}.log" 2>&1 &
  echo "launched rank $RANK on physical GPU $RANK (pid $!)"
done

wait
