#!/bin/bash
# Naive-baseline run: RIFE warp of both anchors + max-Y fusion + a zero-init
# residual, trained from scratch on M3SVD.
#
# Why from scratch.  The point of this run is a *guaranteed floor*: whatever
# the model does after this, it must at least reproduce the naive fusion.
#   res_head's last conv is zero-initialised  -> res = 0 at step 0
#   base_fuse = 'maxy'                        -> base = maxY(vis, ir)
#   target  = max(Y_vis, Y_ir)                 (train.py, lambda_int)
# so at step 0 the output is exactly
#       maxY( 0.5*warp(vis0,ir0), 0.5*warp(visN,irN) )
# i.e. exactly the `maxY(avg)` row of eval_tau.py, which is also the row the
# metric is defined against.  Floor and metric are the same object, and the
# distance to it is measurable rather than argued about.
# (Verified at step 0: max|base - average_maxy| = 0, res_abs_mean = 0.)
#
# Warm-starting from an earlier run would inject a non-zero res_head and a
# non-zero flow residual and destroy that floor before training even starts.
#
# Deliberately NOT set:
#   OVERFIT_REGRESS_OUT=1    replaces the delivered frame with max-Y(aux_vis,
#                            aux_ir) and scales the warp path by 0; that is how
#                            r51 ended up ~8 dB below the naive baseline.
#   res_anchor_gauss: true   makes out = gauss_render + res, bypassing `base`,
#                            so the floor no longer holds.
set -e
source /home/athena/miniconda3/etc/profile.d/conda.sh
conda activate gaussianfusion
cd /home/athena/code/GaussianFusion

export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29591
export OMP_NUM_THREADS=4
export NCCL_DEBUG=WARN
export DDP_FIND_UNUSED=0
export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=0

NGPU=${NGPU:-2}
CFG=${CFG:-configs/train/train-m3svd-tri-tc.yaml}
SAVE=${SAVE:-save/run_tri_tc}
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
