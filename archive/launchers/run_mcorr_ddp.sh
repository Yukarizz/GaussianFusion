#!/bin/bash
# Baseline + learned max-correction.  The only difference from run_base2_ddp.sh
# is the max_correct switch in configs/train/train-m3svd-mcorr.yaml; every
# other setting, including the seed and the three loss terms, is identical, so
# the two runs are a clean A/B.
#
# Step 0 is still the naive floor bit-exactly: the correction is
#     y = max(Yv, Yi) - 0.5 * c * |Yv - Yi|,   c = sigmoid(head) * gate
# with gate initialised to 0, so c = 0 and the delivered frame is the hard
# max.  Measured: max|pred - base| = 1e-4, PSNR delta 0.000 dB on both a
# daytime and a night clip.
#
# Why learn the weight instead of deriving it (diag_softmax.py, 60 pairs):
# hard max beats every fixed softening by 0.05..12 dB, a per-pixel oracle
# weight is worth +2.43 dB and wins 60/60 pairs, and no closed-form signal
# predicts that weight (|Spearman| < 0.07 for cross-anchor disagreement, flow
# disagreement and loop closure).  Only the network can find it.
set -e
source /home/athena/miniconda3/etc/profile.d/conda.sh
conda activate gaussianfusion
cd /home/athena/code/GaussianFusion

export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29561
export OMP_NUM_THREADS=4
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=0

NGPU=${NGPU:-2}
CFG=${CFG:-configs/train/train-m3svd-mcorr.yaml}
SAVE=${SAVE:-save/run_mcorr}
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
