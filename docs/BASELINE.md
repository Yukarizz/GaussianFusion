# Baseline: max-Y warp fusion with a zero-init residual

This is the reference implementation of the *floor* for the video
multimodal-fusion + temporal-interpolation task.  Nothing in the repo is
allowed to be reported unless it clears this number.

## What it computes

Two anchor frames of a clip, `0` and `N`, each with a visible and an infrared
branch.  For a query time `tau`:

```
flow_0t = -tau * f01 - res0          (f01, f10 from RIFE, res from a head
flow_Nt = -(1-tau) * f10 - res1       whose last conv is zero-initialised)

warped_0 = warp(vis_0, ir_0 fused per anchor, flow_0t)
warped_N = warp(vis_N, ir_N fused per anchor, flow_Nt)

base = maxY( 0.5*warped_0 + 0.5*warped_N )      <- base_fuse = maxy
out  = base + res_head([...])                    <- residual, 0 at step 0
```

At step 0 the residual is exactly zero and the output is exactly
`maxY(0.5*warp(V0), 0.5*warp(VN))` -- the `maxY(avg)` row of `eval_tau.py`.
Verified: `max|base - average| = 0`, `res_abs_mean = 0`.

That identity is the whole point.  The training target is
`max(Y_vis, Y_ir)` (see `lambda_int` in `train.py`), so the naive fusion *is*
the metric's own reference.  Floor and metric are the same object.

## Run

```bash
cd /home/athena/code/GaussianFusion
./run_base2_ddp.sh            # 2 GPUs, 3 epochs, ~70 min
# -> save/run_base2/epoch_{1,2,3}.pth, best.pth
```

Check the two machine-specific paths in
`configs/train/train-m3svd-base2.yaml` first (`rife_onnx`, `searaft_pretrained`).

## Evaluate

```bash
python eval_tau.py --ckpt save/run_base2/epoch_3.pth \
                   --config configs/train/train-m3svd-base2.yaml \
                   --pairs 2 --no-viz --out results_viz/eval_tau/base2_e3.csv
```

`eval_tau.py` is the only evaluation entry point.  Fixed protocol:
`gap=8, tau=0.5`, frames `a0, a0+4, a0+8`; GT = `max(Y_vis, Y_ir)` on the
**real** middle frame; all metrics on luma only; a second column set restricted
to the motion region (top quartile of `|flow_0t|`).

Rows are always: `warp(V0) / warp(VN) / average / mask / maxY(avg) / rife /
maxY(rife) / model`.  Numbers from any other `diag_*.py` are not comparable and
must not be quoted next to these.

## Result (30 clips, 60 pairs, gap=8, tau=0.5, GT=maxY)

| row | PSNR | SSIM | PSNR_mot | L1_mot | lapvar |
|---|---|---|---|---|---|
| warp(V0) | 20.434 | 0.8130 | 18.602 | 0.0626 | 0.03182 |
| warp(VN) | 20.446 | 0.8172 | 18.594 | 0.0621 | 0.03238 |
| average | 20.708 | 0.8284 | 18.893 | 0.0598 | 0.02956 |
| mask | 20.692 | 0.8280 | 18.872 | 0.0598 | 0.02975 |
| **maxY(avg)** | **30.363** | 0.9422 | 27.540 | 0.0203 | 0.02609 |
| rife | 20.678 | 0.8282 | 18.847 | 0.0596 | 0.02978 |
| maxY(rife) | 30.334 | 0.9421 | 27.547 | 0.0199 | 0.02623 |
| model (epoch 3) | 30.281 | 0.9423 | 27.389 | 0.0206 | 0.02779 |

Training: 3 epochs, loss 0.0982 -> 0.0776 -> 0.0725, 3.31 M params.
`lapvar` above `maxY(avg)` means the model is not buying PSNR with blur.

`base_fuse` really matters: the same run with `base_fuse: mean` scored 30.121
(-0.160 dB), dropping the infrared from the base entirely.  The A/B is one
config key apart; see `ab_base2.png` in the workspace.

## Known failure, by clip

Three clips carry the entire negative budget:

| clip | model - maxY(avg) |
|---|---|
| 0117_1620 | -3.42 |
| 0118_1803 | -1.31 |
| 1230_1202 | -0.81 |

`0117_1620` is a night scene where the per-pixel `max` in the GT lifts the
whole frame with infrared; the model lights only the people, so the pixel-wise
error is dominated by an illumination mismatch, not by geometry.  This is a
property of the hard-max GT, not of the prediction -- open question, do not
"fix" it by widening the residual head.

## What this baseline deliberately excludes

- `res_anchor_gauss: true` -- lets the Gaussian render bypass `base`, voiding
  the floor.
- `OVERFIT_REGRESS_OUT=1` -- drops `base + res` and delivers
  `maxY(aux_vis, aux_ir)`; this is how r51 lost ~8 dB.
- Any regulariser weighing more than the target term without a measured
  gradient share behind its weight.
