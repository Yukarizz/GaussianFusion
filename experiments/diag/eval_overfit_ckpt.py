"""从过拟合 checkpoint 复算指标并输出最终对比图（统一口径）。

用法:
    python eval_overfit_ckpt.py --ckpt overfit_seed2/model_overfit.pth \
        --sample overfit_single/sample.pt --out final_seed2.png
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F
import kornia
from torchvision.utils import save_image

if not hasattr(torch.amp, 'custom_fwd'):
    _f = torch.cuda.amp.custom_fwd
    torch.amp.custom_fwd = lambda fwd=None, **kw: _f(fwd, **{k: v for k, v in kw.items() if k != 'device_type'})
    _b = torch.cuda.amp.custom_bwd
    torch.amp.custom_bwd = lambda inp=None, out=None, **kw: _b(inp, out, **{k: v for k, v in kw.items() if k != 'device_type'})

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from overfit_single import build_model

KEYS = ['vis_anchor0', 'ir_anchor0', 'vis_anchor1', 'ir_anchor1', 'vis_gt', 'ir_gt']


def psnr(a, b):
    mse = F.mse_loss(a, b, reduction='none').flatten(1).mean(dim=1).clamp_min(1e-10)
    return (-10 * torch.log10(mse)).mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--sample', default='overfit_single/sample.pt')
    ap.add_argument('--out', default='final.png')
    args = ap.parse_args()

    device = torch.device('cuda')
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    model = build_model().to(device)
    sd = torch.load(args.ckpt, map_location='cpu')
    model.load_state_dict(sd)
    model.eval()

    s = torch.load(args.sample, map_location='cpu')
    b = {k: s[k].unsqueeze(0).to(device) for k in KEYS}
    tau = s['tau'].to(device)
    scale = s['scale'].unsqueeze(0).to(device)

    with torch.no_grad():
        fused = model(b['vis_anchor0'], b['ir_anchor0'], b['vis_anchor1'], b['ir_anchor1'],
                      scale=scale, tau=tau)
        aux = model.get_aux_outputs()
    pred = fused.clamp(0, 1)

    vis_0, vis_N, vis_gt = b['vis_anchor0'], b['vis_anchor1'], b['vis_gt']
    blend = (0.5 * (vis_0 + vis_N)).clamp(0, 1)
    vy = kornia.color.rgb_to_ycbcr(vis_gt)
    iy = kornia.color.rgb_to_ycbcr(b['ir_gt'])
    target = kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)

    p_pred_vis = psnr(pred, vis_gt)
    p_blend_vis = psnr(blend, vis_gt)
    p_tgt_vis = psnr(target, vis_gt)
    p_pred_tgt = psnr(pred, target)
    p_blend_tgt = psnr(blend, target)
    aux_v = psnr(aux['vis_tau'], vis_gt) if aux and 'vis_tau' in aux else float('nan')
    aux_i = psnr(aux['ir_tau'], b['ir_gt']) if aux and 'ir_tau' in aux else float('nan')

    print(f'checkpoint : {args.ckpt}')
    print(f'sample     : {s["video_id"]} frames={s["frame_info"]} tau={s["tau"].item():.3f}')
    print(f'-- 相对可见光 GT --')
    print(f'   模型输出            : {p_pred_vis:6.2f} dB')
    print(f'   alpha-blend 基线    : {p_blend_vis:6.2f} dB')
    print(f'   融合目标(理论上限)  : {p_tgt_vis:6.2f} dB   -> 模型达到上限的 '
          f'{100 * (p_pred_vis - 0) / max(p_tgt_vis, 1e-6):.1f}%')
    print(f'-- 相对融合目标 --')
    print(f'   模型输出            : {p_pred_tgt:6.2f} dB')
    print(f'   alpha-blend 基线    : {p_blend_tgt:6.2f} dB   -> Δ = {p_pred_tgt - p_blend_tgt:+.2f} dB')
    print(f'-- F_tau 重建 --')
    print(f'   Vi_tau {aux_v:.2f} dB | IR_tau {aux_i:.2f} dB')

    strip = torch.cat([vis_0[0], vis_N[0], vis_gt[0], blend[0], pred[0],
                       ((pred - vis_gt).abs() * 5).clamp(0, 1)[0]], dim=2)
    save_image(strip, args.out)
    print(f'saved strip: {args.out}  (vis_0 | vis_N | vis_gt | alpha-blend | pred | |diff|x5)')


if __name__ == '__main__':
    main()
