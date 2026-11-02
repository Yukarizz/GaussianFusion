"""Quantitative evaluation of a GaussianFusion checkpoint on the M3SVD test split.

Same config-driven model loading as demo_fusion.py, but with ground truth so we
can report numbers.

IMPORTANT about the metric target
---------------------------------
FusionLoss supervises the intensity channel against  Y_max = max(Y_vis, Y_ir)
and the chroma channel against the visible frame.  So the model is *supposed* to
add IR thermal brightness on top of the visible frame.  Scoring it against the
plain visible GT would punish exactly that behaviour, and a "do nothing"
alpha-blend would look better than the model on static clips.

Hence the primary fidelity metric here is vs the fusion target
    Y = max(Y_vis, Y_ir),  CbCr = CbCr_vis
which is the same target the model was trained against.

Secondary metrics:
  grad / lap       output gradient & Laplacian energy relative to the GT frame
                   (1.0 = as sharp as the real intermediate frame)
  edge PSNR        PSNR on the top-10% highest-gradient GT pixels
  vs vis0 / vis1   confirms real temporal interpolation: the output should be
                   closer to the true intermediate frame than to either anchor

Usage:
  python eval_metrics.py --model save/run_h_v2/best.pth --n_per_video 4 --interval 4
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / 'train.py').exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

import kornia


def psnr(a, b, mask=None):
    se = (a - b) ** 2
    if mask is not None:
        h, w = mask.shape[2], mask.shape[3]
        se = se[:, :, :h, :w] * mask
        return (-10.0 * torch.log10(se.sum() / mask.sum() / a.shape[1] + 1e-8)).item()
    return (-10.0 * torch.log10(se.mean() + 1e-8)).item()


def _gauss(win, sigma, ch, device):
    c = torch.arange(win, device=device).float() - (win - 1) / 2.0
    g = torch.exp(-(c ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).view(1, 1, 1, win)
    return g.repeat(ch, 1, 1, 1), g.view(1, 1, win, 1).repeat(ch, 1, 1, 1)


def ssim(a, b, win=11, sigma=1.5):
    ch = a.shape[1]
    kx, ky = _gauss(win, sigma, ch, a.device)
    f = lambda x, k1, k2: F.conv2d(F.conv2d(x, k1, groups=ch), k2, groups=ch)
    mu_a, mu_b = f(a, kx, ky), f(b, kx, ky)
    sa = f(a * a, kx, ky) - mu_a ** 2
    sb = f(b * b, kx, ky) - mu_b ** 2
    sab = f(a * b, kx, ky) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / \
        ((mu_a ** 2 + mu_b ** 2 + c1) * (sa + sb + c2))
    return m.mean().item()


def grad_energy(x):
    gx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean().item()
    gy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean().item()
    return (gx + gy) / 2


def lap_var(x):
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
                     device=x.device).view(1, 1, 3, 3).repeat(x.shape[1], 1, 1, 1)
    return F.conv2d(x, k, groups=x.shape[1]).var().item()


def fusion_target_of(vis, ir):
    vy = kornia.color.rgb_to_ycbcr(vis)
    iy = kornia.color.rgb_to_ycbcr(ir)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def load_model(model_path, config_path, device):
    import models
    cfg = yaml.safe_load(open(config_path))
    model = models.make(cfg['model']).to(device)
    ckpt = torch.load(model_path, map_location='cpu')
    state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    state = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in state.items()}
    inc = model.load_state_dict(state, strict=False)
    print(f'[eval] {model_path}: missing={len(inc.missing_keys)} '
          f'unexpected={len(inc.unexpected_keys)}')
    if inc.missing_keys:
        print('       missing sample:', inc.missing_keys[:5])
    if getattr(model, 'full_res_color', False):
        model.full_res_color_trained = any(k.startswith('conv_color_full.') for k in state)
    model.eval()
    import os
    _mu = float(os.environ.get('REFINE_MU', '0'))
    if _mu > 0:
        model.refine_mu = _mu
        model.refine_cue = os.environ.get('REFINE_CUE', 'xmodal')
        model.refine_gate_ref = float(os.environ.get('REFINE_GATE_REF', '1.5'))
    return model


COLS = ['tgt', 'gt', 'gt_ssim', 'grad', 'lap', 'edge', 'vs0', 'vs1', 'mv']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--config', default='configs/train/train-m3svd-fusion.yaml')
    ap.add_argument('--data_root', default='data/M3SVD/test')
    ap.add_argument('--n_per_video', type=int, default=4)
    ap.add_argument('--interval', type=int, default=4)
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--save_montage', default=None)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    np.random.seed(args.seed)
    device = torch.device('cuda')
    model = load_model(args.model, args.config, device)

    vis_root = Path(args.data_root) / 'visible_Enhance'
    ir_root = Path(args.data_root) / 'infrared_Enhance'
    videos = sorted(d.name for d in vis_root.iterdir()
                    if d.is_dir() and (ir_root / d.name).is_dir())
    to_t = transforms.ToTensor()

    rec = {'model': [], 'blend': []}
    montages = []

    for video in videos:
        vis_files = sorted((vis_root / video).glob('*.png'))
        ir_names = {p.name for p in (ir_root / video).glob('*.png')}
        n_fr = len(vis_files)
        N = args.interval
        if n_fr <= N + 1:
            continue

        for _ in range(args.n_per_video):
            left = int(np.random.randint(0, n_fr - N - 1))
            k = int(np.random.randint(1, N))
            tau = k / N
            f0, f1, fg = vis_files[left], vis_files[left + N], vis_files[left + k]
            if f0.name not in ir_names or f1.name not in ir_names or fg.name not in ir_names:
                continue

            vis0 = to_t(Image.open(f0).convert('RGB')).unsqueeze(0).to(device)
            vis1 = to_t(Image.open(f1).convert('RGB')).unsqueeze(0).to(device)
            ir0 = to_t(Image.open(ir_root / video / f0.name).convert('RGB')).unsqueeze(0).to(device)
            ir1 = to_t(Image.open(ir_root / video / f1.name).convert('RGB')).unsqueeze(0).to(device)
            gt = to_t(Image.open(fg).convert('RGB')).unsqueeze(0).to(device)

            # The supervision target uses the REAL intermediate infrared frame.
            # Blending the two anchors instead would double-expose every moving
            # thermal source and fabricate a ghost the model has never seen.
            ir_gt = to_t(Image.open(ir_root / video / fg.name).convert('RGB')
                         ).unsqueeze(0).to(device)
            tgt = fusion_target_of(gt, ir_gt)

            if args.scale != 1.0:
                hh, ww = round(gt.shape[2] / args.scale), round(gt.shape[3] / args.scale)
                vis0 = F.interpolate(vis0, (hh, ww), mode='bilinear', align_corners=False)
                vis1 = F.interpolate(vis1, (hh, ww), mode='bilinear', align_corners=False)
                ir0 = F.interpolate(ir0, (hh, ww), mode='bilinear', align_corners=False)
                ir1 = F.interpolate(ir1, (hh, ww), mode='bilinear', align_corners=False)

            tau_t = torch.tensor([tau], dtype=torch.float32, device=device)
            with torch.inference_mode():
                out = model(vis0, ir0, vis1, ir1,
                            scale=(args.scale, args.scale), tau=tau_t).clamp(0, 1)

            b0 = F.interpolate(vis0, gt.shape[2:], mode='bilinear', align_corners=False)
            b1 = F.interpolate(vis1, gt.shape[2:], mode='bilinear', align_corners=False)
            irb = F.interpolate(ir_gt, gt.shape[2:], mode='bilinear', align_corners=False)
            blend = ((1 - tau) * b0 + tau * b1).clamp(0, 1)
            btgt = fusion_target_of(blend, irb)

            g = gt.mean(1, keepdim=True)
            gx = (g[:, :, :, 1:] - g[:, :, :, :-1]).abs()
            gy = (g[:, :, 1:, :] - g[:, :, :-1, :]).abs()
            hh = min(gx.shape[2], gy.shape[2])
            ww = min(gx.shape[3], gy.shape[3])
            gm = gx[:, :, :hh, :ww] + gy[:, :, :hh, :ww]
            edge_mask = (gm >= torch.quantile(gm.flatten(), 0.90)).float()

            gt_grad, gt_lap = grad_energy(gt), lap_var(gt)
            mv = (b1 - b0).abs().mean().item()   # motion magnitude between anchors

            for tag, x, t in (('model', out, tgt), ('blend', blend, btgt)):
                rec[tag].append([
                    psnr(x, t),                          # vs fusion target
                    psnr(x, gt),                         # vs visible GT
                    ssim(x, gt),
                    grad_energy(x) / gt_grad,
                    lap_var(x) / gt_lap,
                    psnr(x, gt, edge_mask),
                    psnr(x, b0),
                    psnr(x, b1),
                    mv,
                ])
            if len(montages) < 8 and mv > 0.012:
                montages.append(torch.cat([vis0[0], vis1[0], gt[0], blend[0], out[0]],
                                          dim=2).cpu())

        print(f'{video}: {len(rec["model"])} samples')

    hdr = (f'{"run":<8} | {"->tgt":>7} | {"->gt":>7} | {"SSIM":>6} | {"grad":>6} | '
           f'{"lap":>6} | {"edge":>7} | {"->vis0":>7} | {"->vis1":>7} | {"n":>4}')
    print('\n' + hdr)
    print('-' * len(hdr))
    for tag in ('blend', 'model'):
        a = np.array(rec[tag])
        print(f'{tag:<8} | {a[:,0].mean():>7.3f} | {a[:,1].mean():>7.3f} | '
              f'{a[:,2].mean():>6.4f} | {a[:,3].mean():>6.3f} | {a[:,4].mean():>6.3f} | '
              f'{a[:,5].mean():>7.3f} | {a[:,6].mean():>7.3f} | {a[:,7].mean():>7.3f} | '
              f'{len(a):>4}')

    print('\nby tau (model):')
    a = np.array(rec['model'])
    mvs = a[:, 8]
    for lo, hi, name in ((0, 0.008, 'static'), (0.008, 0.02, 'medium'), (0.02, 9, 'fast')):
        s = a[(mvs >= lo) & (mvs < hi)]
        if len(s):
            print(f'  {name:<7} n={len(s):>4}  ->tgt={s[:,0].mean():.3f}  '
                  f'->gt={s[:,1].mean():.3f}  grad={s[:,3].mean():.3f}  '
                  f'edge={s[:,5].mean():.3f}')
    sb = np.array(rec['blend'])
    print('\nby motion (blend):')
    mvb = sb[:, 8]
    for lo, hi, name in ((0, 0.008, 'static'), (0.008, 0.02, 'medium'), (0.02, 9, 'fast')):
        s = sb[(mvb >= lo) & (mvb < hi)]
        if len(s):
            print(f'  {name:<7} n={len(s):>4}  ->tgt={s[:,0].mean():.3f}  '
                  f'->gt={s[:,1].mean():.3f}  grad={s[:,3].mean():.3f}  '
                  f'edge={s[:,5].mean():.3f}')

    interp = a[:, 6].mean() - a[:, 7].mean()
    print(f'\ninterpolation check: ->vis0 {a[:,6].mean():.3f} dB, ->vis1 {a[:,7].mean():.3f} dB '
          f'(if both are much lower than ->gt, output is a true intermediate frame)')

    if args.save_montage and montages:
        save_image(torch.cat(montages, dim=1), args.save_montage, nrow=1)
        print(f'saved montage -> {args.save_montage}')


if __name__ == '__main__':
    main()
