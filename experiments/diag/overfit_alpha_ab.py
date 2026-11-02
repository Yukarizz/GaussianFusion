"""Single-pair overfit A/B/C: can a per-Gaussian alpha actually kill the smear?

Arm A  baseline renderer        opacity == 1 (old code path)
Arm B  opacity conv head        what the real training would use
Arm C  alpha as a FREE per-Gaussian parameter (no conv head), lr 5e-3,
       binarization penalty off. This isolates the mechanism from the head's
       ability to learn: if even a free alpha cannot beat A, the whole
       "learnable opacity" direction is dead and must not be shipped.

Reported per 100 steps: PSNR vs the real intermediate frame, ghost% (fraction
of moving pixels closer to the 0.5 double-exposure than to the truth, lower is
better), and alpha mean/std (std is the thing that matters: a uniform alpha is
just a global rescale and cancels in the normalisation).

Usage: python overfit_alpha_ab.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / 'train.py').exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import torch
import yaml
from PIL import Image
from torchvision import transforms

VIDEO, LEFT, INTERVAL = '0112_1732', 212, 8
CROP, STEPS = 224, 400


def psnr(a, b):
    return (-10.0 * torch.log10(((a - b) ** 2).mean() + 1e-8)).item()


def load_pair(device):
    vr = Path('data/M3SVD/test/visible_Enhance') / VIDEO
    ir = Path('data/M3SVD/test/infrared_Enhance') / VIDEO
    fs = sorted(vr.glob('*.png'))
    to_t = transforms.ToTensor()
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(device)
    a, b, g = ld(fs[LEFT]), ld(fs[LEFT + INTERVAL]), ld(fs[LEFT + INTERVAL // 2])
    ia = ld(ir / fs[LEFT].name)
    ib = ld(ir / fs[LEFT + INTERVAL].name)

    blend = 0.5 * (a + b)
    d = (g - blend).abs().mean(dim=1, keepdim=True)[0, 0]
    H, W = d.shape
    k = max(1, int(H * W * 0.002))
    idx = torch.topk(d.flatten(), k).indices
    cy, cx = int((idx // W).float().mean()), int((idx % W).float().mean())
    y0 = max(0, min(H - CROP, cy - CROP // 2))
    x0 = max(0, min(W - CROP, cx - CROP // 2))
    sl = lambda t: t[:, :, y0:y0 + CROP, x0:x0 + CROP].contiguous()
    a, b, g, ia, ib = sl(a), sl(b), sl(g), sl(ia), sl(ib)
    blend = sl(blend)
    dm = (g - blend).abs().mean(dim=1, keepdim=True)
    mask = dm > torch.quantile(dm.flatten(), 0.90)
    print(f'crop y0={y0} x0={x0}  moving_px={mask.float().mean().item()*100:.1f}%')
    return a, b, g, ia, ib, blend, mask


def build(cfg, device, opacity_head, alpha_pow):
    import models
    args = dict(cfg['model']['args'])
    args['opacity_head'] = opacity_head
    args['alpha_pow'] = alpha_pow
    m = models.make({'name': cfg['model']['name'], 'args': args}).to(device)
    ck = torch.load('save/run_tc_v1/epoch_20.pth', map_location='cpu')
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    return m


def run(cfg, device, name, opacity_head, alpha_pow, data, free_alpha=False,
        steps=STEPS, lambda_cov=0.5):
    a, b, g, ia, ib, blend, mask = data
    m = build(cfg, device, opacity_head, alpha_pow)
    m.train()
    tau = torch.tensor([0.5], device=device)

    params = [p for p in m.parameters() if p.requires_grad]
    alpha_p = None
    if free_alpha:
        with torch.no_grad():
            m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
        n = m._debug_stats['n_gaussians']
        alpha_p = torch.nn.Parameter(torch.full((1, n, 1), 0.85, device=device))
        m._alpha_override = alpha_p
        params = params + [alpha_p]

    opt = torch.optim.Adam([
        {'params': [p for p in params if p is not alpha_p], 'lr': 2e-4},
    ] + ([{'params': [alpha_p], 'lr': 5e-3}] if alpha_p is not None else []))

    print(f'\n--- {name} (head={opacity_head}, pow={alpha_pow}, '
          f'free_alpha={free_alpha}, lam_cov={lambda_cov}) ---')
    for step in range(1, steps + 1):
        out = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
        reg = m.get_cov_regularization()
        loss = (out - g).abs().mean()
        if reg is not None and lambda_cov > 0:
            loss = loss + lambda_cov * reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if alpha_p is not None:
            with torch.no_grad():
                alpha_p.clamp_(0.02, 1.0)
        if step % 100 == 0 or step == 1:
            with torch.no_grad():
                e_gt = (out - g).abs().mean(dim=1, keepdim=True)
                e_bl = (out - blend).abs().mean(dim=1, keepdim=True)
                ghost = (e_bl < e_gt)[mask].float().mean().item() * 100
                if alpha_p is not None:
                    am, asd = alpha_p.mean().item(), alpha_p.std().item()
                elif opacity_head:
                    am, asd = m._alpha_mean, float('nan')
                else:
                    am, asd = 1.0, 0.0
                print(f'  step {step:4d} | L1 {loss.item():.4f} | PSNR {psnr(out, g):.2f} '
                      f'| ghost {ghost:5.1f}% | alpha {am:.3f}+-{asd:.3f}')
    if alpha_p is not None:
        with torch.no_grad():
            q = torch.quantile(alpha_p.flatten(), torch.tensor([0.05, 0.5, 0.95], device=device))
            print('  alpha quantiles p5/p50/p95: %.3f %.3f %.3f' % tuple(q.tolist()))
        m._alpha_override = None
    return m


def main():
    device = torch.device('cuda')
    cfg = yaml.safe_load(open('configs/train/train-m3svd-ghost.yaml'))
    data = load_pair(device)
    with torch.no_grad():
        print('blend PSNR vs GT %.2f' % psnr(data[5], data[2]))
    run(cfg, device, 'A baseline', False, 1.0, data)
    torch.cuda.empty_cache()
    run(cfg, device, 'C free alpha', False, 4.0, data, free_alpha=True, lambda_cov=0.0)


if __name__ == '__main__':
    main()
