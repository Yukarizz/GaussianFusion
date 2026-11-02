"""Inference-only sweep of CGM fusion policies on the worst big-motion clips.

Hypothesis: `feat_tau = w0*warped_0 + w1*warped_1` with `w1 = 1 - w0` is a
convex combination, so wherever the two warps disagree (occlusion boundary,
weak-texture car body) the moving object is inevitably rendered as a partial
transparency -- i.e. the "semi-transparent smear". If true, sharpening the
confidence (larger occ_gamma, i.e. approaching winner-take-all) should raise
model->GT and lower the ghost fraction without any retraining.

ghost_frac: over the top-5% moving-object pixels (|gt - blend| large), the
fraction where the output is closer to the 0.5 double-exposure than to the real
intermediate frame. Lower is better; 1.0 means the network reproduced the blend.

Usage:
  python diag_fusion_policy.py --model save/run_tc_v1/epoch_20.pth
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
import yaml
from PIL import Image
from torchvision import transforms
import kornia

# video, left index, interval (middle frame = left + interval//2)
SEGS = [
    ('1207_1712', 449, 8),
    ('0115_1834', 224, 8),
    ('0114_1551', 380, 8),
    ('0114_1609', 814, 8),
]

POLICIES = [
    ('soft_g4 (current)', dict(use_occlusion_fusion=True, occ_gamma=4.0)),
    ('soft_g10', dict(use_occlusion_fusion=True, occ_gamma=10.0)),
    ('hard_g50', dict(use_occlusion_fusion=True, occ_gamma=50.0)),
    ('learned_mask', dict(use_occlusion_fusion=False, occ_gamma=4.0)),
]


def psnr(a, b):
    return (-10.0 * torch.log10(((a - b) ** 2).mean() + 1e-8)).item()


def fusion_target_of(vis, ir):
    vy = kornia.color.rgb_to_ycbcr(vis)
    iy = kornia.color.rgb_to_ycbcr(ir)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def load_model(path, cfg_path, device):
    import models
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(device)
    ck = torch.load(path, map_location='cpu')
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='save/run_tc_v1/epoch_20.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-fusion.yaml')
    ap.add_argument('--data_root', default='data/M3SVD/test')
    ap.add_argument('--gpu', default='0')
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda')
    model = load_model(args.model, args.config, device)
    ta = model.temporal_attn
    print(f'baseline attrs: use_occlusion_fusion={ta.use_occlusion_fusion} '
          f'occ_gamma={ta.occ_gamma}')

    vis_root = Path(args.data_root) / 'visible_Enhance'
    ir_root = Path(args.data_root) / 'infrared_Enhance'
    to_t = transforms.ToTensor()

    # ---- load all segments once
    samples = []
    for video, left, interval in SEGS:
        vfiles = sorted((vis_root / video).glob('*.png'))
        ifiles = {p.name for p in (ir_root / video).glob('*.png')}
        if len(vfiles) <= left + interval + 1:
            print(f'skip {video}: only {len(vfiles)} frames')
            continue
        f0, f1 = vfiles[left], vfiles[left + interval]
        fg = vfiles[left + interval // 2]
        if f0.name not in ifiles or f1.name not in ifiles or fg.name not in ifiles:
            print(f'skip {video}: IR mismatch')
            continue
        ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(device)
        vis0, vis1 = ld(f0), ld(f1)
        ir0, ir1 = ld(ir_root / video / f0.name), ld(ir_root / video / f1.name)
        gt = ld(fg)
        ir_gt = ld(ir_root / video / fg.name)
        blend = (0.5 * vis0 + 0.5 * vis1).clamp(0, 1)
        tgt = fusion_target_of(gt, ir_gt)
        # moving-object mask: top 5% by |gt - blend|
        d = (gt - blend).abs().mean(dim=1, keepdim=True)
        thr = torch.quantile(d.flatten(), 0.95)
        mask = d > thr
        samples.append(dict(video=video, tag=f'{f0.stem}..{f1.stem}',
                            vis0=vis0, vis1=vis1, ir0=ir0, ir1=ir1,
                            gt=gt, tgt=tgt, blend=blend, mask=mask))
        print(f'loaded {video} {f0.stem}..{f1.stem}  moving_px={mask.float().mean().item()*100:.1f}%')

    tau_t = torch.tensor([0.5], dtype=torch.float32, device=device)

    results = {}
    for name, attrs in POLICIES:
        ta.use_occlusion_fusion = attrs['use_occlusion_fusion']
        ta.occ_gamma = attrs['occ_gamma']
        rows = []
        for s in samples:
            with torch.inference_mode():
                out = model(s['vis0'], s['ir0'], s['vis1'], s['ir1'],
                            scale=(1.0, 1.0), tau=tau_t).clamp(0, 1)
            m = s['mask']
            e_gt = ((out - s['gt']).abs()).mean(dim=1, keepdim=True)
            e_bl = ((out - s['blend']).abs()).mean(dim=1, keepdim=True)
            ghost = (e_bl < e_gt)[m].float().mean().item()
            rows.append((s['video'], s['tag'], psnr(out, s['gt']),
                         psnr(out, s['tgt']), psnr(s['blend'], s['gt']), ghost))
        results[name] = rows

    print()
    hdr = f'{"policy":<20} {"video":<12} {"frames":<15} {"->GT":>7} {"->tgt":>7} ' \
          f'{"blend->GT":>9} {"ghost%":>7}'
    print(hdr)
    print('-' * len(hdr))
    for name, rows in results.items():
        for r in rows:
            print(f'{name:<20} {r[0]:<12} {r[1]:<15} {r[2]:>7.3f} {r[3]:>7.3f} '
                  f'{r[4]:>9.3f} {r[5]*100:>6.1f}%')
        avg_gt = np.mean([r[2] for r in rows])
        avg_tgt = np.mean([r[3] for r in rows])
        avg_gh = np.mean([r[5] for r in rows]) * 100
        print(f'{"  >> mean":<20} {"":<12} {"":<15} {avg_gt:>7.3f} {avg_tgt:>7.3f} '
              f'{"":>9} {avg_gh:>6.1f}%')
        print('-' * len(hdr))


if __name__ == '__main__':
    main()
