"""Why does RIFE win? Cross the two modalities instead of guessing.

Fusion is Y = max(Y_vis, Y_ir), so an output can be rebuilt from any pair of
intermediate frames.  That makes the gap between "ours" and "RIFE dual"
decomposable by swapping one modality at a time:

    ours          = fuse(aux_vis,  aux_ir )        our pipeline, RIFE flow, no fine-tune
    ours + RIFE IR= fuse(aux_vis,  rife_ir )
    ours + RIFE vis= fuse(rife_vis, aux_ir )
    RIFE dual     = fuse(rife_vis, rife_ir)

If the gap collapses when only the infrared side is swapped, infrared
interpolation is the bottleneck; if it collapses when only the visible side is
swapped, the visible synthesis is.  Also reports each modality's midpoint
against its own ground truth, which is the cleanest single number.

Everything runs on the regression output route, because that is the route the
checkpoints were trained on (the residual-head route was never trained).
"""
import os
import sys
from pathlib import Path

os.environ.setdefault('OVERFIT_REGRESS_OUT', '1')
sys.path.insert(0, '.')

import json

import kornia
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torchvision import transforms

import models

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
ONNX = '/home/zeyang/vfi/rife49.onnx'
dev = torch.device('cuda')
to_t = transforms.ToTensor()
G = 8

_sess = ort.InferenceSession(ONNX, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])


def rife(a, b, t=0.5):
    """Full-resolution RIFE synthesis (pad to /32, crop back)."""
    H, W = a.shape[2:]
    ph, pw = (-H) % 32, (-W) % 32
    ap = F.pad(a, (0, pw, 0, ph), mode='replicate')
    bp = F.pad(b, (0, pw, 0, ph), mode='replicate')
    o = _sess.run(None, {'img0': ap.cpu().numpy().astype('float32'),
                         'img1': bp.cpu().numpy().astype('float32'),
                         'timestep': np.array([t], np.float32)})[0]
    return torch.from_numpy(o[:, :, :H, :W]).to(a.device).clamp(0, 1)


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def psnr(o, t):
    return float(-10 * torch.log10(((o - t) ** 2).mean() + 1e-12))


def hf(x):
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
                     device=x.device).view(1, 1, 3, 3).repeat(x.shape[1], 1, 1, 1)
    return float((F.conv2d(x, k, padding=1, groups=x.shape[1]) ** 2).mean()) * 1e4


def load_model(ckpt, cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev)
    sd = torch.load(ckpt, map_location='cpu')
    sd = sd.get('model', sd)
    m.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in sd.items()},
                      strict=False)
    return m.eval()


mdl = load_model('save/run_reg_v1/best.pth', 'configs/train/train-m3svd-rife.yaml')
tau = torch.tensor([0.5], device=dev)
ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)

ref = json.loads(Path('save/clean_motion.json').read_text())
wins = [(r['clip'], r['L']) for r in ref['per']]

COMBOS = [
    ('blend', 'blend_vis', 'blend_ir'),
    ('rife_vis+blend_ir', 'rife_vis', 'blend_ir'),
    ('blend_vis+rife_ir', 'blend_vis', 'rife_ir'),
    ('rife_dual', 'rife_vis', 'rife_ir'),
    ('rife_vis+irGT', 'rife_vis', 'ir_gt'),
    ('ours', 'aux_vis', 'aux_ir'),
    ('ours+rife_ir', 'aux_vis', 'rife_ir'),
    ('rife_vis+aux_ir', 'rife_vis', 'aux_ir'),
    ('ours+irGT', 'aux_vis', 'ir_gt'),
    ('blend_vis+irGT', 'blend_vis', 'ir_gt'),
]

acc = {}
mod = {'vis': {}, 'ir': {}}
print('%-11s %-4s ' % ('clip', 'L') + ' '.join('%9s' % c[0][:9] for c in COMBOS))
print('-' * 140)
for clip, L in wins:
    vf = sorted((VID / clip).glob('*.png'))
    a, b = ld(vf[L]), ld(vf[L + G])
    ia, ib = ld(IRDIR / clip / vf[L].name), ld(IRDIR / clip / vf[L + G].name)
    g_, ig = ld(vf[L + G // 2]), ld(IRDIR / clip / vf[L + G // 2].name)
    with torch.inference_mode():
        T = ftgt(g_, ig)
        out = mdl(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
        aux = mdl._aux_outputs
        src = {
            'blend_vis': 0.5 * a + 0.5 * b,
            'blend_ir': 0.5 * ia + 0.5 * ib,
            'rife_vis': rife(a, b),
            'rife_ir': rife(ia, ib),
            'aux_vis': aux['vis_tau'].clamp(0, 1),
            'aux_ir': aux['ir_tau'].clamp(0, 1),
            'ir_gt': ig,
        }
        for nm, v, i in COMBOS:
            y = ftgt(src[v], src[i])
            acc.setdefault(nm, []).append(psnr(y, T))
        # per-modality midpoint quality against its own ground truth
        for tag, truth in (('vis', g_), ('ir', ig)):
            for s in ('blend_' + tag, 'rife_' + tag, 'aux_' + tag):
                mod[tag].setdefault(s, []).append((psnr(src[s], truth), hf(src[s])))
        mod['ir'].setdefault('ir_gt', []).append((99.0, hf(ig)))
    print('%-11s L%-4d ' % (clip, L) + ' '.join('%9.2f' % acc[c[0]][-1] for c in COMBOS), flush=True)

print()
print('%-18s %8s' % ('fusion (vis+ir)', '->T dB'))
print('-' * 28)
for nm, _, _ in COMBOS:
    print('%-18s %8.2f' % (nm, sum(acc[nm]) / len(acc[nm])))

print()
print('%-10s %8s %8s' % ('midpoint', 'PSNR', 'HF*1e4'))
print('-' * 30)
for tag, truth in (('vis', 'g'), ('ir', 'ig')):
    for s, v in mod[tag].items():
        p = sum(x[0] for x in v) / len(v)
        h = sum(x[1] for x in v) / len(v)
        print('%-10s %8.2f %8.2f' % (s, p, h))
    print()
