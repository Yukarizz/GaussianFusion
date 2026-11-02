"""Where does the remaining error live: the visible side or the infrared side?

The fusion rule is Y = max(Y_vis, Y_ir).  That makes the two modalities
separable at output time: any pixel where Y_ir > Y_vis is a pixel whose
luminance was taken *entirely* from the infrared frame, and any pixel where
Y_vis >= Y_ir is taken entirely from visible.  So the output error can be split
into two disjoint sets without touching the model.

If the error concentrates on the IR-dominant set, interpolating infrared is the
bottleneck and no amount of visible-side work will help -- which is what the
earlier `rife_irgt` (31.90 dB) vs `dual_rife` (27.10 dB) gap already hinted at.
"""
import sys
from pathlib import Path

import kornia
import torch
import yaml
from PIL import Image
from torchvision import transforms

sys.path.insert(0, '.')
import models

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
dev = torch.device('cuda')
to_t = transforms.ToTensor()
G = 8
CLIPS = [('1230_1154', [336, 368]), ('0118_1803', [208, 224, 256, 272, 368]),
         ('0117_1620', [0, 80, 144, 176, 256])]


def ycc(x):
    return kornia.color.rgb_to_ycbcr(x)


def ftgt(v, i):
    vy, iy = ycc(v), ycc(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def load_model(ckpt, cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev)
    sd = torch.load(ckpt, map_location='cpu')
    sd = sd.get('model', sd)
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    return m.eval()


# current best: reg weights + frozen RIFE flow
mdl = load_model('save/run_reg_v1/best.pth', 'configs/train/train-m3svd-rife.yaml')
tau = torch.tensor([0.5], device=dev)
ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)

tot = {'ir': [0.0, 0], 'vis': [0.0, 0]}
print('%-11s %-4s  %8s %8s %8s %8s %8s' % ('clip', 'L', 'psnr', 'ir_share', 'err_ir', 'err_vis', 'psnr_vis'))
for clip, Ls in CLIPS:
    vf = sorted((VID / clip).glob('*.png'))
    for L in Ls:
        a, b = ld(vf[L]), ld(vf[L + G])
        ia, ib = ld(IRDIR / clip / vf[L].name), ld(IRDIR / clip / vf[L + G].name)
        g_, ig = ld(vf[L + 4]), ld(IRDIR / clip / vf[L + 4].name)
        with torch.inference_mode():
            T = ftgt(g_, ig)
            y = mdl(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
            y = (y[0] if isinstance(y, tuple) else y).clamp(0, 1)
            vy, iy = ycc(g_)[:, 0:1], ycc(ig)[:, 0:1]
            m_ir = (iy > vy).float()                       # luminance came from IR
            e = ((y - T) ** 2).mean(1, keepdim=True)
            ps = float(-10 * torch.log10(e.mean() + 1e-12))
            e_ir = float((e * m_ir).sum() / m_ir.sum().clamp(min=1))
            e_vi = float((e * (1 - m_ir)).sum() / (1 - m_ir).sum().clamp(min=1))
            share = float(m_ir.mean())
        tot['ir'][0] += e_ir * share
        tot['ir'][1] += share
        tot['vis'][0] += e_vi * (1 - share)
        tot['vis'][1] += 1 - share
        print('%-11s L%-4d  %8.2f %8.2f %8.4f %8.4f %8.2f'
              % (clip, L, ps, share, e_ir, e_vi, -10 * __import__('math').log10(e_vi + 1e-12)), flush=True)

print()
w_ir = tot['ir'][1] / (tot['ir'][1] + tot['vis'][1])
print('pixel share  IR-dominant %.2f  vis-dominant %.2f' % (w_ir, 1 - w_ir))
print('error share  IR %.2f  vis %.2f'
      % (tot['ir'][0] / (tot['ir'][0] + tot['vis'][0]),
         tot['vis'][0] / (tot['ir'][0] + tot['vis'][0])))
print('per-pixel MSE  IR-dom %.4f  vis-dom %.4f'
      % (tot['ir'][0] / tot['ir'][1], tot['vis'][0] / tot['vis'][1]))
