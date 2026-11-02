"""Score RIFE against the same ghost criterion the model is being judged by.

The previous turn dismissed RIFE's interpolation because on the 5-clip set its
PSNR (22.553) came in below the model's (22.689). That was self-refuting: the
whole point of introducing the ghost coefficient was that PSNR and LPIPS
*reward* the double exposure, so PSNR cannot be used to rank a de-ghosting
method. This script measures what should have been measured.

Candidates, all scored against T on the same 12 clean large-motion windows:
  blend           the double exposure itself; ghost = 1.0 by construction
  reg             current best ghost coefficient (0.647)
  dual_rife       RIFE on the visible pair, RIFE on the IR pair, then T = max(Y,Y)
                  -- RIFE used purely as an interpolator, no model involved
  rife_irwarp     RIFE visible frame + IR warped by our own Spynet half-flow
                  -- isolates "RIFE improves visible interpolation but the IR
                     channel still comes from a double exposure"
  rife_irgt       RIFE visible frame + the REAL IR middle frame
                  -- privileged upper bound for any visible-side fix
"""
import sys, os, json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
import kornia
import lpips as lpips_lib
import onnxruntime as ort
from PIL import Image
from torchvision import transforms

sys.path.insert(0, '.')
import models
from models.gaussian_fusion import flow_warp

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
ONNX = '/home/zeyang/vfi/rife49.onnx'
dev = torch.device('cuda')
to_t = transforms.ToTensor()
LP = lpips_lib.LPIPS(net='alex').to(dev).eval()
sess = ort.InferenceSession(ONNX, providers=['CPUExecutionProvider'])


def rife(a, b, t=0.5):
    o = sess.run(None, {'img0': a.detach().cpu().numpy().astype(np.float32),
                        'img1': b.detach().cpu().numpy().astype(np.float32),
                        'timestep': np.array([t], dtype=np.float32)})[0]
    return torch.from_numpy(o).clamp(0, 1).to(dev)


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def luma(x):
    return kornia.color.rgb_to_grayscale(x)


def ghost_coef(out, T, blend, frac=0.10):
    with torch.no_grad():
        g = luma(blend) - luma(T)
        e = luma(out) - luma(T)
        thr = torch.quantile(g.abs().flatten(), 1.0 - frac)
        m = (g.abs() >= thr).to(g.dtype)
        return float((e * g * m).sum() / ((g * g * m).sum() + 1e-8))


def psnr(o, T):
    return float(-10 * torch.log10(((o - T) ** 2).mean() + 1e-12))


def load_model(ckpt, cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev)
    sd = torch.load(ckpt, map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    return m.eval()


def main():
    ref = json.loads(Path(os.environ.get('REF_JSON', 'save/clean_motion.json')).read_text())
    wins = [(r['clip'], r['L']) for r in ref['per']]
    m = load_model(os.environ.get('REG_CKPT', 'save/run_reg_v1/best.pth'),
                   'configs/train/train-m3svd-reg.yaml')
    t = torch.tensor([0.5], device=dev)
    keys = ('blend', 'reg', 'dual_rife', 'rife_irwarp', 'rife_irgt')
    acc = {k: [] for k in keys}
    rows = []
    for name, L in wins:
        vf = sorted((VID / name).glob('*.png'))
        ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
        a, b = ld(vf[L]), ld(vf[L + 8])
        ia, ib = ld(IRDIR / name / vf[L].name), ld(IRDIR / name / vf[L + 8].name)
        g_, ig = ld(vf[L + 4]), ld(IRDIR / name / vf[L + 4].name)
        with torch.inference_mode():
            T = ftgt(g_, ig)
            blend = ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)
            y = m(a, ia, b, ib, scale=(1.0, 1.0), tau=t)
            reg = (y[0] if isinstance(y, tuple) else y).clamp(0, 1)
            vm = rife(a, b)
            im = rife(ia, ib)
            f01 = m.spynet(a, b)
            f10 = m.spynet(b, a)
            t4 = torch.tensor([0.5], device=dev).view(1, 1, 1, 1)
            iw = 0.5 * (flow_warp(ia, -t4 * f01) + flow_warp(ib, -(1 - t4) * f10))
            outs = {'blend': blend, 'reg': reg, 'dual_rife': ftgt(vm, im),
                    'rife_irwarp': ftgt(vm, iw), 'rife_irgt': ftgt(vm, ig)}
        row = {'clip': name, 'L': L}
        for k in keys:
            o = outs[k]
            row[k] = (psnr(o, T), float(LP(o * 2 - 1, T * 2 - 1).item()),
                      ghost_coef(o, T, blend))
            acc[k].append(row[k])
        rows.append(row)
        print('%-11s L%-4d ' % (name, L) + ' '.join(
            '%s %5.2f/%5.2f' % (k[:9], row[k][0], row[k][2]) for k in keys[1:]),
            flush=True)

    print()
    print('%-12s %8s %8s %10s %10s' % ('method', '->T dB', 'LPIPS', 'ghost', 'ghost<0.45'))
    print('-' * 54)
    for k in keys:
        p = sum(x[0] for x in acc[k]) / len(acc[k])
        l = sum(x[1] for x in acc[k]) / len(acc[k])
        gh = sum(x[2] for x in acc[k]) / len(acc[k])
        n = sum(1 for x in acc[k] if x[2] < 0.45)
        print('%-12s %8.2f %8.4f %10.3f %6d/%d' % (k, p, l, gh, n, len(acc[k])))
    Path('save/ghost_rife.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
