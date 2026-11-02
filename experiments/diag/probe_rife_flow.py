"""Plug RIFE's pretrained flow into our own renderer.

The one thing our pipeline has never had is a *pretrained* motion estimator.
Everything so far used frozen SpyNet plus a 3-layer residual head trained from
scratch on 30 clips, and the ghost coefficient plateaued at 0.65 -- two thirds
of the double exposure untouched. RIFE-4.9 gets 0.43 with the same weights on
the same 12 windows, and its flow is the only real difference.

So: run RIFE once per window (onnxruntime, batch 1 -- the graph hardcodes the
batch dimension), take its two output grids, convert them to pixel
displacement, and hand them to our renderer in place of SpyNet's flow. Nothing
else changes: same checkpoint, same fusion, same renderer.
"""
import sys, os, json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
import yaml
import kornia
import lpips as lpips_lib
from onnx import helper, TensorProto
from PIL import Image
from torchvision import transforms

sys.path.insert(0, '.')
import models

SRC_ONNX = '/home/zeyang/vfi/rife49.onnx'
PROBE_ONNX = '/tmp/rife_flow_probe.onnx'
VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
dev = torch.device('cuda')
to_t = transforms.ToTensor()
lpips_fn = lpips_lib.LPIPS(net='alex').to(dev).eval()


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def luma(x):
    return kornia.color.rgb_to_grayscale(x)


def psnr(o, T):
    return float(-10 * torch.log10(((o - T) ** 2).mean() + 1e-12))


def ghost_coef(out, T, blend, frac=0.10):
    with torch.no_grad():
        oy, ty, by = luma(out), luma(T), luma(blend)
        g = by - ty
        e = oy - ty
        thr = torch.quantile(g.abs().flatten(), 1.0 - frac)
        m = (g.abs() >= thr).to(g.dtype)
        return float((e * g * m).sum() / ((g * g * m).sum() + 1e-8))


def build_flow_session():
    m = onnx.load(SRC_ONNX)
    g = m.graph
    for tname, alias in (('/Concat_39_output_0', 'flow0'), ('/Concat_40_output_0', 'flow1')):
        g.node.append(helper.make_node('Identity', [tname], [alias], name='id_' + alias))
        g.output.append(helper.make_tensor_value_info(alias, TensorProto.FLOAT, None))
    open(PROBE_ONNX, 'wb').write(m.SerializeToString())
    return ort.InferenceSession(PROBE_ONNX, providers=['CPUExecutionProvider'])


def rife_flow(sess, a, b, t=0.5):
    """a, b: (1,3,H,W) in [0,1] on any device. Returns pixel displacement fields
    d0 (sample img0 at t) and d1 (sample img1 at t), full resolution."""
    H, W = a.shape[2:]
    ph, pw = (-H) % 32, (-W) % 32
    ap = F.pad(a, (0, pw, 0, ph), mode='replicate')
    bp = F.pad(b, (0, pw, 0, ph), mode='replicate')
    ts = np.array([t], dtype=np.float32)
    o = sess.run(None, {
        'img0': ap.detach().cpu().numpy().astype(np.float32),
        'img1': bp.detach().cpu().numpy().astype(np.float32),
        'timestep': ts,
    })
    d = {}
    for nm, arr in zip([x.name for x in sess.get_outputs()], o):
        d[nm] = arr
    Hp, Wp = ap.shape[2], ap.shape[3]
    out = []
    for key in ('flow0', 'flow1'):
        f = torch.from_numpy(d[key]).to(a.device)[:, :, :H, :W]
        dx = f[:, 0] * (W - 1) / 2.0
        dy = f[:, 1] * (H - 1) / 2.0
        out.append(torch.stack([dx, dy], dim=1))
    return out[0], out[1]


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
    print('windows: %d' % len(wins), flush=True)

    ckpt = os.environ.get('REG_CKPT', 'save/run_reg_v1/best.pth')
    cfg = os.environ.get('REG_CFG', 'configs/train/train-m3svd-reg.yaml')
    model = load_model(ckpt, cfg)
    sess = build_flow_session()

    keys = ('reg', 'reg_rife', 'blend')
    acc = {k: [] for k in keys}
    rows = []
    for name, L in wins:
        vf = sorted((VID / name).glob('*.png'))

        def ld(p):
            return to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)

        a, b = ld(vf[L]), ld(vf[L + 8])
        ia, ib = ld(IRDIR / name / vf[L].name), ld(IRDIR / name / vf[L + 8].name)
        g_, ig = ld(vf[L + 4]), ld(IRDIR / name / vf[L + 4].name)
        d0, d1 = rife_flow(sess, a, b)
        tau = 0.5
        with torch.inference_mode():
            T = ftgt(g_, ig)
            blend = ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)
            model.flow_override = None
            y0 = model(a, ia, b, ib, scale=(1.0, 1.0), tau=torch.tensor([tau], device=dev))
            y0 = (y0[0] if isinstance(y0, tuple) else y0).clamp(0, 1)
            model.flow_override = (-d0 / tau, -d1 / (1 - tau))
            y1 = model(a, ia, b, ib, scale=(1.0, 1.0), tau=torch.tensor([tau], device=dev))
            y1 = (y1[0] if isinstance(y1, tuple) else y1).clamp(0, 1)
            model.flow_override = None
            outs = {'reg': y0, 'reg_rife': y1, 'blend': blend}
        row = {'clip': name, 'L': L}
        for k, o in outs.items():
            row[k] = (psnr(o, T), float(lpips_fn(o * 2 - 1, T * 2 - 1).item()), ghost_coef(o, T, blend))
            acc[k].append(row[k])
        rows.append(row)
        print('%-11s L%-4d ' % (name, L) + '  '.join(
            '%s %5.2f/%5.3f/%+5.2f' % (k, row[k][0], row[k][1], row[k][2]) for k in keys), flush=True)

    print()
    print('%-9s %8s %8s %8s %10s' % ('method', '->T dB', 'LPIPS', 'ghost', 'ghost<0.5'))
    print('-' * 48)
    for k in keys:
        p = sum(x[0] for x in acc[k]) / len(acc[k])
        l = sum(x[1] for x in acc[k]) / len(acc[k])
        gh = sum(x[2] for x in acc[k]) / len(acc[k])
        n = sum(1 for x in acc[k] if x[2] < 0.5)
        print('%-9s %8.2f %8.4f %8.3f %6d/%d' % (k, p, l, gh, n, len(acc[k])))
    Path('save/ghost_rife_flow.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
