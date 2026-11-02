"""Swap the geometry engine: RIFE supplies the middle-frame visible pixels,
our fusion rule (T = max(Y_vis, Y_ir)) still supplies the cross-modal part.

The pipeline's bottleneck decomposed into two independent failures:
  * the residual head destroys detail (zeroing it: 21.97 -> 22.65 dB,
    LPIPS 0.2099 -> 0.1734);
  * the frozen Spynet flow is wrong on large motion (fb consistency 27.2 px),
    so even the residual-free base shows doubled limbs.

RIFE does not need our flow: it regresses the middle flow directly. So we keep
the fusion task and replace only the geometry:

    out = ftgt(RIFE(vis_0, vis_N), infrared_middle)

Infrared middle is taken three ways, since the IR sensor sees the same scene but
its own motion estimate is unavailable:
    ir_warp  : 0.5*(warp_ir_0 + warp_ir_N) using the model's flow
    ir_blend : 0.5*(ir_0 + ir_N)           (double exposure)
    ir_left  : ir_0                        (nearest anchor)
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from pathlib import Path
from torchvision import transforms

sys.path.insert(0, '.')
import models
import lpips as lpips_lib
import kornia
import onnxruntime as ort

dev = torch.device('cuda')
to_t = transforms.ToTensor()
VR = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
OUT = Path('save/vis_rife_fuse')
OUT.mkdir(parents=True, exist_ok=True)
ONNX = '/home/zeyang/vfi/rife49.onnx'
G = 8
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]

sess = ort.InferenceSession(ONNX, providers=['CPUExecutionProvider'])
print('rife inputs', [i.name for i in sess.get_inputs()], flush=True)


def rife(a, b, t=0.5):
    o = sess.run(None, {'img0': a.numpy().astype(np.float32),
                        'img1': b.numpy().astype(np.float32),
                        'timestep': np.array([t], dtype=np.float32)})[0]
    return torch.from_numpy(o).clamp(0, 1).to(dev)


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


cfg = yaml.safe_load(open(sys.argv[2]))
m = models.make(cfg['model']).to(dev)
sd = torch.load(sys.argv[1], map_location='cpu')
if isinstance(sd, dict) and 'model' in sd:
    sd = sd['model']
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False)
m.eval()
LP = lpips_lib.LPIPS(net='alex').to(dev).eval()

# residual-free variant: the measured best of the current architecture
w_key = None
last = m.res_head[-1]
w_orig = last.weight.detach().clone()
b_orig = last.bias.detach().clone()


def load_pair(video, L):
    vf = sorted((VR / video).glob('*.png'))
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    a, b = ld(vf[L]), ld(vf[L + G])
    ia, ib = ld(IRDIR / video / vf[L].name), ld(IRDIR / video / vf[L + G].name)
    g, ig = ld(vf[L + G // 2]), ld(IRDIR / video / vf[L + G // 2].name)
    return a, b, ia, ib, g, ig


def psnr(o, T):
    return float(-10 * torch.log10(((o - T) ** 2).mean() + 1e-12))


res = {}
per = []
for video, L in SEGS:
    a, b, ia, ib, g, ig = load_pair(video, L)
    with torch.inference_mode():
        T = ftgt(g, ig)
        Bd = ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)
        # residual-free base from the model (its best measured form)
        last.weight.data.zero_(); last.bias.data.zero_()
        base = m(a, ia, b, ib, scale=(1.0, 1.0),
                 tau=torch.tensor([0.5], device=dev))
        base = base.clamp(0, 1)
        # flow-warped IR average, reuse the model's own flow
        f01 = m.spynet(a, b)
        f10 = m.spynet(b, a)
        from models.gaussian_fusion import flow_warp
        t = torch.tensor([0.5], device=dev).view(1, 1, 1, 1)
        iw = 0.5 * (flow_warp(ia, -t * f01) + flow_warp(ib, -(1 - t) * f10))
        vis_mid = rife(a.cpu(), b.cpu())

        cand = {
            'blend': Bd,
            'base(nores)': base,
            'rife_irwarp': ftgt(vis_mid, iw),
            'rife_irblend': ftgt(vis_mid, 0.5 * ia + 0.5 * ib),
            'rife_irleft': ftgt(vis_mid, ia),
            'rife_only': vis_mid,
        }
    last.weight.data.copy_(w_orig); last.bias.data.copy_(b_orig)
    row = {}
    for k, v in cand.items():
        p, l = psnr(v, T), float(LP(v * 2 - 1, T * 2 - 1).item())
        row[k] = (p, l)
        res.setdefault(k, []).append((p, l))
    per.append((video, row))
    print('%-11s ' % video + '  '.join('%s %.2f/%.4f' % (k, v[0], v[1])
                                       for k, v in row.items()), flush=True)

print()
print('=== mean over 5 large-motion clips (gap 8), scored against T ===')
print('%-16s %9s %9s' % ('candidate', '->T dB', 'LPIPS'))
for k, v in sorted(res.items(), key=lambda kv: -np.mean([x[0] for x in kv[1]])):
    print('%-16s %9.3f %9.4f' % (k, np.mean([x[0] for x in v]),
                                 np.mean([x[1] for x in v])))

# ---------------------------------------------------------------- visuals
print()
print('=== dumping visuals ===')
LAB = ['GT', 'T', 'blend', 'base(nores)', 'rife_irwarp', 'rife_irblend']
for video, L in SEGS[:2]:
    a, b, ia, ib, g, ig = load_pair(video, L)
    with torch.inference_mode():
        T = ftgt(g, ig)
        Bd = ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)
        last.weight.data.zero_(); last.bias.data.zero_()
        base = m(a, ia, b, ib, scale=(1.0, 1.0),
                 tau=torch.tensor([0.5], device=dev))
        base = base.clamp(0, 1)
        f01 = m.spynet(a, b); f10 = m.spynet(b, a)
        from models.gaussian_fusion import flow_warp
        t = torch.tensor([0.5], device=dev).view(1, 1, 1, 1)
        iw = 0.5 * (flow_warp(ia, -t * f01) + flow_warp(ib, -(1 - t) * f10))
        vis_mid = rife(a.cpu(), b.cpu())
        cells = [('GT', g), ('T', T), ('blend', Bd), ('base(nores)', base),
                 ('rife_irwarp', ftgt(vis_mid, iw)),
                 ('rife_irblend', ftgt(vis_mid, 0.5 * ia + 0.5 * ib))]
    last.weight.data.copy_(w_orig); last.bias.data.copy_(b_orig)
    ims = [(x[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
           for _, x in cells]
    h, w = ims[0].shape[:2]
    ncol = 3
    nrow = (len(ims) + ncol - 1) // ncol
    canvas = np.zeros((nrow * (h + 20), ncol * w, 3), np.uint8)
    for i, im in enumerate(ims):
        r, c = i // ncol, i % ncol
        canvas[r * (h + 20):r * (h + 20) + h, c * w:(c + 1) * w] = im
    Image.fromarray(canvas).save(OUT / ('%s_gap%d.png' % (video, G)))

    with torch.inference_mode():
        d = (a - b).abs().mean(1)[0]
        d = F.avg_pool2d(d[None, None], 31, 1, 15)[0, 0]
        cy, cx = np.unravel_index(int(d.argmax()), d.shape)
    bs, S = 120, 4
    y0 = max(0, min(h - bs, int(cy) - bs // 2))
    x0 = max(0, min(w - bs, int(cx) - bs // 2))
    zc = [np.array(Image.fromarray(im[y0:y0 + bs, x0:x0 + bs]).resize(
        (bs * S, bs * S), Image.NEAREST)) for im in ims]
    zh = zc[0].shape[0]
    zc_ = np.zeros((zh, len(zc) * zh, 3), np.uint8)
    for i, z in enumerate(zc):
        zc_[:, i * zh:(i + 1) * zh] = z
    Image.fromarray(zc_).save(OUT / ('%s_gap%d_zoom.png' % (video, G)))
    print('%-11s %s  crop (%d,%d)' % (video, ' | '.join(n for n, _ in cells), x0, y0))
print('done ->', OUT)
