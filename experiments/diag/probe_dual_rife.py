"""Interpolate each modality independently with RIFE, then apply the fusion rule.

Every previous variant (gaussians, warp-average, depth splatting, gating) built
the infrared middle frame by warping the anchors with the *visible* flow and
averaging -- i.e. it was always a double exposure. Feeding a double exposure of
a hot subject into ``T = max(Y_vis, Y_ir)`` re-injects exactly the translucent
ghost the whole project is trying to remove, because ``max`` takes the brighter
of the two and the IR subject is usually the brighter one.

So: no shared flow, no averaging. Run the off-the-shelf VFI on each modality.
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
OUT = Path('save/vis_dual')
OUT.mkdir(parents=True, exist_ok=True)
ONNX = '/home/zeyang/vfi/rife49.onnx'
G = 8
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]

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


cfg = yaml.safe_load(open(sys.argv[2]))
m = models.make(cfg['model']).to(dev)
sd = torch.load(sys.argv[1], map_location='cpu')
if isinstance(sd, dict) and 'model' in sd:
    sd = sd['model']
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False)
m.eval()
LP = lpips_lib.LPIPS(net='alex').to(dev).eval()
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
        vm = rife(a, b)
        im_ = rife(ia, ib)
        f01 = m.spynet(a, b)
        f10 = m.spynet(b, a)
        from models.gaussian_fusion import flow_warp
        t = torch.tensor([0.5], device=dev).view(1, 1, 1, 1)
        iw = 0.5 * (flow_warp(ia, -t * f01) + flow_warp(ib, -(1 - t) * f10))
        last.weight.data.zero_(); last.bias.data.zero_()
        base = m(a, ia, b, ib, scale=(1.0, 1.0),
                 tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
        last.weight.data.copy_(w_orig); last.bias.data.copy_(b_orig)

        cand = {
            'blend': ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib),
            'base(nores)': base,
            'rifeA_irwarp': ftgt(vm, iw),
            'rifeA_irblend': ftgt(vm, 0.5 * ia + 0.5 * ib),
            'dual_rife': ftgt(vm, im_),
            'dual_vis_only': ftgt(vm, ig),      # privileged upper bound
        }
    row = {}
    for k, v in cand.items():
        row[k] = (psnr(v, T), float(LP(v * 2 - 1, T * 2 - 1).item()))
        res.setdefault(k, []).append(row[k])
    per.append((video, row))
    print('%-11s ' % video + '  '.join('%s %.2f/%.4f' % (k, v[0], v[1])
                                       for k, v in row.items()), flush=True)

print()
print('=== mean over 5 large-motion clips (gap 8), scored against T ===')
print('%-16s %9s %9s' % ('candidate', '->T dB', 'LPIPS'))
for k, v in sorted(res.items(), key=lambda kv: -np.mean([x[0] for x in kv[1]])):
    p = np.mean([x[0] for x in v]); l = np.mean([x[1] for x in v])
    print('%-16s %9.3f %9.4f' % (k, p, l))

print()
print('=== per-clip, dual_rife vs base(nores) ===')
for video, row in per:
    print('%-11s dual %6.2f/%.4f   base %6.2f/%.4f   d=%+5.2f dB %+7.4f LPIPS' %
          (video, row['dual_rife'][0], row['dual_rife'][1],
           row['base(nores)'][0], row['base(nores)'][1],
           row['dual_rife'][0] - row['base(nores)'][0],
           row['dual_rife'][1] - row['base(nores)'][1]))

# ---------------------------------------------------------------- visuals
print()
print('=== dumping visuals ===')
for video, L in SEGS[:2]:
    a, b, ia, ib, g, ig = load_pair(video, L)
    with torch.inference_mode():
        T = ftgt(g, ig)
        vm = rife(a, b); im_ = rife(ia, ib)
        f01 = m.spynet(a, b); f10 = m.spynet(b, a)
        from models.gaussian_fusion import flow_warp
        t = torch.tensor([0.5], device=dev).view(1, 1, 1, 1)
        iw = 0.5 * (flow_warp(ia, -t * f01) + flow_warp(ib, -(1 - t) * f10))
        last.weight.data.zero_(); last.bias.data.zero_()
        base = m(a, ia, b, ib, scale=(1.0, 1.0),
                 tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
        last.weight.data.copy_(w_orig); last.bias.data.copy_(b_orig)
        cells = [('GT', g), ('T', T),
                 ('blend', ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)),
                 ('base(nores)', base),
                 ('vis_rife', vm), ('ir_rife', im_),
                 ('dual_rife', ftgt(vm, im_)),
                 ('rifeA_irwarp', ftgt(vm, iw)), ('vis_rife_irGT', ftgt(vm, ig))]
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
    print('%-11s %s' % (video, ' | '.join(n for n, _ in cells)))
print('done ->', OUT)
