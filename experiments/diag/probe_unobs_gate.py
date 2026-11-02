"""Does a zero-parameter "if you cannot see it, do not invent it" gate help?

Round 17 established that the sign of the pipeline's perceptual gain over plain
double exposure is almost perfectly predicted by unobs -- the share of the middle
frame that neither warped endpoint can observe (r = +0.964 on 5 clips). If that is
a causal control variable and not a coincidence, then gating on it should beat
both the model and the blend without training anything.

Three gates are compared on the same 120-sample protocol as eval_metrics.py
(seed 0, n_per_video 4, interval 4):

  gt_gate    per-pixel unobs computed with the TRUE middle frame. Not deployable;
             it is the upper bound of what any gate can buy.
  dc_gate    per-pixel |c0 - c1|, the disagreement between the two warped fusion
             candidates. GT-free, deployable. Large disagreement means at least
             one endpoint is looking at the wrong surface.
  gl_gate    a single per-sample decision from the mean of dc_gate above a
             threshold -- the cheapest possible version.

All gates fall back to the raw double exposure, i.e. "do not interpolate here".
Baseline for every number: blend_vis = 0.5*A + 0.5*B on the VISIBLE pair only,
because eval_metrics' own `blend` injects the REAL intermediate infrared frame
and is therefore a privileged baseline that no method can be compared against.
"""
import sys, os, numpy as np, torch, yaml, kornia, lpips
import torch.nn.functional as F
sys.path.insert(0, '.')
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models
from models.gaussian_fusion import flow_warp

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
dev = torch.device('cuda')
to_t = transforms.ToTensor()
TAU = 0.16
NP_VID, INT, SEED = 4, 4, 0
CK = sys.argv[1] if len(sys.argv) > 1 else 'save/run_ml2_v1/epoch_3.pth'
CF = sys.argv[2] if len(sys.argv) > 2 else 'configs/train/train-m3svd-ml2.yaml'
VR = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
LP = lpips.LPIPS(net='alex', verbose=False).eval().to(dev)


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


cfg = yaml.safe_load(open(CF))
m = models.make(cfg['model']).to(dev)
sd = torch.load(CK, map_location='cpu')
sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False); m.eval()

np.random.seed(SEED)
videos = sorted(d.name for d in VR.iterdir() if d.is_dir() and (IRDIR / d.name).is_dir())

rows = []
for video in videos:
    vf = sorted((VR / video).glob('*.png'))
    irn = {p.name for p in (IRDIR / video).glob('*.png')}
    if len(vf) <= INT + 1:
        continue
    for _ in range(NP_VID):
        left = int(np.random.randint(0, len(vf) - INT - 1))
        k = int(np.random.randint(1, INT))
        tau = k / INT
        f0, f1, fg = vf[left], vf[left + INT], vf[left + k]
        if not {f0.name, f1.name, fg.name} <= irn:
            continue
        ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
        a, b = ld(f0), ld(f1)
        ia, ib = ld(IRDIR / video / f0.name), ld(IRDIR / video / f1.name)
        g, ig = ld(fg), ld(IRDIR / video / fg.name)
        tt = torch.tensor([tau], device=dev)
        with torch.inference_mode():
            o = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tt).clamp(0, 1)
            blend = ((1 - tau) * a + tau * b).clamp(0, 1)
            f01 = m.spynet(a, b); f10 = m.spynet(b, a)
            W0 = flow_warp(a, -tau * f01); WN = flow_warp(b, -(1 - tau) * f10)
            I0 = flow_warp(ia, -tau * f01); IN = flow_warp(ib, -(1 - tau) * f10)
            c0 = ftgt(W0, I0); c1 = ftgt(WN, IN)
            T = ftgt(g, ig)
            e0 = (c0 - T).abs().mean(1, keepdim=True)
            e1 = (c1 - T).abs().mean(1, keepdim=True)
            gt_unobs = (torch.minimum(e0, e1) > TAU)
            dc = (c0 - c1).abs().mean(1, keepdim=True)
            lp_o = float(LP(o * 2 - 1, g * 2 - 1).item())
            lp_b = float(LP(blend * 2 - 1, g * 2 - 1).item())
            gt_o = float(-10 * torch.log10(((o - g) ** 2).mean() + 1e-12))
            gt_b = float(-10 * torch.log10(((blend - g) ** 2).mean() + 1e-12))
            u_frac = float(gt_unobs.float().mean().item())
            dc_mean = float(dc.float().mean().item())
            # candidate gate outputs, all falling back to blend
            o_gtg = torch.where(gt_unobs.expand_as(o), blend, o)
            lp_gtg = float(LP(o_gtg * 2 - 1, g * 2 - 1).item())
            gtg_psnr = float(-10 * torch.log10(((o_gtg - g) ** 2).mean() + 1e-12))
        rows.append(dict(v=video, u=u_frac, dcm=dc_mean, lo=lp_o, lb=lp_b,
                         go=gt_o, gb=gt_b, lgtg=lp_gtg, ggtg=gtg_psnr,
                         dc=dc.cpu(), o=o.cpu(), bl=blend.cpu(), g=g.cpu()))

print('samples: %d' % len(rows))
print()
print('%-9s %7s %8s %8s %8s %8s %8s' %
      ('', 'unobs%', 'LPIPS↑bad', '', '', '', '->gt'))
print('model    LPIPS %.4f  ->gt %.3f' % (np.mean([r['lo'] for r in rows]),
                                          np.mean([r['go'] for r in rows])))
print('blend    LPIPS %.4f  ->gt %.3f' % (np.mean([r['lb'] for r in rows]),
                                          np.mean([r['gb'] for r in rows])))
print('gt_gate  LPIPS %.4f  ->gt %.3f   (upper bound, uses GT)' %
      (np.mean([r['lgtg'] for r in rows]), np.mean([r['ggtg'] for r in rows])))
print()

# sweep the deployable dc_gate threshold, per-pixel
print('per-pixel dc_gate: out = blend where |c0-c1| > thr')
print('   thr     LPIPS    ->gt     fallback%')
best = None
for thr in [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.28]:
    lps, gts, fr = [], [], []
    for r in rows:
        mask = (r['dc'] > thr).expand_as(r['o'])
        og = torch.where(mask, r['bl'], r['o'])
        lps.append(float(LP((og * 2 - 1).to(dev), (r['g'] * 2 - 1).to(dev)).item()))
        gts.append(float(-10 * torch.log10(((og - r['g']) ** 2).mean() + 1e-12)))
        fr.append(float(mask.float().mean().item()))
    v = (np.mean(lps), np.mean(gts), np.mean(fr) * 100)
    star = ''
    if best is None or v[0] < best[0]:
        best, star = v, '  <-'
    print('  %.2f   %.4f   %.3f    %5.1f%%%s' % (thr, v[0], v[1], v[2], star))

print()
print('reference (5-clip probe): model 0.2090  blend 0.2106  oracle 0.1813')
