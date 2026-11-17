"""Is there information in the focus region that nothing is mining?

The user's framing, which this tests: assume one modality is always usable.  When
MY motion cannot be estimated, attend to the OTHER modality's region hint, and
mine the hidden information in my own modality over that region.

That is a claim about unused information, not about output error -- and the
earlier test rejected only the error version.  So the test here is an oracle:

  R      = top 10% of (1 - e_vis) * motion_ir * e_ir      (visible unusable,
           infrared moving and reliable).  Two variants, symmetric.
  claim  the fused output inside R is missing detail that is available, so
         adding high-frequency content there must raise PSNR.

Both directions are tried, because "mine MY modality" and "mine the OTHER
modality" are different mechanisms and only one of them may hold.
"""
import os, sys, glob
import numpy as np, torch, torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
sys.path.insert(0, '/home/athena/code/GaussianFusion')
from demo_fusion import load_model

dev = 'cuda:0'; to_t = T.ToTensor(); D = 'data/M3SVD/test'; CROP = 320


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def ld(s, mod, i, n):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    fs = sorted(glob.glob(os.path.join(D, sub, s, '*.png')))
    i = max(1, min(i, len(fs)))
    x = to_t(Image.open(fs[i - 1]).convert('RGB')).unsqueeze(0)
    h, w = x.shape[-2:]
    return x[:, :, h // 2 - CROP // 2:h // 2 + CROP // 2,
             w // 2 - CROP // 2:w // 2 + CROP // 2].to(dev)


def psnr(a, b):
    return 10 * np.log10(1 / max(float(((a - b) ** 2).mean()), 1e-12))


def hp(x, k=9):
    return x - F.avg_pool2d(x, k, 1, k // 2)


def norm01(x):
    return (x - x.amin()) / (x.amax() - x.amin() + 1e-8)


CKPT = os.environ.get('CKPT', 'save/run_tri/epoch_3.pth')
CFG = os.environ.get('CFG', 'configs/train/train-m3svd-tri-v2.yaml')
m = load_model(CKPT, CFG, dev).eval()
ALPHAS = [0.0, 0.25, 0.5, 1.0, 1.5]
rows = []
for s in sorted(os.listdir(os.path.join(D, 'visible_Enhance'))):
    n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
    a0, tm = n // 2 - 4, n // 2
    v0, i0 = ld(s, 'vis', a0, n), ld(s, 'ir', a0, n)
    v1, i1 = ld(s, 'vis', a0 + 8, n), ld(s, 'ir', a0 + 8, n)
    gtv, gti = ld(s, 'vis', tm, n), ld(s, 'ir', tm, n)
    gt = torch.max(luma(gtv), luma(gti))
    with torch.inference_mode():
        out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=torch.tensor([0.5], device=dev))
        f = m.tri.bfec._last
        mv, mi = m.tri.bfec._last_motion['vis'], m.tri.bfec._last_motion['ir']
        e_vis = F.interpolate(f['e_vis'], size=out.shape[-2:], mode='bilinear', align_corners=False)
        e_ir = F.interpolate(f['e_ir'], size=out.shape[-2:], mode='bilinear', align_corners=False)
        mv = mv / (mv.amax() + 1e-6); mi = mi / (mi.amax() + 1e-6)
        focus_vis = (1 - e_vis) * mi * e_ir           # my flow dead, other moves
        focus_ir = (1 - e_ir) * mv * e_vis
        ol = luma(out).clamp(0, 1)
        err2 = (ol - gt) ** 2
        res = {}
        for tag, foc in (('vis<-ir', focus_vis), ('ir<-vis', focus_ir)):
            thr = torch.quantile(foc.flatten().float(), 0.90)
            R = (foc >= thr).float()
            conc = float((err2 * R).sum() / (err2.sum() + 1e-9))
            # structure the output keeps vs what the truth has, inside R
            g_out = (hp(ol, 3).abs() * R).sum() / (R.sum() + 1e-6)
            g_gt = (hp(gt, 3).abs() * R).sum() / (R.sum() + 1e-6)
            best = (0.0, -9e9)
            for src, nm in ((gti, 'ir'), (gtv, 'vis')):
                for al in ALPHAS:
                    if al == 0:
                        cand = ol
                    else:
                        cand = (ol + al * R * hp(luma(src), 9)).clamp(0, 1)
                    d = psnr(cand, gt) - psnr(ol, gt)
                    if d > best[1]:
                        best = (al, d, nm)
            res[tag] = (conc, float(g_out / (g_gt + 1e-8)), best)
        rows.append((s, res))
    del out

print('%-11s %22s %26s' % ('scene', 'vis<-ir: conc  struct', 'best oracle (alpha, dB, src)'))
for s, r in rows[:6]:
    for tag in ('vis<-ir', 'ir<-vis'):
        c, sr, (al, d, nm) = r[tag]
        print('%-11s %-8s %6.1f%% %6.2f   alpha %.2f  %+.3f dB  from %s'
              % (s, tag, 100 * c, sr, al, d, nm))

agg = {t: np.mean([[r[t][0], r[t][1], r[t][2][1]] for _, r in rows], axis=0)
       for t in ('vis<-ir', 'ir<-vis')}
print()
for t, v in agg.items():
    print('%-8s  error share in R %.1f%%   structure kept %.2f   best oracle %+.3f dB'
          % (t, 100 * v[0], v[1], v[2]))
nn = np.mean([r['vis<-ir'][2][1] > 0 for _, r in rows]) * 100
print('clips where injecting detail in R helps: %.0f%%' % nn)
