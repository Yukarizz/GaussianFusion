"""Can ar_head fit the closed-form target at all? (capacity test, no training run)

run_ar_v1 collapsed to alpha=0.5 because the head moved only 0.07 of logit in
3633 steps (Adam ~ lr/step, lr=2e-5). Before spending 20 minutes on a 3-GPU
run with head_lr=1.5e-3, this script answers the orthogonal question:

    with enough optimisation, can this head predict a* from its 6 input
    channels?  i.e. is the failure "starved" or "no signal in the features"?

Method: cache (x = ar_head input, a*, c0, c1, Ty) from real test frames, then
fit a copy of the head directly on that cache with a strong lr. If a_err drops
from ~0.41 to near the noise floor, the features carry the information and the
real fix is the learning rate. If it stays high, the inputs are insufficient
and the feature set must change (e.g. add occlusion / FB-consistency cues).
"""
import sys, argparse, torch, yaml
sys.path.insert(0, ".")
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models
from warp_utils import flow_warp

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='save/run_ar_v1/epoch_3.pth')
ap.add_argument('--config', default='configs/train/train-m3svd-ar.yaml')
ap.add_argument('--crop', default='320,256')
ap.add_argument('--steps', type=int, default=600)
ap.add_argument('--fit_lr', type=float, default=4e-3)
ap.add_argument('--gpu', default='0')
args = ap.parse_args()

dev = 'cuda'
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
OFFS = [0, 12, 24]          # three different moments per clip
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")
CH, CW = [int(x) for x in args.crop.split(',')]

cfg = yaml.safe_load(open(args.config))
m = models.make(cfg['model']).to(dev)
d = torch.load(args.model, map_location='cpu')
sd = d['model'] if isinstance(d, dict) and 'model' in d else d
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False)
m.eval()

CAP = {}
_orig = m.ar_head


class _Cap(nn.Module):
    def forward(self, x):
        CAP['x'] = x
        return _orig(x)


m.ar_head = _Cap()


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


tau_t = torch.tensor([0.5], device=dev)
XS, AS, CS = [], [], []
for v, L0 in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB"))
    for off in OFFS:
        L = min(L0 + off, len(f) - 9)
        A = ld(f[L]); B = ld(f[L + 8]); G = ld(f[L + 4])
        IA = ld(IR / v / f[L].name); IB = ld(IR / v / f[L + 8].name)
        IG = ld(IR / v / f[L + 4].name)

        mo = (G - 0.5 * (A + B)).abs().mean(dim=0, keepdim=True)
        sm = F.conv2d(mo[None], torch.ones(1, 1, CH // 8, CW // 8))
        idx = sm.flatten().argmax().item()
        cy, cx = divmod(idx, sm.shape[-1])
        y0 = int(min(max(cy * 8 - CH // 2, 0), mo.shape[-2] - CH))
        x0 = int(min(max(cx * 8 - CW // 2, 0), mo.shape[-1] - CW))
        sl = (slice(None), slice(y0, y0 + CH), slice(x0, x0 + CW))

        Ac = A[sl][None].to(dev); Bc = B[sl][None].to(dev); Gc = G[sl][None].to(dev)
        IAc = IA[sl][None].to(dev); IBc = IB[sl][None].to(dev); IGc = IG[sl][None].to(dev)

        with torch.inference_mode():
            m(Ac, IAc, Bc, IBc, scale=(1.0, 1.0), tau=tau_t)
            f01 = m.spynet(Ac, Bc); f10 = m.spynet(Bc, Ac)
            W0 = flow_warp(Ac, -0.5 * f01); WN = flow_warp(Bc, -0.5 * f10)
            I0 = flow_warp(IAc, -0.5 * f01); IN = flow_warp(IBc, -0.5 * f10)
        c0 = torch.max(luma(W0), I0[:, 0:1])
        c1 = torch.max(luma(WN), IN[:, 0:1])
        Ty = torch.max(luma(Gc), IGc[:, 0:1])
        dc = c1 - c0
        a_star = (((Ty - c0) * dc) / (dc * dc + 1e-4)).clamp(0, 1)

        XS.append(CAP['x'].detach().float())
        AS.append(a_star)
        CS.append((c0, c1, Ty))
        print(f'{v}+{off}: a*_mid={((a_star > 0.4) & (a_star < 0.6)).float().mean() * 100:.0f}%'
              f' a*_ext={((a_star < 0.1) | (a_star > 0.9)).float().mean() * 100:.0f}%')

X = torch.cat(XS); As = torch.cat(AS)

# motion mask + weight, same rule as the training loss
DC = torch.cat([(c1 - c0) for c0, c1, _ in CS])
W = (torch.relu(DC.abs() - 0.02) / (torch.relu(DC.abs() - 0.02).mean() + 1e-6)).clamp(0, 4)


def evaluate(head, tag):
    with torch.no_grad():
        a = torch.sigmoid(head(X))
        err = ((a - As).abs() * W).mean().item()
        rawerr = (a - As).abs().mean().item()
        emix, eavg = [], []
        off = 0
        for (c0, c1, Ty) in CS:
            n = c0.shape[0] * 0 + 1
            aa = a[off:off + 1]
            mix = aa * c1 + (1 - aa) * c0
            emix.append((mix - Ty).abs().mean().item())
            eavg.append((0.5 * (c0 + c1) - Ty).abs().mean().item())
            off += 1
        print(f'{tag:12s} a_err(w)={err:.4f} a_err={rawerr:.4f} '
              f'a_mean={a.mean().item():.3f} a_std={a.std().item():.3f} '
              f'ext={((a < 0.1) | (a > 0.9)).float().mean() * 100:5.1f}% | '
              f'e_mix={sum(emix) / len(emix):.4f} e_avg={sum(eavg) / len(eavg):.4f} '
              f'({(sum(emix) / sum(eavg) - 1) * 100:+.1f}%)')
    return sum(emix) / len(emix)


print('\n--- before fitting (as trained) ---')
evaluate(_orig, 'trained')

print('\n--- direct fit on the cached features ---')
head = _orig
opt = torch.optim.Adam(head.parameters(), lr=args.fit_lr)
for i in range(args.steps):
    a = torch.sigmoid(head(X))
    loss = ((a - As).abs() * W).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if (i + 1) % 150 == 0:
        print(f'  step {i + 1:4d}  loss={loss.item():.4f}')
evaluate(head, 'fitted')
print('\nIf a_err collapses and e_mix drops well below e_avg, the features DO carry'
      '\nthe information -> the only bug was the learning rate (head_lr).')
