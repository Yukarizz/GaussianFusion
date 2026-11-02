"""Smoke test for the full-res mask refine head.

Checks, in order:
  1. zero-init => m is exactly 0.5 everywhere => output is bit-identical to the
     constant-0.5 blend (i.e. warm start from fres_v1 does not perturb it);
  2. gradients actually reach mask_refine (a head with no grad is a dead head);
  3. peak memory at the training batch size, so we learn about OOM here and not
     at step 245.
"""
import sys, torch, yaml
sys.path.insert(0, '.')
import models
from pathlib import Path
from PIL import Image
from torchvision import transforms

dev = 'cuda'
to_t = transforms.ToTensor()
VR = Path('data/M3SVD/test/visible_Enhance/1207_1712')
IR = Path('data/M3SVD/test/infrared_Enhance/1207_1712')
cfg = yaml.safe_load(open(sys.argv[1]))

m = models.make(cfg['model']).to(dev)
sd = torch.load(sys.argv[2], map_location='cpu')
sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
missing, unexpected = m.load_state_dict(sd, strict=False)
print('missing :', [k for k in missing if 'mask' in k][:6], '...' if len(missing) > 6 else '')
print('unexpect:', [k for k in unexpected][:6])

LD = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
f = sorted(VR.glob('*.png'))
L = 450
a, b, g = LD(f[L]), LD(f[L + 8]), LD(f[L + 4])
ia, ib = LD(IR / f[L].name), LD(IR / f[L + 8].name)

m.eval()
with torch.inference_mode():
    m.arm_warp_pair()
    o = m(a, ia, b, ib, scale=(1.0, 1.0), tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
    mm = m.get_mask_map()
    c0, c1 = m.get_warp_pair()

print('mask  : mean %.6f std %.3e min %.6f max %.6f'
      % (mm.mean(), mm.std(), mm.min(), mm.max()))
half = 0.5 * (c0 + c1)
print('vs constant-0.5 blend: max|diff| = %.3e' % (o - half).abs().max().item())

# gradient reachability on the refine head
m.train()
m.zero_grad(set_to_none=True)
o2 = m(a, ia, b, ib, scale=(1.0, 1.0), tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
o2.mean().backward()
for name in ('mask_head.0.weight', 'mask_head.4.weight', 'mask_refine.0.weight', 'mask_refine.2.weight'):
    p_ = dict(m.named_parameters()).get(name)
    if p_ is None:
        print('  %-22s MISSING' % name); continue
    g_ = p_.grad
    print('  %-22s grad %s' % (name, 'None' if g_ is None else '%.3e (norm)' % g_.norm().item()))

# memory at the real training shape
m.zero_grad(set_to_none=True)
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
bs = int(sys.argv[3]) if len(sys.argv) > 3 else 1
A = a.repeat(bs, 1, 1, 1); IA = ia.repeat(bs, 1, 1, 1)
B = b.repeat(bs, 1, 1, 1); IB = ib.repeat(bs, 1, 1, 1)
o3 = m(A, IA, B, IB, scale=(1.0, 1.0), tau=torch.tensor([0.5] * bs, device=dev))
o3.mean().backward()
print('peak mem (bs=%d, fwd+bwd): %.2f GiB' % (bs, torch.cuda.max_memory_allocated() / 2**30))
