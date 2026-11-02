"""One forward+backward on synthetic data, to catch wiring errors before a 90-minute run.

Checks that the IFNet path actually reaches the output and that gradients reach
its parameters -- if `ifnet_out` silently fell back to the Gaussian branch, the
loss would still be finite and the run would look healthy while training nothing.
"""
import sys
import torch
import yaml

sys.path.insert(0, '.')
import models

cfg = yaml.safe_load(open('configs/train/train-m3svd-ifnet.yaml'))
m = models.make(cfg['model']).cuda()
m.train()

dev = 'cuda'
x = [torch.rand(1, 3, 224, 224, device=dev) for _ in range(4)]
tau = torch.tensor([0.5], device=dev)
out = m(x[0], x[1], x[2], x[3], scale=(1.0, 1.0), tau=tau)
out = out[0] if isinstance(out, tuple) else out
print('output', tuple(out.shape), 'range', float(out.min()), float(out.max()))

stats = getattr(m, '_temporal_stats', {})
print('ifnet_out flag :', 'ifnet_out' in stats)
print('mask mean/std  : %.3f / %.3f' % (stats.get('ifnet_mask_mean', -1),
                                        stats.get('ifnet_mask_std', -1)))
print('flow abs mean  : %.2f px' % stats.get('ifnet_flow_abs', -1))
assert 'ifnet_out' in stats, 'IFNet output path did not fire'

out.mean().backward()
g = [p.grad for p in m.ifnet.parameters() if p.grad is not None]
nonz = [float(p.abs().mean()) for p in g]
print('ifnet grads    : %d/%d tensors, mean |g| = %.3e'
      % (len(g), sum(1 for _ in m.ifnet.parameters()), sum(nonz) / max(len(nonz), 1)))
assert g, 'no gradient reached the IFNet'
print('SMOKE OK')
