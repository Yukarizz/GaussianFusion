"""Which parameters receive no gradient in the fused-flow + endpoints graph?

A dummy loss over the output and the two aux decoders is enough: any parameter
that participates in the forward path gets a gradient, so the list of
`p.grad is None` is exactly the set DDP complains about.
"""
import sys

sys.path.insert(0, '.')

import torch
import torchvision.transforms as T
import yaml
from PIL import Image

import models
from eval_tau import path as dpath

for CFG in ['configs/train/train-m3svd-tri-hyp035-e30-fusedflow.yaml',
            'configs/train/train-m3svd-tri-hyp035-e30-fusedflow-res.yaml']:
    to_t = T.ToTensor()
    S, TM, G = '1230_1154', 334, 8
    a0, a1 = TM - G // 2, TM + G // 2

    def tp(mod, i):
        sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
        return to_t(Image.open(dpath(S, mod, i)).convert('RGB')).unsqueeze(0).cuda()

    cfg = yaml.safe_load(open(CFG))
    m = models.make(cfg['model']).cuda().train()
    v0, i0, v1, i1 = tp('vis', a0), tp('ir', a0), tp('vis', a1), tp('ir', a1)
    m.arm_flow_selfsup()
    with torch.amp.autocast('cuda', enabled=True):
        out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
        aux = m.get_aux_outputs()
        loss = out.float().mean()
        for k in ('vis_tau', 'ir_tau'):
            if k in aux:
                loss = loss + aux[k].float().mean() * 0.5
    loss.backward()
    none = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    zero = [n for n, p in m.named_parameters()
            if p.requires_grad and p.grad is not None and p.grad.abs().sum() == 0]
    print('==', CFG.split('/')[-1], '| apply', m.flow_res_apply)
    print('   no-grad params:', len(none), none[:8])
    print('   zero-grad params:', len(zero), zero[:8])
    del m
    torch.cuda.empty_cache()
