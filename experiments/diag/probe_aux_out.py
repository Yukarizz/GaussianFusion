"""The model already contains a regression head -- use it instead of the average.

``forward`` computes ``feat_fused_tau`` (the temporally attended feature) and then
renders Gaussians from it, finally returning ``base + res`` where ``base`` is a
weighted average of the two warped anchors. An average can never be sharp in the
2-anchor case: wherever the two anchors disagree the mean is a translucent blend.

But the same feature is already decoded into the intermediate frames by
``aux_vis_decoder`` / ``aux_ir_decoder``, supervised directly against the real
middle frames. That is regression, not averaging. This probe asks the obvious
question: what do those decoders actually produce, and how does the fused
version compare with the current output and with an off-the-shelf VFI?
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
OUT = Path('save/vis_aux')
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
m.compute_aux = True
LP = lpips_lib.LPIPS(net='alex').to(dev).eval()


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
print('=== aux decoders vs the rendered output (gap 8) ===')
print('%-11s %-28s %-28s' % ('clip', 'output vs T', 'aux fusion vs T'))
for video, L in SEGS:
    a, b, ia, ib, g, ig = load_pair(video, L)
    with torch.inference_mode():
        o = m(a, ia, b, ib, scale=(1.0, 1.0),
              tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
        av = m._aux_outputs.get('vis_tau')
        ai = m._aux_outputs.get('ir_tau')
        T = ftgt(g, ig)
        cand = {'output': o}
        if av is not None:
            av = av.clamp(0, 1)
            ai_ = ai.clamp(0, 1) if ai is not None else None
            cand['aux_vis'] = av
            if ai_ is not None:
                cand['aux_fuse'] = ftgt(av, ai_)
                cand['aux_vis_irgt'] = ftgt(av, ig)
        cand['blend'] = ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)
    for k, v in cand.items():
        res.setdefault(k, []).append((psnr(v, T),
                                      float(LP(v * 2 - 1, T * 2 - 1).item())))
    print('%-11s ' % video + '  '.join(
        '%s %.2f/%.4f' % (k, res[k][-1][0], res[k][-1][1]) for k in cand), flush=True)

print()
print('%-16s %9s %9s' % ('candidate', '->T dB', 'LPIPS'))
for k, v in sorted(res.items(), key=lambda kv: -np.mean([x[0] for x in kv[1]])):
    print('%-16s %9.3f %9.4f' % (k, np.mean([x[0] for x in v]),
                                 np.mean([x[1] for x in v])))

# ---------------------------------------------------------------- visuals
print()
for video, L in SEGS[:2]:
    a, b, ia, ib, g, ig = load_pair(video, L)
    with torch.inference_mode():
        o = m(a, ia, b, ib, scale=(1.0, 1.0),
              tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
        av = m._aux_outputs.get('vis_tau').clamp(0, 1)
        ai = m._aux_outputs.get('ir_tau').clamp(0, 1)
        T = ftgt(g, ig)
        vm = rife(a, b)
        cells = [('GT', g), ('T', T), ('output', o), ('aux_vis', av),
                 ('aux_fuse', ftgt(av, ai)), ('vis_rife', vm)]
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
    print('%-11s %s' % (video, ' | '.join(n for n, _ in cells)))
print('done ->', OUT)
