"""Fine-tune the frozen flow network against the intermediate frame.

Everything loss-side has given marginal returns, and the numbers say why: the
CGM displaces content by tau*flow_01, and that linear extrapolation is worth
|err| 0.1628 where the flow net given the true middle frame reaches 0.1133.
The gap is flow quality, not fusion or rendering.

This supervises exactly the quantity the CGM consumes:

    L_fn = |warp(V0, -tau*F01) - GT| + |warp(VN, -(1-tau)*F10) - GT|

which pushes the flow net toward a field whose tau-scaling lands on the middle
frame. Control run keeps SpyNet frozen (current behaviour).
"""
import sys, argparse, torch, yaml, numpy as np, time
sys.path.insert(0, ".")
import types
from pathlib import Path
from PIL import Image
from torchvision import transforms
from warp_utils import flow_warp
import train as T
import models

T.wandb = types.SimpleNamespace(log=lambda *a, **k: None)
dev = "cuda"
to_t = transforms.ToTensor()
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
CFG = "configs/train/train-m3svd-flow.yaml"


def gmap(x):
    gy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs()
    gx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs()
    return 0.5 * (gy[..., :-1] + gx[..., :-1, :])


def build():
    cfg = yaml.safe_load(open(CFG))
    cfg['num_workers'] = 2
    cfg['batch_size'] = 4
    m = models.make(cfg["model"]).to(dev)
    ck = torch.load("save/run_flow_v1/epoch_8.pth", map_location="cpu")
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    return m, cfg


def evaluate(m):
    m.eval()
    tau = torch.tensor([0.5], device=dev)
    out = {"ghost": [], "sharp": [], "gt": [], "werr": []}
    for v, L in SEGS:
        f = sorted((VR / v).glob("*.png"))
        ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
        a, b, g = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
        ia, ib = ld(IR / v / f[L].name), ld(IR / v / f[L + 8].name)
        blend = (0.5 * a + 0.5 * b).clamp(0, 1)
        dd = (g - blend).abs().mean(dim=1, keepdim=True)
        mk = dd > torch.quantile(dd.flatten(), 0.95)
        with torch.inference_mode():
            o = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
            f01 = m.spynet(a, b)
            w = flow_warp(a, -0.5 * f01)
        eg = (o - g).abs().mean(dim=1, keepdim=True)
        eb = (o - blend).abs().mean(dim=1, keepdim=True)
        out["ghost"].append((eb < eg)[mk].float().mean().item() * 100)
        msk = mk[:, :, :-1, :-1].expand_as(gmap(o))
        out["sharp"].append(gmap(o)[msk].mean().item() / max(gmap(g)[msk].mean().item(), 1e-8))
        out["gt"].append((-10 * torch.log10(((o - g) ** 2).mean())).item())
        out["werr"].append((w - g).abs().mean(dim=1, keepdim=True)[mk].mean().item())
    m.train()
    return {k: float(np.mean(v)) for k, v in out.items()}


def run(lam, steps, lr, lr_spy):
    m, cfg = build()
    for n, p in m.named_parameters():
        p.requires_grad = True
    spy = [p for n, p in m.named_parameters() if 'spynet' in n.lower()]
    for p in spy:
        p.requires_grad = (lam > 0)
    rest = [p for p in m.parameters() if p.requires_grad and not any(p is q for q in spy)]
    groups = [{'params': rest, 'lr': lr}]
    if lam > 0:
        groups.append({'params': spy, 'lr': lr_spy})
    opt = torch.optim.Adam(groups, lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    crit = T.FusionLoss(
        lambda_int=cfg['lambda_int'], lambda_color=cfg['lambda_color'],
        lambda_grad=cfg['lambda_grad'], lambda_temporal=cfg.get('lambda_temporal', 0),
        lambda_aux_vis=cfg['lambda_aux_vis'], lambda_aux_ir=cfg['lambda_aux_ir'],
        lambda_aow=cfg.get('lambda_aow', 0), lambda_tc=cfg.get('lambda_tc', 0),
        lambda_cov=cfg.get('lambda_cov', 0), lambda_flow=cfg.get('lambda_flow', 0),
        edge_gamma=cfg.get('edge_gamma', 1.0))
    loader = T.make_data_loader(cfg, 'train')
    it = iter(loader)
    m.train()
    before = evaluate(m)
    t0 = time.time()
    for s in range(steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        to = lambda k: batch[k].to(dev)
        vis_0, ir_0, vis_N, ir_N = to('vis_anchor0'), to('ir_anchor0'), to('vis_anchor1'), to('ir_anchor1')
        vis_gt, ir_gt = to('vis_gt'), to('ir_gt')
        tau_, scale, tau2 = to('tau'), to('scale'), to('tau2')
        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=True):
            m.arm_flow_selfsup()
            fused = m(vis_0, ir_0, vis_N, ir_N, scale=scale, tau=tau_)
            aux = m.get_aux_outputs()
            fused2 = m(vis_0, ir_0, vis_N, ir_N, scale=scale, tau=tau2)
            fl = m.compute_flow_selfsup(vis_gt)
            loss, d = crit(fused, vis_gt, ir_gt,
                           temporal_loss=m.get_temporal_regularization(),
                           aux_outputs=aux, aow_loss=m.get_aow_regularization(),
                           cov_loss=None, flow_loss=fl, fused2=fused2,
                           vis_gt2=to('vis_gt2'), ir_gt2=to('ir_gt2'))
            if lam > 0:
                t = tau_.view(-1, 1, 1, 1).to(vis_0.dtype)
                f01 = m.spynet(vis_0, vis_N)
                f10 = m.spynet(vis_N, vis_0)
                lfn = (flow_warp(vis_0, -t * f01) - vis_gt).abs().mean() \
                    + (flow_warp(vis_N, -(1.0 - t) * f10) - vis_gt).abs().mean()
                loss = loss + lam * lfn
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    after = evaluate(m)
    print("lam_fn=%-4s steps=%-4d | ghost %.1f->%.1f  sharp %.3f->%.3f  "
          "->GT %.3f->%.3f  warp_err %.4f->%.4f  (%.0fs)" %
          (lam, steps, before["ghost"], after["ghost"], before["sharp"], after["sharp"],
           before["gt"], after["gt"], before["werr"], after["werr"], time.time() - t0))
    del m, opt, crit
    torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=500)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--lr_spy', type=float, default=1e-5)
    ap.add_argument('--lams', default='0,4')
    a = ap.parse_args()
    for lam in [float(x) for x in a.lams.split(',')]:
        run(lam, a.steps, a.lr, a.lr_spy)
