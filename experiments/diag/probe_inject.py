"""Probe the warped-pixel injection, alone and with the motion-weighted grad.

The motion-weighted gradient term was the first change to improve sharpness,
ghost% and ->GT at once (control: sharp 0.647 / ghost 46.8 / ->GT 18.561;
lambda=6: 0.699 / 44.8 / 18.902). This tests whether handing the network the
geometrically warped pixels as well pushes further, and whether the two stack.
"""
import sys, argparse, torch, yaml, numpy as np, kornia, time
sys.path.insert(0, ".")
import types
from pathlib import Path
from PIL import Image
from torchvision import transforms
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


def build(warp_inject):
    cfg = yaml.safe_load(open(CFG))
    cfg['num_workers'] = 2
    cfg['batch_size'] = 4
    cfg['model']['args']['warp_inject'] = warp_inject
    m = models.make(cfg["model"]).to(dev)
    ck = torch.load("save/run_flow_v1/epoch_8.pth", map_location="cpu")
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    inc = m.load_state_dict(sd, strict=False)
    return m, cfg, inc


def evaluate(m):
    m.eval()
    tau = torch.tensor([0.5], device=dev)
    out = {"sharp_m": [], "sharp_s": [], "ghost": [], "gt": [], "tgt": []}
    for v, L in SEGS:
        f = sorted((VR / v).glob("*.png"))
        ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
        a, b, g = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
        ia, ib, ig = ld(IR / v / f[L].name), ld(IR / v / f[L + 8].name), ld(IR / v / f[L + 4].name)
        blend = (0.5 * a + 0.5 * b).clamp(0, 1)
        vy, iy = kornia.color.rgb_to_ycbcr(g), kornia.color.rgb_to_ycbcr(ig)
        TT = kornia.color.ycbcr_to_rgb(
            torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)
        dd = (g - blend).abs().mean(dim=1, keepdim=True)
        mot = dd > torch.quantile(dd.flatten(), 0.95)
        sta = dd < torch.quantile(dd.flatten(), 0.50)
        with torch.inference_mode():
            o = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
        eg = (o - g).abs().mean(dim=1, keepdim=True)
        eb = (o - blend).abs().mean(dim=1, keepdim=True)
        out["ghost"].append((eb < eg)[mot].float().mean().item() * 100)
        mm = mot[:, :, :-1, :-1].expand_as(gmap(o))
        ss = sta[:, :, :-1, :-1].expand_as(gmap(o))
        out["sharp_m"].append(gmap(o)[mm].mean().item() / max(gmap(TT)[mm].mean().item(), 1e-8))
        out["sharp_s"].append(gmap(o)[ss].mean().item() / max(gmap(TT)[ss].mean().item(), 1e-8))
        out["gt"].append((-10 * torch.log10(((o - g) ** 2).mean())).item())
        out["tgt"].append((-10 * torch.log10(((o - TT) ** 2).mean())).item())
    m.train()
    return {k: float(np.mean(v)) for k, v in out.items()}


def run(inject, lam, steps, lr):
    m, cfg, inc = build(inject)
    crit = T.FusionLoss(
        lambda_int=cfg['lambda_int'], lambda_color=cfg['lambda_color'],
        lambda_grad=cfg['lambda_grad'], lambda_temporal=cfg.get('lambda_temporal', 0),
        lambda_aux_vis=cfg['lambda_aux_vis'], lambda_aux_ir=cfg['lambda_aux_ir'],
        lambda_aow=cfg.get('lambda_aow', 0), lambda_tc=cfg.get('lambda_tc', 0),
        lambda_cov=cfg.get('lambda_cov', 0), lambda_flow=cfg.get('lambda_flow', 0),
        edge_gamma=cfg.get('edge_gamma', 1.0))
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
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
                with torch.no_grad():
                    mo = (vis_gt - 0.5 * (vis_0 + vis_N)).abs().mean(dim=1, keepdim=True)
                    mo = mo / (mo.mean() + 1e-6)
                gw = 1.0 + 2.0 * mo.clamp(0, 4)
                loss = loss + lam * ((gmap(fused) - gmap(vis_gt)).abs()
                                     * gw[..., :-1, :-1]).mean()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    after = evaluate(m)
    inj = getattr(m, '_warp_inject_abs', 0.0)
    print("inject=%-5s lam_wgrad=%-4s | sharp_mot %.3f->%.3f  sharp_sta %.3f->%.3f  "
          "ghost %.1f->%.1f  ->GT %.3f->%.3f  ->tgt %.3f->%.3f  |inj|=%.4f  (%.0fs)" %
          (inject, lam, before["sharp_m"], after["sharp_m"], before["sharp_s"], after["sharp_s"],
           before["ghost"], after["ghost"], before["gt"], after["gt"],
           before["tgt"], after["tgt"], inj, time.time() - t0))
    del m, opt, crit
    torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=400)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--runs', default='F0,T0,T4')
    a = ap.parse_args()
    for spec in a.runs.split(','):
        inject = (spec[0] == 'T')
        run(inject, float(spec[1:]), a.steps, a.lr)
