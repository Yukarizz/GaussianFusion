"""Can the residual head learn under full-training conditions?

Alone (head-only, one crop, 60 steps) it learned a 2.85 px correction and cut
warp error 19%. Under the real run it moved from 0.75 px to 0.80 px in 8 epochs.
Two candidate explanations:
  A) the photometric loss pushes back and cancels the L_flow gradient
  B) it is simply an optimisation-speed problem (lr too low / too few steps)

Run A replicates the real setting; run B trains only the head at a higher lr.
Both log loss_flow and |res| so we can tell which it is.
"""
import sys, torch, yaml, types, time
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from torchvision import transforms
import train as T
import models

T.wandb = types.SimpleNamespace(log=lambda *a, **k: None)
dev = "cuda"

CFG = "configs/train/train-m3svd-flow.yaml"
cfg = yaml.safe_load(open(CFG))
cfg['num_workers'] = 2
cfg['batch_size'] = 4      # the real run overrides this on the CLI; bs8 OOMs on one card


def build():
    m = models.make(cfg["model"]).to(dev)
    ck = torch.load("save/run_tc_v1/epoch_20.pth", map_location="cpu")
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    return m


def crit_of():
    return T.FusionLoss(
        lambda_int=cfg['lambda_int'], lambda_color=cfg['lambda_color'],
        lambda_grad=cfg['lambda_grad'], lambda_temporal=cfg.get('lambda_temporal', 0),
        lambda_aux_vis=cfg['lambda_aux_vis'], lambda_aux_ir=cfg['lambda_aux_ir'],
        lambda_aow=cfg.get('lambda_aow', 0), lambda_tc=cfg.get('lambda_tc', 0),
        lambda_cov=cfg.get('lambda_cov', 0), lambda_flow=cfg.get('lambda_flow', 0),
        edge_gamma=cfg.get('edge_gamma', 1.0))


to_t = transforms.ToTensor()
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")


def val_seg(m, v, L):
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    a, g = ld(f[L]), ld(f[L + 4])
    ia = ld(IR / v / f[L].name)
    ib = ld(IR / v / f[L + 8].name)
    with torch.inference_mode():
        m.arm_flow_selfsup()
        m(a, ia, ld(f[L + 8]), ib, scale=(1.0, 1.0), tau=torch.tensor([0.5], device=dev))
        m.compute_flow_selfsup(g)
        st = m._temporal_stats
        return st.get('flow_err_base'), st.get('flow_err_res'), st.get('flow_res_abs_mean')


def run(tag, head_only, lr, steps, log_every=30):
    m = build()
    if head_only:
        for n, p in m.named_parameters():
            p.requires_grad = ('flow_residual_head' in n)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    crit = crit_of()
    loader = T.make_data_loader(cfg, 'train')
    it = iter(loader)
    m.train()
    print("\n===== %s (head_only=%s lr=%.0e steps=%d) =====" % (tag, head_only, lr, steps))
    print("%6s %10s %10s %8s | %8s %8s %7s" %
          ("step", "loss_tot", "loss_flow", "|res|", "e_base", "e_res", "gain"))
    t0 = time.time()
    for s in range(1, steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        to = lambda k: batch[k].to(dev)
        vis_0, ir_0, vis_N, ir_N = to('vis_anchor0'), to('ir_anchor0'), to('vis_anchor1'), to('ir_anchor1')
        vis_gt, ir_gt = to('vis_gt'), to('ir_gt')
        tau, scale, tau2 = to('tau'), to('scale'), to('tau2')
        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=True):
            m.arm_flow_selfsup()
            fused = m(vis_0, ir_0, vis_N, ir_N, scale=scale, tau=tau)
            aux = m.get_aux_outputs()
            fused2 = m(vis_0, ir_0, vis_N, ir_N, scale=scale, tau=tau2)
            fl = m.compute_flow_selfsup(vis_gt)
            loss, d = crit(fused, vis_gt, ir_gt, temporal_loss=m.get_temporal_regularization(),
                           aux_outputs=aux, aow_loss=m.get_aow_regularization(),
                           cov_loss=None, flow_loss=fl, fused2=fused2,
                           vis_gt2=to('vis_gt2'), ir_gt2=to('ir_gt2'))
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if s % log_every == 0 or s == 1:
            m.eval()
            eb, er, ra = val_seg(m, "1207_1712", 450)
            m.train()
            print("%6d %10.4f %10.4f %8.3f | %8.4f %8.4f %+7.4f" %
                  (s, d['loss_total'], d['loss_flow'], ra, eb, er, er - eb))
    print("  (%.1f s)" % (time.time() - t0))
    del m, opt
    torch.cuda.empty_cache()


run("A: full model, real setting", head_only=False, lr=5e-5, steps=150)
run("B: head only, higher lr", head_only=True, lr=2e-4, steps=150)
