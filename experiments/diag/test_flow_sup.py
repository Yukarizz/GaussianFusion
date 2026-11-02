"""Does the new flow self-supervision actually train the residual head?

Loads the tc checkpoint, freezes everything except ResidualFlowHead, optimises
only that head on the new loss, and reports the endpoint->middle warp error
against GT before/after. Runs on a 288x288 crop around the strongest motion so
it fits in the ~2.9 GB left on this shared box.

If the mechanism works, the "with res" error must drop below "base" in a few
dozen steps; before training it is slightly ABOVE base, i.e. the head as
inherited from the photometric loss is actively hurting the warp.
"""
import sys, time
sys.path.insert(0, ".")
import torch, yaml
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models

dev = "cuda"
CROP = 288
cfg = yaml.safe_load(open("configs/train/train-m3svd-flow.yaml"))
m = models.make(cfg["model"]).to(dev)
ck = torch.load("save/run_tc_v1/epoch_20.pth", map_location="cpu")
sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
inc = m.load_state_dict(sd, strict=False)
print("missing:", inc.missing_keys, "| unexpected:", len(inc.unexpected_keys))
head = m.flow_residual_head
print("head last-layer |W| = %.6f  |b| = %.6f  total |W| = %.4f"
      % (head.net[-1].weight.data.norm(), head.net[-1].bias.data.norm(),
         sum(p.data.norm() ** 2 for p in head.parameters()).sqrt()))

for p in m.parameters():
    p.requires_grad_(False)
for p in head.parameters():
    p.requires_grad_(True)
opt = torch.optim.Adam(head.parameters(), lr=2e-3)

to_t = transforms.ToTensor()
vr = Path("data/M3SVD/test/visible_Enhance")
irr = Path("data/M3SVD/test/infrared_Enhance")
SEGS = [("1207_1712", 449), ("0115_1834", 224), ("0114_1551", 380),
        ("0114_1609", 814), ("0112_1732", 212)]
samples = []
for v, L in SEGS:
    f = sorted((vr / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    a, ia = ld(f[L]), ld(irr / v / f[L].name)
    b, ib = ld(f[L + 8]), ld(irr / v / f[L + 8].name)
    g = ld(f[L + 4])
    # crop window centred on the strongest deviation from a plain blend
    d = (g - 0.5 * (a + b)).abs().mean(dim=1)[0]
    k = max(1, int(d.numel() * 0.002))
    idx = torch.topk(d.flatten(), k).indices
    W = d.shape[1]
    cy, cx = int((idx // W).float().mean()), int((idx % W).float().mean())
    y0 = max(0, min(d.shape[0] - CROP, cy - CROP // 2))
    x0 = max(0, min(W - CROP, cx - CROP // 2))
    sl = lambda t: t[:, :, y0:y0 + CROP, x0:x0 + CROP]
    samples.append((v, sl(a), sl(ia), sl(b), sl(ib), sl(g)))

m.eval()
tau = torch.tensor([0.5], device=dev)


def run_epoch(grad):
    tot = {}
    for v, a, ia, b, ib, g in samples:
        with torch.set_grad_enabled(grad):
            m.arm_flow_selfsup()
            m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
            loss = m.compute_flow_selfsup(g)
        st = m._temporal_stats
        for k, val in (("base", st["flow_err_base"]), ("res", st["flow_err_res"]),
                       ("loss", loss.item()), ("resabs", st["flow_res_abs_mean"])):
            tot.setdefault(k, []).append(val)
        if grad:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return {k: sum(v) / len(v) for k, v in tot.items()}


def show(tag, e):
    print("%-5s loss %.5f | warp err base %.4f -> with res %.4f (%+.4f) | res|abs| %.2f px"
          % (tag, e["loss"], e["base"], e["res"], e["res"] - e["base"], e["resabs"]))


print("\n--- before (head as inherited from run_tc_v1) ---")
with torch.no_grad():
    e0 = run_epoch(False)
show("eval", e0)

print("\n--- training only the head ---")
t0 = time.time()
for it in range(12):
    e = run_epoch(True)
    if it % 3 == 0 or it == 11:
        show("it%d" % it, e)
print("elapsed %.1fs" % (time.time() - t0))

print("\n--- after ---")
with torch.no_grad():
    e1 = run_epoch(False)
show("eval", e1)
print("\nwarp err with res: %.4f -> %.4f (%+.1f%%)"
      % (e0["res"], e1["res"], 100.0 * (e1["res"] / e0["res"] - 1.0)))
print("vs base %.4f: %+.4f" % (e0["base"], e1["res"] - e0["base"]))
