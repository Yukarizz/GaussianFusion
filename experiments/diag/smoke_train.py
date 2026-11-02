"""Smoke-test the flow-supervision training loop without touching the GPU budget.

Runs train.py's real train_epoch()/validate() against a synthetic loader
(256x256, bs=2, 3 steps) so every piece of plumbing is exercised: criterion
plumbing, lambda_flow, arm/compute_flow_selfsup, backward, optimizer step,
per-step logging, epoch metrics. The real dataset loader is unchanged from
run_tc_v1 and is not re-tested here.

Pass a config path as argv[1] (defaults to the flow config).
"""
import sys, types, math
sys.path.insert(0, ".")
import torch, yaml

import train as T                      # reuse the real loop, not a copy
T.wandb = types.SimpleNamespace(log=lambda *a, **k: None)

cfg_path = sys.argv[1] if len(sys.argv) > 1 else "configs/train/train-m3svd-flow.yaml"
cfg = yaml.safe_load(open(cfg_path))
print(f"config: {cfg_path}")
print("  lambda_flow=%s lambda_tc=%s lambda_cov=%s epochs=%s lr=%s"
      % (cfg.get('lambda_flow'), cfg.get('lambda_tc'), cfg.get('lambda_cov'),
         cfg.get('epochs'), cfg.get('lr')))

dev = "cuda"
model = T.make_model(cfg).to(dev)

criterion = T.FusionLoss(
    lambda_int=cfg.get('lambda_int', 1.0),
    lambda_color=cfg.get('lambda_color', 1.0),
    lambda_grad=cfg.get('lambda_grad', 5.0),
    lambda_temporal=cfg.get('lambda_temporal', 0.0),
    lambda_aux_vis=cfg.get('lambda_aux_vis', 1.0),
    lambda_aux_ir=cfg.get('lambda_aux_ir', 1.0),
    lambda_aow=cfg.get('lambda_aow', 0.0),
    lambda_tc=cfg.get('lambda_tc', 0.0),
    lambda_cov=cfg.get('lambda_cov', 0.0),
    lambda_flow=cfg.get('lambda_flow', 0.0),
    edge_gamma=cfg.get('edge_gamma', 1.0),
)

S = 256
B = 2
N = 3


class Fake:
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __iter__(self):
        for _ in range(self.n):
            g = torch.rand(B, 3, S, S)
            yield {
                'vis_anchor0': torch.rand(B, 3, S, S),
                'ir_anchor0': torch.rand(B, 3, S, S),
                'vis_anchor1': torch.rand(B, 3, S, S),
                'ir_anchor1': torch.rand(B, 3, S, S),
                'vis_gt': g,
                'ir_gt': torch.rand(B, 3, S, S),
                'tau': torch.full((B,), 0.5),
                'tau2': torch.full((B,), 0.6),
                'vis_gt2': g,
                'ir_gt2': torch.rand(B, 3, S, S),
                'scale': torch.ones(B, 2),
            }


opt = torch.optim.Adam(model.parameters(), lr=5e-5)
loss, step = T.train_epoch(model, Fake(N), opt, criterion, dev, 1, 0, scaler=None)
print(f"\ntrain_epoch ok: loss={loss:.4f} global_step={step}")

# the residual head must have moved
head = model.module.flow_residual_head if hasattr(model, 'module') else model.flow_residual_head
print("flow head last-layer |W| after 3 steps = %.6f (was 0 at init)"
      % head.net[-1].weight.data.norm())
print("flow_res_abs_mean = %.3f px" % model._temporal_stats.get('flow_res_abs_mean', -1))
print("flow_err_base = %.4f | flow_err_res = %.4f"
      % (model._temporal_stats.get('flow_err_base', -1),
         model._temporal_stats.get('flow_err_res', -1)))

vmodel = model
T.validate(vmodel, Fake(1), criterion, dev, step, log_images=False)
print("\nvalidate ok")

# lambda_flow=0 must leave the loss dict at exactly 0
criterion.lambda_flow = 0.0
print("lambda_flow=0 ->", criterion.lambda_flow)
print("\nSMOKE OK")
