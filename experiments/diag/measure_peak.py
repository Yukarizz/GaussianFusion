"""Measure the real per-step peak reserve of the flow-supervision run.

One real batch, full pipeline (lambda_tc=5 -> two renders, lambda_flow=2),
forward + backward + Adam step. Prints peak allocated so the launcher's
batch-size thresholds can be set from measurement instead of guesswork.
"""
import sys, types
sys.path.insert(0, ".")
import torch, yaml
import train as T

T.wandb = types.SimpleNamespace(log=lambda *a, **k: None)

cfg = yaml.safe_load(open("configs/train/train-m3svd-flow.yaml"))
cfg['num_workers'] = 0
BS = int(sys.argv[1]) if len(sys.argv) > 1 else 1

dev = "cuda"
free, total = torch.cuda.mem_get_info()
print("free before: %.2f / %.2f GB" % (free / 2**30, total / 2**30))

model = T.make_model(cfg).to(dev)
crit = T.FusionLoss(
    lambda_int=cfg['lambda_int'], lambda_color=cfg['lambda_color'],
    lambda_grad=cfg['lambda_grad'], lambda_temporal=cfg.get('lambda_temporal', 0),
    lambda_aux_vis=cfg['lambda_aux_vis'], lambda_aux_ir=cfg['lambda_aux_ir'],
    lambda_aow=cfg.get('lambda_aow', 0), lambda_tc=cfg.get('lambda_tc', 0),
    lambda_cov=cfg.get('lambda_cov', 0), lambda_flow=cfg.get('lambda_flow', 0),
    edge_gamma=cfg.get('edge_gamma', 1.0))
opt = torch.optim.Adam(model.parameters(), lr=5e-5)

loader = T.make_data_loader(cfg, 'train')
batch = next(iter(loader))
print("sample shapes:", {k: tuple(v.shape) for k, v in batch.items() if torch.is_tensor(v)})

to = lambda k: batch[k].to(dev)[:BS]
vis_0, ir_0, vis_N, ir_N = to('vis_anchor0'), to('ir_anchor0'), to('vis_anchor1'), to('ir_anchor1')
vis_gt, ir_gt = to('vis_gt'), to('ir_gt')
tau, scale, tau2 = to('tau'), to('scale'), to('tau2')

torch.cuda.reset_peak_memory_stats()
torch.cuda.empty_cache()
model.train()
model.arm_flow_selfsup()
with torch.amp.autocast('cuda', enabled=True):
    fused = model(vis_0, ir_0, vis_N, ir_N, scale=scale, tau=tau)
    aux = model.get_aux_outputs()
    fused2 = model(vis_0, ir_0, vis_N, ir_N, scale=scale, tau=tau2)
    flow_loss = model.compute_flow_selfsup(vis_gt)
    loss, d = crit(fused, vis_gt, ir_gt, temporal_loss=model.get_temporal_regularization(),
                   aux_outputs=aux, aow_loss=model.get_aow_regularization(),
                   cov_loss=None, flow_loss=flow_loss,
                   fused2=fused2, vis_gt2=to('vis_gt2'), ir_gt2=to('ir_gt2'))
loss.backward()
opt.step()

peak = torch.cuda.max_memory_allocated() / 2**30
resv = torch.cuda.max_memory_reserved() / 2**30
print("\nbs=%d  peak_alloc %.2f GB  peak_reserved %.2f GB" % (BS, peak, resv))
print("flow_loss=%.4f  total=%.4f" % (d['loss_flow'], d['loss_total']))
print("flow_err_base=%.4f flow_err_res=%.4f res|abs|=%.2f px"
      % (model._temporal_stats['flow_err_base'], model._temporal_stats['flow_err_res'],
         model._temporal_stats['flow_res_abs_mean']))
