"""Widen the refiner head of a checkpoint from 2 to 4 output channels.

`HyperbolicFlowRefiner.warm_start_from` duplicates the last layer, so both
anchor-consistent candidates start identical: the Einstein midpoint is then that
same displacement and step 0 reproduces the previous head (difference 6e-7 px,
measured).  Run once per warm start; the result is a normal checkpoint.

    python scripts/prepare_hyp_init.py \
        --src save/run_tri_fbcons/best.pth --dst save/run_tri_fbcons/best_hyp.pth
"""
import argparse
import sys

sys.path.insert(0, '.')
import torch

from models.hyperbolic_refine import HyperbolicFlowRefiner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    args = ap.parse_args()

    ck = torch.load(args.src, map_location='cpu')
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    key = 'refine_net.net.4.weight'
    if key not in sd:
        raise SystemExit('%s has no %s -- not a residual-refine checkpoint'
                         % (args.src, key))
    b = 'refine_net.net.4.bias'
    before = (tuple(sd[key].shape), tuple(sd[b].shape))
    sd = HyperbolicFlowRefiner.warm_start_from(sd)
    after = (tuple(sd[key].shape), tuple(sd[b].shape))
    if isinstance(ck, dict) and 'model' in ck:
        ck['model'] = sd
    else:
        ck = sd
    torch.save(ck, args.dst)
    print('%s' % args.dst)
    print('  %s  %s -> %s' % (key, before[0], after[0]))
    print('  %s  %s -> %s' % (b, before[1], after[1]))


if __name__ == '__main__':
    main()
