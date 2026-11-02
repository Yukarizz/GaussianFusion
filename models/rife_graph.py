"""Run the exported RIFE 4.9 ONNX graph natively in PyTorch.

Why: the ONNX file is the only copy of the pretrained weights we have (the
checkpoint itself is not downloadable from this box), and onnx2torch refuses
this graph (opset-19 Split/GridSample/Shape not registered, no GridSample
converter at all).  So we replay the graph ourselves: every float initializer
becomes an nn.Parameter, nodes are executed in topological order, and anything
that does not depend on the runtime input is constant-folded once at build
time.  The result is a normal differentiable nn.Module whose forward matches
onnxruntime to float precision.
"""
import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import numpy_helper


def _attrs(node):
    d = {}
    for a in node.attribute:
        if a.type == onnx.AttributeProto.FLOAT:
            d[a.name] = a.f
        elif a.type == onnx.AttributeProto.INT:
            d[a.name] = a.i
        elif a.type == onnx.AttributeProto.STRING:
            d[a.name] = a.s.decode()
        elif a.type == onnx.AttributeProto.INTS:
            d[a.name] = list(a.ints)
        elif a.type == onnx.AttributeProto.FLOATS:
            d[a.name] = list(a.floats)
    return d


def _lst(v):
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().reshape(-1).tolist()
    if isinstance(v, np.ndarray):
        return v.reshape(-1).tolist()
    if isinstance(v, (list, tuple)):
        return list(v)
    return [v]


def _pair(v, default):
    if v is None:
        return default
    v = list(v)
    if len(v) == 1:
        return [v[0], v[0]]
    return v[:2]


def _t(v):
    if isinstance(v, torch.Tensor):
        return v
    if isinstance(v, (int, float)):
        return torch.tensor(v)
    return torch.as_tensor(np.asarray(v))


class RifeGraph(nn.Module):
    """Differentiable replay of one exported RIFE graph.

    Args:
        onnx_path: the .onnx file.
        expose: dict name -> alias, returned by forward() in addition to `output`.
    """

    def __init__(self, onnx_path, expose=None):
        super().__init__()
        model = onnx.load(onnx_path)
        g = model.graph

        self._const = {}
        params, self._pname = [], {}
        for init in g.initializer:
            arr = numpy_helper.to_array(init)
            if arr.dtype.kind == 'f' and arr.ndim > 0:
                self._pname[init.name] = len(params)
                params.append(nn.Parameter(torch.from_numpy(arr.copy()), requires_grad=True))
            else:
                self._const[init.name] = arr
        self._params = nn.ParameterList(params)

        # which tensors depend on runtime input
        dyn = {i.name for i in g.input}
        self._nodes = []
        for n in g.node:
            is_dyn = any((i in dyn) for i in n.input if i != '')
            if is_dyn:
                dyn.update(n.output)
            self._nodes.append((n.op_type, _attrs(n), list(n.input), list(n.output), is_dyn, n.name))

        self._in_names = [i.name for i in g.input]
        self._out_name = [o.name for o in g.output][0]
        self.expose = expose or {}
        self._fn = {
            'Conv': self._conv, 'ConvTranspose': self._conv_t, 'LeakyRelu': self._act,
            'Sigmoid': self._sigmoid, 'Neg': self._neg, 'Clip': self._clip,
            'Add': self._binary, 'Sub': self._binary, 'Mul': self._binary, 'Div': self._binary,
            'Concat': self._concat, 'Transpose': self._transpose, 'Resize': self._resize,
            'GridSample': self._grid_sample, 'DepthToSpace': self._d2s, 'Slice': self._slice,
            'Pad': self._pad, 'Gather': self._gather, 'Cast': self._cast,
            'Unsqueeze': self._unsqueeze, 'Reshape': self._reshape, 'Expand': self._expand,
            'Tile': self._tile, 'Shape': self._shape, 'Range': self._range,
            'Equal': self._equal, 'Where': self._where, 'Identity': lambda x, **k: x,
            'Reshape2': None,
        }

        # constant folding pass: warm the const cache with everything shape-only
        self._folded = {}
        env = dict(self._const)
        for op, at, ins, outs, is_dyn, nm in self._nodes:
            if is_dyn:
                continue
            try:
                args = [env[i] if i else None for i in ins]
                val = self._run_op(op, at, args, env, nm)
                for o in outs:
                    env[o] = val
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f'const-fold failed at {nm} ({op}): {e}') from e
        self._folded = {k: v for k, v in env.items() if k not in self._const}
        self._dev_key = None

    # ---------------- ops ----------------
    def _w(self, name):
        if isinstance(name, torch.Tensor) or name is None:
            return name
        idx = self._pname.get(name)
        return self._params[idx] if idx is not None else self._folded.get(name, self._const.get(name))

    def _conv(self, x, weight, bias=None, **at):
        w = self._w(weight)
        b = None if bias is None else self._w(bias)
        pad = _pair(at.get('pads'), [0, 0])
        return F.conv2d(x, w, b, stride=_pair(at.get('strides'), [1, 1]), padding=pad,
                        dilation=_pair(at.get('dilations'), [1, 1]), groups=at.get('group', 1))

    def _conv_t(self, x, weight, bias=None, **at):
        w = self._w(weight)
        b = None if bias is None else self._w(bias)
        return F.conv_transpose2d(x, w, b, stride=_pair(at.get('strides'), [1, 1]),
                                  padding=_pair(at.get('pads'), [0, 0]),
                                  output_padding=_pair(at.get('output_padding'), [0, 0]),
                                  groups=at.get('group', 1))

    def _act(self, x, **at):
        return F.leaky_relu(x, at.get('alpha', 0.01))

    def _sigmoid(self, x, **at):
        return torch.sigmoid(x)

    def _neg(self, x, **at):
        return -x

    def _clip(self, x, lo=None, hi=None, **at):
        if lo is not None:
            x = torch.clamp(x, min=float(_t(lo).reshape(-1)[0]))
        if hi is not None:
            x = torch.clamp(x, max=float(_t(hi).reshape(-1)[0]))
        return x

    def _binary(self, a, b, op=None, **at):
        a, b = _t(a), _t(b)
        fn = op or self._cur
        if fn == 'Add':
            return a + b
        if fn == 'Sub':
            return a - b
        if fn == 'Mul':
            return a * b
        return a / b

    def _concat(self, *ins, axis=0, **at):
        ins = [_t(i) for i in ins]
        # The export baked batch=1 into the timestep tile; when the batch is
        # larger, stretch the size-1 operands instead of failing.
        nb = max([x.shape[0] for x in ins if x.dim() == 4 and axis == 1] or [1])
        if nb > 1:
            ins = [x.expand(nb, *x.shape[1:]) if (x.dim() == 4 and x.shape[0] == 1) else x for x in ins]
        return torch.cat(ins, dim=axis)

    def _transpose(self, x, perm=None, **at):
        return x.permute(*perm)

    def _resize(self, x, roi=None, scales=None, sizes=None, **at):
        mode = at.get('mode', 'nearest')
        if sizes is not None:
            size = [int(v) for v in _lst(sizes)[2:]]
            return F.interpolate(x, size=tuple(size), mode='bilinear' if mode == 'linear' else mode,
                                 align_corners=False)
        sc = [float(v) for v in _lst(scales)]
        if len(sc) == 4:
            return F.interpolate(x, scale_factor=(sc[2], sc[3]),
                                 mode='bilinear' if mode == 'linear' else mode, align_corners=False)
        raise ValueError('resize without sizes/scales')

    def _grid_sample(self, x, grid, **at):
        return F.grid_sample(x, grid, mode=at.get('mode', 'bilinear'),
                             padding_mode=at.get('padding_mode', 'zeros'),
                             align_corners=bool(at.get('align_corners', 0)))

    def _d2s(self, x, blocksize=2, mode='CRD', **at):
        return F.pixel_shuffle(x, blocksize)

    def _slice(self, x, starts=None, ends=None, axes=None, steps=None, **at):
        st = [int(v) for v in _lst(starts)]
        en = [int(v) for v in _lst(ends)]
        ax = [int(v) for v in _lst(axes)] if axes is not None else list(range(len(st)))
        sp = [int(v) for v in _lst(steps)] if steps is not None else [1] * len(st)
        INT_MAX = 2 ** 63 - 1
        out = x
        for s, e, a, p in zip(st, en, ax, sp):
            n = int(out.shape[a])
            if p > 0:
                s2 = 0 if s < 0 else (n if s > n else s)
                e2 = n if e >= INT_MAX else (0 if e < -n else (n + e if e < 0 else min(e, n)))
            else:
                s2 = n - 1 if s >= INT_MAX else (n + s if s < 0 else min(s, n - 1))
                e2 = None if e <= -INT_MAX else (n + e if e < 0 else min(e, n - 1))
                if e2 is not None and e2 < 0:
                    e2 = None
            idx = torch.tensor(list(range(n))[slice(s2, e2, p)], dtype=torch.long, device=out.device)
            out = torch.index_select(out, a, idx)
        return out

    def _pad(self, x, pads, cval=None, **at):
        p = [int(v) for v in _lst(pads)]
        if p == [0, 0, 0, 0, 0, 0, 0, 0]:
            return x
        val = 0.0 if cval is None else float(_t(cval).reshape(-1)[0])
        return F.pad(x, (p[3], p[7], p[2], p[6], p[1], p[5], p[0], p[4]), mode='constant', value=val)

    def _gather(self, x, idx, axis=0, **at):
        it = _t(idx).to(torch.long)
        sel = torch.index_select(x, axis, it.reshape(-1))
        out_shape = tuple(x.shape[:axis]) + tuple(it.shape) + tuple(x.shape[axis + 1:])
        return sel.reshape(out_shape)

    def _cast(self, x, to=1, **at):
        dmap = {1: torch.float32, 6: torch.int32, 7: torch.int64, 9: torch.bool, 11: torch.float64}
        return x.to(dmap.get(to, torch.float32))

    def _unsqueeze(self, x, axes=None, **at):
        ax = [int(v) for v in _lst(axes)] if axes is not None else [at['axes']]
        for a in sorted(ax):
            x = x.unsqueeze(a)
        return x

    def _reshape(self, x, shape, **at):
        sh = [int(v) for v in _lst(shape)]
        sh = [x.shape[i] if (v == 0 and i < x.dim()) else v for i, v in enumerate(sh)]
        try:
            return x.reshape(sh)
        except RuntimeError:
            # The export hardcoded batch=1 in the grid reshapes.  Re-infer it
            # from the tensor so the same graph can run on a batch.
            if sh and sh[0] == 1 and x.dim() > 0 and x.shape[0] > 1 and -1 in sh:
                sh[0] = x.shape[0]
                return x.reshape(sh)
            raise

    def _expand(self, x, shape, **at):
        # ONNX Expand follows numpy broadcasting: a target dimension of 1 does
        # NOT shrink the input (torch.expand refuses that), it stretches.
        sh = tuple(int(v) for v in _lst(shape))
        return torch.broadcast_to(x, torch.broadcast_shapes(tuple(x.shape), sh))

    def _tile(self, x, reps, **at):
        return x.repeat([int(v) for v in _lst(reps)])

    def _shape(self, x, **at):
        return torch.tensor(x.shape, dtype=torch.long, device=x.device)

    def _range(self, start, limit, delta, **at):
        s, l, d = float(_t(start).reshape(-1)[0]), float(_t(limit).reshape(-1)[0]), float(_t(delta).reshape(-1)[0])
        return torch.arange(s, l, d, device=start.device if isinstance(start, torch.Tensor) else None)

    def _equal(self, a, b, **at):
        return _t(a) == _t(b)

    def _where(self, c, a, b, **at):
        return torch.where(c, _t(a), _t(b))

    def _run_op(self, op, at, args, env, name=''):
        # Constants live on the CPU; the activations may be on any cuda device.
        ref = next((a.device for a in args if isinstance(a, torch.Tensor) and a.is_cuda), None)
        if ref is not None:
            args = [torch.as_tensor(a, device=ref) if isinstance(a, np.ndarray)
                    else (a.to(ref) if (isinstance(a, torch.Tensor) and a.device != ref) else a)
                    for a in args]
        if op in ('Add', 'Sub', 'Mul', 'Div'):
            a, b = _t(args[0]), _t(args[1])
            if op == 'Add':
                return a + b
            if op == 'Sub':
                return a - b
            if op == 'Mul':
                return a * b
            if a.dtype in (torch.int32, torch.int64) and b.dtype in (torch.int32, torch.int64):
                return torch.div(a, b, rounding_mode='trunc')
            return a / b
        fn = self._fn.get(op)
        if fn is None:
            raise NotImplementedError(f'op {op} at {name}')
        return fn(*args, **at)

    # ---------------- forward ----------------
    def forward(self, img0, img1, timestep, want=None):
        dev = img0.device if isinstance(img0, torch.Tensor) else None
        if dev is not None and self._dev_key != dev:
            self._const_t = {k: torch.as_tensor(v, device=dev) if isinstance(v, np.ndarray) else v
                             for k, v in self._const.items()}
            self._folded_t = {k: torch.as_tensor(v, device=dev) if isinstance(v, np.ndarray) else v
                              for k, v in self._folded.items()}
            self._dev_key = dev
        env = dict(getattr(self, '_folded_t', self._folded))
        env.update(getattr(self, '_const_t', self._const))
        env.update({k: self._params[i] for k, i in self._pname.items()})
        env[self._in_names[0]] = img0
        env[self._in_names[1]] = img1
        env[self._in_names[2]] = timestep
        dbg = getattr(self, 'debug', False)
        for op, at, ins, outs, is_dyn, nm in self._nodes:
            if not is_dyn:
                continue
            args = [env[i] if i else None for i in ins]
            try:
                val = self._run_op(op, at, args, env, nm)
            except Exception as e:  # noqa: BLE001
                shapes = [tuple(a.shape) if isinstance(a, torch.Tensor) else type(a).__name__ for a in args]
                raise RuntimeError(f'{nm} ({op}) args={shapes} attrs={at}: {e}') from e
            if dbg:
                sh = tuple(val.shape) if isinstance(val, torch.Tensor) else val
                extra = ''
                if isinstance(val, torch.Tensor) and val.numel() <= 16:
                    extra = ' ' + str(val.detach().reshape(-1).tolist())
                print(f'  {op:12s} {nm[:40]:40s} -> {sh}{extra}')
            for o in outs:
                env[o] = val
        out = {'output': env[self._out_name]}
        ex = want or self.expose
        if isinstance(ex, dict):
            for k, v in ex.items():
                out[k] = env[v]
        else:
            for v in ex:
                out[v] = env[v]
        return out
