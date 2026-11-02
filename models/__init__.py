# ---------------------------------------------------------------------------
# torch.amp 兼容垫片（torch < 2.4）
# 本仓库使用了 torch>=2.4 才有的 torch.amp.custom_fwd / custom_bwd /
# GradScaler('cuda', ...)，在 torch 1.13（本机 gaussianfusion 环境）上会在
# import 阶段直接 AttributeError，训练根本起不来。torch.cuda.amp 里有等价实现，
# 这里做一层薄转发；torch>=2.4 上这些分支不会生效。
# ---------------------------------------------------------------------------
import torch as _torch

if not hasattr(_torch.amp, 'custom_fwd'):
    def _compat_custom_fwd(fwd=None, **kwargs):
        kwargs.pop('device_type', None)
        return _torch.cuda.amp.custom_fwd(fwd, **kwargs)

    def _compat_custom_bwd(inp=None, out=None, **kwargs):
        kwargs.pop('device_type', None)
        return _torch.cuda.amp.custom_bwd(inp, out, **kwargs)

    _torch.amp.custom_fwd = _compat_custom_fwd
    _torch.amp.custom_bwd = _compat_custom_bwd

if not hasattr(_torch.amp, 'GradScaler'):
    def _compat_grad_scaler(device='cuda', **kwargs):
        kwargs.pop('device', None)
        return _torch.cuda.amp.GradScaler(**kwargs)

    _torch.amp.GradScaler = _compat_grad_scaler

from .models import register, make
from . import edsr
from . import gaussian
from . import mlp
from . import cnn
from . import unet
from . import rdn
from . import swinir
from . import spynet
from . import searaft
from . import fusion
from . import temporal_attention
from . import gaussian_fusion

# HAT depends on the (outdated) basicsr package which is incompatible with newer
# torchvision. It is only needed if a config explicitly uses `name: hat`, so we
# import it lazily and skip it when basicsr cannot be imported.
try:
    from . import hat
except Exception as _e:  # pragma: no cover
    print(f'[models] WARNING: HAT not imported (basicsr unavailable/incompatible): {_e}')
