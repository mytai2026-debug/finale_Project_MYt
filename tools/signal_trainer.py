#!/usr/bin/env python3
"""Custom DetectionTrainer for signal-vision ablation with 0.1x LR for signal modules.

Per design doc (deep_signal_vision_hybrid_scheme_zh.md §3.2):
  信号处理层的参数通常需要较小的学习率（0.1x Base LR），以保持数值稳定性。
"""

from __future__ import annotations

import types

import torch
import torch.nn as nn
import torch.optim as optim

from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.tasks import BaseModel
from ultralytics.utils import LOGGER, colorstr
from ultralytics.utils.torch_utils import de_parallel

# Signal module class names (LWD, SGU, PhaseFusion, WaveletHighFreq)
SIGNAL_MODULE_NAMES = frozenset({
    "LiftingScheme2D",
    "SpectralGate",
    "PhaseFusion",
    "WaveletDownsample",
    "WaveletDownsampleLL",
    "WaveletHighFreq",
})


def _is_signal_module(module: nn.Module) -> bool:
    return type(module).__name__ in SIGNAL_MODULE_NAMES


def lifting_scheme_pu_dot_penalty(model: nn.Module) -> torch.Tensor:
    """Encourage P/U taps to have small per-channel dot product (soft PU orthogonality).

    Applied to each ``LiftingScheme2D`` inside the model (e.g. under ``WaveletDownsample``).
    Uses unnormalized dot^2 mean over channels for horizontal and vertical P/U pairs.
    """
    mdl = de_parallel(model)
    device = next(mdl.parameters()).device
    dtype = torch.float32
    acc = torch.zeros((), device=device, dtype=dtype)
    n_lift = 0
    for mod in mdl.modules():
        if type(mod).__name__ != "LiftingScheme2D":
            continue
        n_lift += 1
        for p_conv, u_conv in ((mod.P_hor, mod.U_hor), (mod.P_ver, mod.U_ver)):
            p = p_conv.weight.float()
            u = u_conv.weight.float()
            pv = p.view(p.shape[0], -1)
            uv = u.view(u.shape[0], -1)
            dots = (pv * uv).sum(dim=1)
            acc = acc + (dots**2).mean()
    if n_lift == 0:
        return torch.zeros((), device=device, dtype=dtype)
    return acc / n_lift


class SignalAblationTrainer(DetectionTrainer):
    """Detection trainer with 0.1x learning rate for signal processing modules."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Optionally wrap ``model.loss`` with LWD P/U orthogonality penalty (``lwd_ortho`` > 0)."""
        model = super().get_model(cfg, weights, verbose)
        w = float(getattr(self.args, "lwd_ortho", 0.0) or 0.0)
        if w > 0:
            self._lwd_ortho_w = w
            trainer = self
            _base_loss = BaseModel.loss

            def loss_with_ortho(self_m, batch, preds=None):
                total, items = _base_loss(self_m, batch, preds)
                pen = lifting_scheme_pu_dot_penalty(self_m)
                return total + trainer._lwd_ortho_w * pen.to(device=total.device, dtype=total.dtype), items

            model.loss = types.MethodType(loss_with_ortho, model)
            LOGGER.info(
                f"{colorstr('LWD ortho:')} lwd_ortho={w} — adds mean(P·U)^2 penalty on LiftingScheme2D P/U weights"
            )
        return model

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        """Build optimizer with separate 0.1x LR param group for signal modules."""
        g = [], [], []  # weight(decay), weight(no decay), bias
        g_signal = []   # all params from signal modules at 0.1x lr
        bn = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)

        if name == "auto":
            LOGGER.info(
                f"{colorstr('optimizer:')} 'optimizer=auto' found, "
                f"ignoring 'lr0={self.args.lr0}' and 'momentum={self.args.momentum}' and "
                f"determining best 'optimizer', 'lr0' and 'momentum' automatically... "
            )
            nc = getattr(model, "nc", 10)
            lr_fit = round(0.002 * 5 / (4 + nc), 6)
            name, lr, momentum = ("SGD", 0.01, 0.9) if iterations > 10000 else ("AdamW", lr_fit, 0.9)
            self.args.warmup_bias_lr = 0.0

        for module_name, module in model.named_modules():
            for param_name, param in module.named_parameters(recurse=False):
                fullname = f"{module_name}.{param_name}" if module_name else param_name
                if _is_signal_module(module):
                    g_signal.append(param)
                    continue
                if "bias" in fullname:
                    g[2].append(param)
                elif isinstance(module, bn):
                    g[1].append(param)
                else:
                    g[0].append(param)

        if name in {"Adam", "Adamax", "AdamW", "NAdam", "RAdam"}:
            optimizer = getattr(optim, name, optim.Adam)(g[2], lr=lr, betas=(momentum, 0.999), weight_decay=0.0)
        elif name == "RMSProp":
            optimizer = optim.RMSprop(g[2], lr=lr, momentum=momentum)
        elif name == "SGD":
            optimizer = optim.SGD(g[2], lr=lr, momentum=momentum, nesterov=True)
        else:
            raise NotImplementedError(
                f"Optimizer '{name}' not found in list of available optimizers "
                f"[Adam, AdamW, NAdam, RAdam, RMSProp, SGD, auto]."
            )

        optimizer.add_param_group({"params": g[0], "weight_decay": decay})
        optimizer.add_param_group({"params": g[1], "weight_decay": 0.0})
        if g_signal:
            lr_signal = lr * 0.1
            optimizer.add_param_group({"params": g_signal, "weight_decay": decay, "lr": lr_signal})
            LOGGER.info(
                f"{colorstr('optimizer:')} {type(optimizer).__name__}(lr={lr}, momentum={momentum}) with parameter groups "
                f"{len(g[1])} weight(decay=0.0), {len(g[0])} weight(decay={decay}), {len(g[2])} bias(decay=0.0), "
                f"{len(g_signal)} signal(lr={lr_signal})"
            )
        else:
            LOGGER.info(
                f"{colorstr('optimizer:')} {type(optimizer).__name__}(lr={lr}, momentum={momentum}) with parameter groups "
                f"{len(g[1])} weight(decay=0.0), {len(g[0])} weight(decay={decay}), {len(g[2])} bias(decay=0.0)"
            )
        return optimizer
