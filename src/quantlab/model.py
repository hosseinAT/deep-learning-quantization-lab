"""Trainable CNN with inspectable quantization at convolution/linear inputs."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .quantization import RangeObserver, affine_params, fake_quant, integer_conv2d, integer_linear


class QuantOp(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer, self.observer = layer, RangeObserver()
        self.mode, self.bits, self.percentile, self.per_channel = "float", 8, 1., True

    def parameters_for_quantization(self):
        xp = self.observer.params(self.bits, self.percentile)
        wp = affine_params(self.layer.weight.detach(), self.bits, symmetric=True, axis=0 if self.per_channel else None)
        return xp, wp

    def forward(self, x):
        if self.mode == "observe":
            self.observer.observe(x)
            return self.layer(x)
        if self.mode == "float":
            return self.layer(x)
        xp, wp = self.parameters_for_quantization()
        w, b = self.layer.weight, self.layer.bias
        if self.mode == "fake":
            xq, wq = fake_quant(x, xp), fake_quant(w, wp)
            return F.conv2d(xq, wq, b, padding=1) if isinstance(self.layer, nn.Conv2d) else F.linear(xq, wq, b)
        if self.mode == "integer":
            # The reference supports either a scalar or output-channel scale.
            if not self.per_channel:
                shape = [w.shape[0]] + [1] * (w.ndim - 1)
                wp.scale, wp.zero = wp.scale.expand(shape), wp.zero.expand(shape)
            return integer_conv2d(x, w, b, xp, wp) if isinstance(self.layer, nn.Conv2d) else integer_linear(x, w, b, xp, wp)
        raise ValueError(self.mode)


class SurfaceClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = QuantOp(nn.Conv2d(1, 8, 3, padding=1))
        self.conv2 = QuantOp(nn.Conv2d(8, 16, 3, padding=1))
        self.head = QuantOp(nn.Linear(256, 2))

    def quant_ops(self):
        return [(name, module) for name, module in self.named_modules() if isinstance(module, QuantOp)]

    def set_mode(self, mode, bits=8, percentile=1., per_channel=True):
        if mode not in {"float", "observe", "fake", "integer"}:
            raise ValueError(mode)
        for _, op in self.quant_ops():
            op.mode, op.bits, op.percentile, op.per_channel = mode, bits, percentile, per_channel
            if mode == "observe":
                op.observer.reset()

    def forward(self, x):
        local = F.avg_pool2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), 5, 1)
        x = x - local  # Float contrast preprocessing is included in all timings.
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.adaptive_max_pool2d(x, (4, 4)).flatten(1)
        return self.head(x)
