"""Affine quantization, clipping-aware STE and integer accumulation references."""
from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class QParams:
    scale: torch.Tensor
    zero: torch.Tensor
    qmin: int
    qmax: int


def affine_params(x, bits=8, symmetric=False, axis=None):
    if not 2 <= bits <= 8 or x.numel() == 0 or not torch.isfinite(x).all():
        raise ValueError("Require finite non-empty tensor and 2..8 bits")
    if axis is not None and not 0 <= axis < x.ndim:
        raise ValueError("Invalid channel axis")
    dims = tuple(i for i in range(x.ndim) if i != axis)
    lo = x.amin(dim=dims, keepdim=True) if dims else x
    hi = x.amax(dim=dims, keepdim=True) if dims else x
    if symmetric:
        qmax = 2 ** (bits - 1) - 1
        scale = torch.maximum(lo.abs(), hi.abs()).clamp_min(1e-8) / qmax
        return QParams(scale, torch.zeros_like(scale), -qmax, qmax)
    qmax = 2 ** bits - 1
    lo, hi = lo.clamp_max(0), hi.clamp_min(0)
    scale = (hi - lo).clamp_min(1e-8) / qmax
    zero = (-lo / scale).round().clamp(0, qmax)
    return QParams(scale, zero, 0, qmax)


def quantize(x, p):
    return (torch.round(x / p.scale) + p.zero).clamp(p.qmin, p.qmax).to(torch.int32)


def dequantize(q, p):
    return (q - p.zero) * p.scale


class _FakeQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, zero, qmin, qmax):
        unbounded = torch.round(x / scale) + zero
        ctx.save_for_backward((unbounded >= qmin) & (unbounded <= qmax))
        return (unbounded.clamp(qmin, qmax) - zero) * scale

    @staticmethod
    def backward(ctx, gradient):
        (inside,) = ctx.saved_tensors
        return gradient * inside, None, None, None, None


def fake_quant(x, p):
    return _FakeQuant.apply(x, p.scale, p.zero, p.qmin, p.qmax)


def saturation_rate(x, p):
    q = torch.round(x / p.scale) + p.zero
    return float(((q < p.qmin) | (q > p.qmax)).float().mean())


class RangeObserver(nn.Module):
    """Exact global extrema plus bounded deterministic samples for percentiles."""
    def __init__(self, max_samples=32768):
        super().__init__()
        self.register_buffer("lo", torch.tensor(float("inf")))
        self.register_buffer("hi", torch.tensor(float("-inf")))
        self.register_buffer("samples", torch.empty(0))
        self.max_samples = max_samples

    def reset(self):
        self.lo.fill_(float("inf"))
        self.hi.fill_(float("-inf"))
        self.samples = self.samples.new_empty(0)

    @torch.no_grad()
    def observe(self, x):
        flat = x.detach().flatten()
        self.lo.copy_(torch.minimum(self.lo, flat.amin()))
        self.hi.copy_(torch.maximum(self.hi, flat.amax()))
        sample = flat[::max(1, flat.numel() // 1024)][:1024]
        self.samples = torch.cat([self.samples, sample])
        if len(self.samples) > self.max_samples:
            idx = torch.linspace(0, len(self.samples) - 1, self.max_samples).long()
            self.samples = self.samples[idx]

    def params(self, bits=8, percentile=1.):
        if not torch.isfinite(self.lo):
            raise RuntimeError("Observer needs calibration before quantized inference")
        if not .5 < percentile <= 1:
            raise ValueError("Percentile must be in (.5, 1]")
        if percentile == 1:
            endpoints = torch.stack([self.lo, self.hi])
        else:
            tail = (1 - percentile) / 2
            endpoints = torch.quantile(self.samples, torch.tensor([tail, 1 - tail]))
        return affine_params(endpoints, bits=bits)


def integer_linear(x, w, bias, xp, wp):
    xq = quantize(x, xp) - xp.zero.to(torch.int32)
    wq = quantize(w, wp) - wp.zero.to(torch.int32)
    acc = xq.to(torch.int64) @ wq.to(torch.int64).T
    return acc.float() * xp.scale.reshape(1) * wp.scale.reshape(1, -1) + bias


def integer_conv2d(x, w, bias, xp, wp, padding=1):
    """CPU numerical reference; unfold moves exactly represented integer values.

    int64 accumulation makes overflow visible independently of a native kernel.
    Bias and rescaling remain float; this is not an integer-only deployment.
    """
    centered = (quantize(x, xp) - xp.zero.to(torch.int32)).float()
    patches = F.unfold(centered, w.shape[-2:], padding=padding).to(torch.int64)
    wq = (quantize(w, wp) - wp.zero.to(torch.int32)).reshape(w.shape[0], -1).to(torch.int64)
    acc = torch.matmul(wq, patches)
    h = x.shape[-2] + 2 * padding - w.shape[-2] + 1
    width = x.shape[-1] + 2 * padding - w.shape[-1] + 1
    return (acc.float() * xp.scale.reshape(1) * wp.scale.reshape(1, -1, 1) + bias[None, :, None]).reshape(len(x), w.shape[0], h, width)


def accumulation_bound(reduction_size, xp, wp):
    max_x = max(abs(xp.qmin - float(xp.zero.min())), abs(xp.qmax - float(xp.zero.max())))
    max_w = max(abs(wp.qmin), abs(wp.qmax))
    bound = int(reduction_size * max_x * max_w)
    return {"worst_case_abs_accumulator": bound, "fits_int32_without_bias": bound <= 2 ** 31 - 1}
