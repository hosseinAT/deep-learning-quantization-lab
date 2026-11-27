"""Paired PTQ/QAT experiments, a matched FP32 control and numerical diagnostics."""
from __future__ import annotations
import argparse
import copy
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import SyntheticSurface, ManifestSurface, audit_manifest, stack_dataset
from .metrics import confusion, ranking
from .model import SurfaceClassifier
from .packing import export_packed
from .quantization import accumulation_bound, saturation_rate
from .repro import environment, seed_all, write_json


@dataclass
class Config:
    seeds: list[int] = field(default_factory=lambda: [7, 17, 27])
    bits: list[int] = field(default_factory=lambda: [4, 6, 8])
    epochs: int = 12
    qat_epochs: int = 3
    train: int = 384
    calibration: int = 64
    test: int = 128
    size: int = 64
    batch_size: int = 16
    lr: float = .002
    qat_lr: float = .0003


def labels(mask):
    return mask.flatten(1).any(1).long()


def train(model, dataset, epochs, lr, seed, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    for _ in range(epochs):
        model.train()
        total = 0.
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x), labels(y))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x)
        losses.append(total / len(dataset))
    return losses


@torch.inference_mode()
def calibrate(model, x, batch_size=16):
    model.eval()
    model.set_mode("observe")
    for batch in x.split(batch_size):
        model(batch)
    model.set_mode("fake")


@torch.inference_mode()
def evaluate(model, x, y, batch_size=16):
    model.eval()
    logits = torch.cat([model(batch) for batch in x.split(batch_size)])
    target, scores = labels(y).numpy(), logits.softmax(1)[:, 1].numpy()
    return {**confusion(logits.argmax(1).numpy(), target), **ranking(target, scores)}, logits


@torch.inference_mode()
def latency(model, size, repeats=20):
    x, values = torch.zeros(1, 1, size, size), []
    for _ in range(5):
        model(x)
    for _ in range(repeats):
        start = time.perf_counter()
        model(x)
        values.append((time.perf_counter() - start) * 1000)
    return {"median_ms": float(np.median(values)), "p95_ms": float(np.quantile(values, .95)),
            "batch_size": 1, "warmup": 5, "repeats": repeats}


@torch.inference_mode()
def diagnostics(model, x):
    rows, handles = {}, []
    def capture(name, op, args):
        xp, wp = op.parameters_for_quantization()
        values = args[0]
        reduction = op.layer.weight[0].numel()
        rows[name] = {"activation_saturation_rate": saturation_rate(values, xp),
                      "activation_scale": float(xp.scale), "activation_zero": int(xp.zero),
                      "weight_scale_min": float(wp.scale.min()), "weight_scale_max": float(wp.scale.max()),
                      **accumulation_bound(reduction, xp, wp)}
    for name, op in model.quant_ops():
        handles.append(op.register_forward_pre_hook(lambda module, args, name=name: capture(name, module, args)))
    try:
        model(x)
    finally:
        for handle in handles:
            handle.remove()
    return rows


def run(c, out, root=None):
    if c.epochs < 1 or c.qat_epochs < 1 or not c.seeds or not c.bits or any(not 2 <= b <= 8 for b in c.bits):
        raise ValueError("Invalid configuration")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    audit = audit_manifest(root) if root else None
    tr = ManifestSurface(root, "train", c.size, audit) if root else SyntheticSurface(c.train, 41, c.size)
    cal = ManifestSurface(root, "cal", c.size, audit) if root else SyntheticSurface(c.calibration, 42, c.size)
    te = ManifestSurface(root, "test", c.size, audit) if root else SyntheticSurface(c.test, 43, c.size)
    cx, _ = stack_dataset(cal)
    tx, ty = stack_dataset(te)
    write_json(out / "config.json", asdict(c))
    write_json(out / "data_audit.json", audit or {"source": "procedural surfaces", "split_seeds": {"train": 41, "cal": 42, "test": 43}, "counts": {"train": len(tr), "cal": len(cal), "test": len(te)}})
    rows, histories = [], []
    for seed in c.seeds:
        seed_all(seed)
        base = SurfaceClassifier()
        base_loss = train(base, tr, c.epochs, c.lr, seed, c.batch_size)
        base.set_mode("float")
        base_metrics, base_logits = evaluate(base, tx, ty)
        rows.append({"seed": seed, "variant": "fp32", "metrics": base_metrics, "latency_cpu": latency(base, c.size)})
        control = copy.deepcopy(base)
        control_loss = train(control, tr, c.qat_epochs, c.qat_lr, seed + 100, c.batch_size)
        metrics, _ = evaluate(control, tx, ty)
        rows.append({"seed": seed, "variant": "fp32_matched_finetune", "metrics": metrics, "latency_cpu": latency(control, c.size)})
        calibrated = copy.deepcopy(base)
        calibrate(calibrated, cx)
        torch.save({"weights": base.state_dict(), "size": c.size}, out / f"fp32_seed{seed}.pt")
        histories.append({"seed": seed, "fp32_loss": base_loss, "control_loss": control_loss})
        for bits in c.bits:
            for method in ("ptq", "qat"):
                model = copy.deepcopy(calibrated)
                model.set_mode("fake", bits=bits)
                loss = train(model, tr, c.qat_epochs, c.qat_lr, seed + 100, c.batch_size) if method == "qat" else []
                fake_metrics, fake_logits = evaluate(model, tx, ty)
                storage = export_packed(model, out / f"{method}_int{bits}_seed{seed}.npz", bits)
                row = {"seed": seed, "variant": method, "bits": bits, "metrics": fake_metrics,
                       "loss": loss, "latency_fake_cpu": latency(model, c.size), "storage": storage,
                       "mean_abs_logit_error_vs_fp32": float((fake_logits - base_logits).abs().mean()),
                       "layers": diagnostics(model, tx[:16])}
                model.set_mode("integer", bits=bits)
                integer_metrics, integer_logits = evaluate(model, tx, ty)
                row.update({"integer_reference_metrics": integer_metrics,
                            "integer_fake_max_abs_logit_error": float((integer_logits - fake_logits).abs().max()),
                            "latency_integer_reference_cpu": latency(model, c.size)})
                rows.append(row)
                print(f"seed={seed} {method} bits={bits} accuracy={fake_metrics['accuracy']:.3f} parity={row['integer_fake_max_abs_logit_error']:.2g}", flush=True)
        # Calibration-policy study uses a single frozen FP32 model; no test selection.
        for percentile, per_channel in [(1., False), (.999, True)]:
            model = copy.deepcopy(calibrated)
            model.set_mode("fake", bits=8, percentile=percentile, per_channel=per_channel)
            metrics, _ = evaluate(model, tx, ty)
            rows.append({"seed": seed, "variant": "calibration_ablation", "bits": 8, "percentile": percentile,
                         "per_channel": per_channel, "metrics": metrics, "layers": diagnostics(model, tx[:16])})
    result = {"data": "private manifest" if root else "procedural synthetic only", "config": asdict(c), "runs": rows,
              "training_curves": histories, "environment": environment(Path(__file__).parent),
              "scope": "INT4/6/8 numerical simulation and packed weights; CPU integer reference is not an optimized backend."}
    write_json(out / "metrics.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/demo.json")
    p.add_argument("--out", default="runs/demo")
    p.add_argument("--root")
    args = p.parse_args()
    run(Config(**json.loads(Path(args.config).read_text())), args.out, args.root)


if __name__ == "__main__":
    main()
