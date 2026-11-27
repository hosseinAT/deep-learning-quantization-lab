"""Byte packing experiments; metadata and actual archive sizes stay explicit."""
import json
from pathlib import Path
import numpy as np
from .quantization import quantize


def pack_codes(codes, bits):
    codes = np.asarray(codes, dtype=np.int64).ravel()
    if not 2 <= bits <= 8 or np.any(codes < 0) or np.any(codes >= 2 ** bits):
        raise ValueError("Codes do not fit the selected bit width")
    binary = ((codes[:, None] >> np.arange(bits)) & 1).astype(np.uint8)
    return np.packbits(binary.ravel(), bitorder="little")


def unpack_codes(packed, bits, count):
    binary = np.unpackbits(np.asarray(packed, dtype=np.uint8), bitorder="little")[:count * bits]
    if len(binary) != count * bits:
        raise ValueError("Truncated packed codes")
    return (binary.reshape(count, bits).astype(np.int64) * (1 << np.arange(bits))).sum(1)


def export_packed(model, path, bits):
    arrays, metadata = {}, {}
    total, floats = 0, 0
    for name, op in model.quant_ops():
        xp, wp = op.parameters_for_quantization()
        q = quantize(op.layer.weight.detach(), wp).numpy()
        packed = pack_codes(q - wp.qmin, bits)
        scale, zero = wp.scale.numpy().astype(np.float32), wp.zero.numpy().astype(np.int32)
        bias = op.layer.bias.detach().numpy().astype(np.float32)
        arrays.update({name + "_packed": packed, name + "_scale": scale, name + "_zero": zero, name + "_bias": bias})
        metadata[name] = {"shape": list(q.shape), "qmin": wp.qmin, "bits": bits,
                          "activation_scale": float(xp.scale), "activation_zero": int(xp.zero)}
        total += packed.nbytes + scale.nbytes + zero.nbytes + bias.nbytes
        floats += op.layer.weight.numel() * 4 + bias.nbytes
    arrays["metadata_json"] = np.frombuffer(json.dumps(metadata, sort_keys=True).encode(), dtype=np.uint8)
    path = Path(path)
    np.savez_compressed(path, **arrays)
    return {"raw_packed_arrays_bytes": total, "metadata_json_bytes": arrays["metadata_json"].nbytes,
            "serialized_npz_bytes": path.stat().st_size, "fp32_weight_and_bias_bytes": floats,
            "scope": "Weights, FP32 bias, weight scale/zero metadata and activation ranges; float preprocessing is retained."}
