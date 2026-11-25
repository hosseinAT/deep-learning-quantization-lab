# Vision quantization lab: PTQ, QAT and integer references

A small trainable surface-image classifier with inspectable affine quantization. The project compares post-training quantization and quantization-aware training at 4, 6 and 8 bits, using a matched FP32 fine-tuning control. Quantized convolution and linear accumulation are checked against fake-quantized floating-point operations.

It separates three questions: numerical agreement, model accuracy and actual weight storage. The CPU integer implementation is a readable reference, so its latency does not establish hardware acceleration.

![Three-seed quantization study](results/demo/summary.png)

## Scope

The classifier applies a fixed float contrast filter, two learned convolutional layers, ReLU/max pooling, adaptive pooling and a learned linear head. Activations use per-tensor affine ranges; weights use symmetric per-output-channel scales. A second calibration study compares per-tensor weights and sampled percentile clipping with the default policy.

`quantization.py` implements scale/zero-point calculation, range observers, clipped straight-through gradients, integer convolution, integer matrix multiplication and accumulator bounds. No pretrained model or external image dataset is loaded.

## Reproduce

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Then:

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m pytest -q
python -m quantlab.run --config configs/smoke.json --out runs/smoke
python -m quantlab.run --config configs/demo.json --out runs/reproduction
python tools/report.py --results runs/reproduction
```

Tested on CPU with Python 3.12.14 and PyTorch 2.5.1+cpu. The demo uses 384 fit images, 64 independent calibration images and 128 test images. All images are procedural 64×64 grayscale surfaces. Training runs for 12 FP32 epochs; QAT and its FP32 control each receive three additional epochs with the same learning rate and sample order. Seeds are 7, 17 and 27.

## Quantization equations

For an activation interval including zero:

```text
scale = (maximum - minimum) / (qmax - qmin)
zero  = clamp(round(qmin - minimum / scale), qmin, qmax)
q(x)  = clamp(round(x / scale) + zero, qmin, qmax)
x_hat = scale * (q(x) - zero)
```

Weights use one scale per output channel and a zero point of zero. The signed symmetric range is `[-(2^(b-1)-1), +(2^(b-1)-1)]`; one representable code is deliberately unused to keep symmetry exact. For 8 bits this means −127 through +127.

For output channel `o`, the core calculation is:

```text
acc_o = sum_i ((q_xi - zero_x) * (q_woi - zero_wo))
y_o   = scale_x * scale_wo * acc_o + bias_o
```

Accumulation uses int64 in this reference. The code also reports a conservative bound for whether the reduction fits int32 before bias. Convolution unfolds centered integer values; zero-padding is therefore represented by zero after zero-point subtraction. Float output rescaling and FP32 bias remain explicit. This is not an integer-only inference engine.

## Calibration and QAT

Calibration observes inputs to each learned operation while the network runs in floating point. Exact global minima/maxima provide the default activation ranges. Bounded deterministic samples support the percentile ablation. Calibration labels are ignored and test images never update observers.

After calibration, activation observers freeze. PTQ evaluates the unchanged model with quantize/dequantize simulation. QAT applies the same simulation during a short fine-tuning phase. Its backward pass transmits gradients inside the representable interval and zeros gradients for clipped values. Weight scales are recomputed from the current weights. A test compares both forward values and clipped gradients with PyTorch's affine fake-quantization operator.

## Observed results

| Variant | Bits | Test accuracy, mean ± sample SD |
|---|---:|---:|
| FP32 | — | 0.9349 ± 0.0119 |
| FP32 additional training control | — | 0.9349 ± 0.0119 |
| PTQ | 4 | 0.9193 ± 0.0325 |
| QAT | 4 | 0.9349 ± 0.0119 |
| PTQ | 6 | 0.9375 ± 0.0156 |
| QAT | 6 | 0.9349 ± 0.0119 |
| PTQ | 8 | 0.9349 ± 0.0119 |
| QAT | 8 | 0.9375 ± 0.0135 |

The maximum observed fake/integer logit difference is about `1.91e-6` across the recorded comparisons. INT4 QAT recovers the mean FP32 accuracy on this generator, but it does not improve every seed. Six-bit PTQ slightly exceeds the FP32 mean; this small three-seed result is not evidence that quantization generally improves accuracy.

The [complete experiment report](results/demo/EXPERIMENTS.md) includes recall and actual packed archive sizes. Raw layer saturation, activation ranges, per-channel scales, accumulator bounds and timing distributions are in [metrics.json](results/demo/metrics.json). All reported results are synthetic CPU measurements.

## Storage experiments

`packing.py` packs integer codes into bytes at the selected bit width, including partial final bytes. Round-trip tests include 4-, 6- and 8-bit storage. NPZ archives retain packed weights, shapes, bit width, quantizer metadata, activation scales and FP32 biases. The report distinguishes raw arrays, JSON metadata, serialized container size and the FP32 weight/bias baseline.

These archives demonstrate actual sub-byte weight storage. They are not native backend executable models. Runtime packing, vectorized kernels, graph conversion, operator fusion and target-device deployment require a separate implementation and benchmark.

## Private-image workflow

```bash
python tools/export_dataset.py --out data/example
python tools/validate_data.py --root data/example
python -m quantlab.run --root data/example --config configs/smoke.json --out runs/local_csv
```

For your own images, follow [DATA_CONTRACT.md](docs/DATA_CONTRACT.md) and use disjoint `train`, `cal`, and `test` groups. Keep calibration representative of the deployment intensity range. Do not choose clipping percentiles from the final test scores.

## Review map

| File | Review focus |
|---|---|
| [quantization.py](src/quantlab/quantization.py) | Affine parameters, STE, observers and integer reference |
| [model.py](src/quantlab/model.py) | CNN and per-operation execution modes |
| [run.py](src/quantlab/run.py) | Paired experiments and frozen calibration |
| [packing.py](src/quantlab/packing.py) | Real bit packing and storage accounting |
| [German technical guide](docs/TECHNICAL_GUIDE_DE.md) | Derivations, interpretation and interview questions |

Meaningful tests cover asymmetric convolution padding, integer/fake agreement, clipped gradients, zero ranges, uncalibrated observers and packing round trips. The supplied CI workflow can run these checks after publication.

## References

- [Jacob et al., Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877).
- [PyTorch affine fake quantization](https://docs.pytorch.org/docs/stable/generated/torch.fake_quantize_per_tensor_affine.html).
