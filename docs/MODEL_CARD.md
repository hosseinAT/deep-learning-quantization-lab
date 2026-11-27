# Model and experiment card

## Intended use

Binary surface image classification under reduced precision. This is a compact research and engineering study for technical review and reproducibility.

## Architecture

Float contrast preprocessing, two quantized convolution references and a quantized linear reference.

## Recorded data and fitting

384 fit / 64 calibration / 128 test procedural images; three seeds.

12 FP32 epochs; three extra QAT epochs with frozen activation observers and an equally trained FP32 control.

## Evaluation and observed evidence

Accuracy, precision/recall, AUROC/AP, saturation, integer/fake parity, accumulator bound, packed bytes and CPU latency.

FP32 mean accuracy 0.9349. INT4 PTQ 0.9193; INT4 QAT 0.9349. Maximum observed integer/fake logit error about 1.91e-6.

Raw counts and configuration are in `results/demo/metrics.json`; a readable comparison is in `results/demo/EXPERIMENTS.md`. The recorded runtime is CPU PyTorch 2.5.1+cpu with Python 3.12.14. Runtime timestamps identify when the recorded measurements were taken.

## Verification coverage

Integer convolution padding, affine scaling, PyTorch STE parity, zero ranges, observer state and sub-byte packing.

The supplied GitHub workflow is prepared configuration. Local checks do not imply a remote workflow has already run.

## Material limitations

No native INT4/INT8 executable graph, target-device speedup, fully integer preprocessing/output path or real-image benchmark.

The procedural generator is narrow and has exact generated masks. It cannot represent the full variation in materials, optics, defect severity, annotation quality or production batches. Real deployment requires independent representative data and an operating point tied to inspection costs. No proprietary/customer dataset is bundled.

## Data handling

Private datasets stay outside version control via `data/` and generated private runs via `runs/`. The manifest audit rejects structural leaks but cannot validate the meaning of manually assigned batch groups or detect all near-duplicates. Do not publish private run folders that contain sensitive sample IDs or paths.
