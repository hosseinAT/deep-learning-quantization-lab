# Recorded experiments

Data: **procedural synthetic only**. Seeds: `[7, 17, 27]`. Measurement recorded: `2026-11-24T19:22:43.493615+00:00`.

| Variant | Bits | Accuracy (mean ± SD) | Recall | Max fake/integer difference | Packed NPZ bytes |
|---|---|---|---|---|---|
| fp32 | — | 0.9349 ± 0.0119 | 0.8698 | — | — |
| fp32_matched_finetune | — | 0.9349 ± 0.0119 | 0.8698 | — | — |
| ptq | 4 | 0.9193 ± 0.0325 | 0.9219 | 1.91e-06 | 3806 |
| qat | 4 | 0.9349 ± 0.0119 | 0.8698 | 9.54e-07 | 3807 |
| ptq | 6 | 0.9375 ± 0.0156 | 0.8750 | 1.91e-06 | 4315 |
| qat | 6 | 0.9349 ± 0.0119 | 0.8698 | 1.91e-06 | 4317 |
| ptq | 8 | 0.9349 ± 0.0119 | 0.8698 | 1.91e-06 | 4737 |
| qat | 8 | 0.9375 ± 0.0135 | 0.8750 | 9.54e-07 | 4733 |

![Aggregate results](summary.png)

PTQ and QAT start from the same FP32 checkpoint. QAT and the FP32 control receive the same additional updates and sample order. Activation observers are frozen before QAT. Calibration is independent of test data. INT4/6/8 refer to simulated numeric formats and actual packed weight storage. Timings include float preprocessing, unpacked int64 reference accumulation and float output rescaling; they are not native INT8 deployment measurements. NPZ sizes include compression and container overhead.

## Reproduction record

The complete configuration, data audit, runtime versions, source SHA-256, raw per-run metrics and available per-image CSVs are retained beside this report. CPU batch size, warm-up and repeat counts are stored with each timing. A source digest identifies the package Python files used for the recorded run. Model checkpoints contain tensors and inference metadata; optimizer state is intentionally omitted.

## Practical limits

Procedural defects have a narrow appearance distribution and exact generated masks. High scores on this generator do not establish performance on real materials, cameras, lighting, unseen defect types or production batches. Test images were used for the reported comparisons; choose any future production model using a separate validation protocol and reserve another untouched real test set.
