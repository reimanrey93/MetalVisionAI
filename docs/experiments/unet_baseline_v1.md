# U-Net ResNet34 — Baseline V1

## Experimental configuration

- Architecture: U-Net
- Encoder: ResNet34
- Pretraining: ImageNet
- Input resolution: 256 x 1600
- Output channels: 4
- Parameters: 24,436,804
- Training samples: 8,804
- Validation samples: 1,878
- Internal test samples: 1,886
- Batch size: 4
- Maximum epochs: 100
- Completed epochs: 61
- Best epoch: 46
- Optimizer: AdamW
- Loss: Weighted BCE + Dice
- Mixed precision: FP16
- GPU: NVIDIA RTX 3090

## Validation results

| Class | Dice | IoU | Precision | Recall |
|---|---:|---:|---:|---:|
| 1 | 0.561367 | 0.390208 | 0.613262 | 0.517569 |
| 2 | 0.593214 | 0.421680 | 0.553952 | 0.638466 |
| 3 | 0.719689 | 0.562121 | 0.773308 | 0.673024 |
| 4 | 0.765955 | 0.620686 | 0.783079 | 0.749564 |
| Macro | 0.660056 | 0.498674 | 0.680900 | 0.644656 |

## Computational performance

- Training and validation time: 2.742 hours
- Mean training throughput: 59.22 images/s
- Mean validation throughput: 143.17 images/s
- Peak allocated GPU memory: 3453.01 MiB

Validation throughput is measured using batches
and does not represent real-time video FPS.

## Observations

- Significant training-validation performance gap.
- Classes 1 and 2 remain the most challenging.
- Small defects and class imbalance affect segmentation.
- The baseline preserves the original image resolution.
- Early stopping was triggered after 61 epochs.

## Pending evaluation

- Independent internal test evaluation.
- Class-specific threshold calibration.
- Image-level industrial acceptance metrics.
- Single-image inference latency.
- ONNX and TensorRT benchmarks.

The internal test set has not yet been used
for final model evaluation.
