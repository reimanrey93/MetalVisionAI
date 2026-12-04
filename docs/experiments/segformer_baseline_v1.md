# SegFormer MiT-B2 Baseline V1

## Architecture

- Model: SegFormer
- Encoder: MiT-B2
- Parameters: 24,723,140
- Input resolution: 256 x 1600
- Output channels: 4
- Training GPU: NVIDIA RTX A5000
- Evaluation GPU: NVIDIA RTX 3090

## Training

- Batch size: 4
- Learning rate: 0.0001
- Completed epochs: 67
- Best epoch: 52
- Early stopping: 15 epochs
- Training and validation time: 5.77 hours

## Segmentation results

| Metric | U-Net | SegFormer |
|---|---:|---:|
| Validation Dice | 0.66006 | 0.72072 |
| Validation IoU | 0.49867 | 0.56826 |
| Validation Precision | 0.68090 | 0.74666 |
| Validation Recall | 0.64466 | 0.69871 |
| Class 1 Dice | 0.56137 | 0.64469 |
| Class 2 Dice | 0.59321 | 0.65442 |
| Class 3 Dice | 0.71969 | 0.78523 |
| Class 4 Dice | 0.76596 | 0.79853 |

## Industrial calibration

Calibration performed exclusively on validation
using class-level image F2-score.

| Class | Threshold | Minimum area |
|---|---:|---:|
| 1 | 0.50 | 64 |
| 2 | 0.70 | 512 |
| 3 | 0.20 | 1 |
| 4 | 0.40 | 512 |

## Industrial test results

Test dataset: 1,886 images.

| Metric | U-Net | SegFormer |
|---|---:|---:|
| Accuracy | 0.94274 | 0.97455 |
| Precision | 0.91612 | 0.96217 |
| Recall | 0.98202 | 0.99101 |
| Specificity | 0.89831 | 0.95593 |
| F1 | 0.94793 | 0.97638 |
| F2 | 0.96809 | 0.98510 |
| True positives | 983 | 992 |
| True negatives | 795 | 846 |
| False positives | 90 | 39 |
| False negatives | 18 | 9 |

## Conclusions

- Relative macro Dice improvement: 9.19%.
- False rejections reduced by 56.67%.
- Missed defective images reduced by 50%.
- Total inspection errors reduced by 55.56%.
- Parameter count increased by only 1.17%.

SegFormer is the strongest supervised model
evaluated in MetalVisionAI to date.

Inference latency must be benchmarked under
identical hardware and deployment conditions.

Results are based on the Severstal dataset
and do not establish performance on unseen
industrial production lines.
