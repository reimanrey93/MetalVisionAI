# Industrial Inspection Evaluation V1

## Internal test set

- Total images: 1,886
- Defective images: 1,001
- Normal images: 885
- Calibration performed exclusively on validation.

## Calibrated results

| Metric | Value |
|---|---:|
| Accuracy | 94.27% |
| Precision | 91.61% |
| Recall | 98.20% |
| F1-score | 0.9479 |
| F2-score | 0.9681 |
| False acceptance rate | 1.80% |
| False rejection rate | 10.17% |

## Confusion matrix

- True positives: 983
- True negatives: 795
- False positives: 90
- False negatives: 18

Calibration reduced false rejections from 108
to 90 while increasing missed defective images
from 16 to 18.

## Limitations

Metrics are measured per image, not per physical
part or steel coil.

The production simulator replays independent
static images. It is not a recording of a real
production line and cannot validate temporal
tracking performance.

The system is a research and engineering
prototype, not a certified industrial
quality-control system.
