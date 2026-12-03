# Severstal Steel Defect Detection

## Dataset inventory

- Training images: 12,568
- Official test images: 5,506
- Image dimensions: 256 x 1600 x 3
- Normal training images: 5,902
- Defective training images: 6,666
- Defect annotations: 7,095
- Annotation format: Run-Length Encoding (RLE)

## Defect distribution

| Class | Images | Median coverage | Mean coverage |
|---|---:|---:|---:|
| 1 | 897 | 0.81% | 1.06% |
| 2 | 247 | 0.72% | 0.82% |
| 3 | 5150 | 2.92% | 6.22% |
| 4 | 801 | 6.19% | 8.39% |

## Integrity checks

- Missing annotated images: 0
- Corrupted images: 0
- Invalid RLE annotations: 0
- Unexpected classes: 0

## Main challenges

- Severe class imbalance.
- Small and sparse surface defects.
- High spatial resolution requirements.
- Multiple defect classes per image.

## Dataset splitting

Iterative multilabel stratification with seed 42.

- Training: 70%
- Validation: 15%
- Internal testing: 15%

Splits are performed before patch extraction.

Source image identifiers are mutually exclusive
across partitions. Production batch identifiers
are unavailable, so batch-level independence
cannot be guaranteed.

The official competition test set is excluded
from supervised internal evaluation.

## Source

https://www.kaggle.com/competitions/severstal-steel-defect-detection

Dataset files are not redistributed in this repository.
