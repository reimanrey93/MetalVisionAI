# PatchCore Baseline V1

## Configuration

- Backbone: WideResNet50-2
- Feature layers: Layer 2 and Layer 3
- Normal training images: 4,131
- Candidate embeddings: 66,096
- Memory bank: 4,096 embeddings
- Embedding dimension: 128
- Training time: 41.74 seconds

## Test results

- AUROC: 0.4807
- Average precision: 0.4995
- Recall: 99.40%
- Precision: 53.44%
- Accuracy: 53.71%
- False rejection rate: 97.97%

## Conclusions

The initial configuration failed to discriminate
normal and defective steel surfaces.

High recall was achieved by rejecting almost
all images, including normal samples.

Potential limitations include aggressive
patch sampling, feature compression, spatial
resolution loss and maximum-based anomaly scoring.

Further ablation experiments will be performed
using the validation split.
