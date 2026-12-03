#!/usr/bin/env bash

set -euo pipefail

export PYTHONPATH=.

echo "=== V4-A: NORMALIZED CORESET ==="

python -u training/train_patchcore.py \
    --gpu 0 \
    --batch-size 4 \
    --patches-per-image 128 \
    --bank-size 16384 \
    --embedding-dim 128 \
    --feature-layers l23 \
    --normalize-embeddings \
    --experiment patchcore_v4a

echo "=== V4-B: SHALLOW FEATURES ==="

python -u training/train_patchcore.py \
    --gpu 0 \
    --batch-size 4 \
    --patches-per-image 128 \
    --bank-size 16384 \
    --embedding-dim 128 \
    --feature-layers l12 \
    --normalize-embeddings \
    --experiment patchcore_v4b

echo "=== V4-C: SHALLOW FEATURES + 512 DIM ==="

python -u training/train_patchcore.py \
    --gpu 0 \
    --batch-size 4 \
    --patches-per-image 128 \
    --bank-size 16384 \
    --embedding-dim 512 \
    --feature-layers l12 \
    --normalize-embeddings \
    --experiment patchcore_v4c

echo "=== VALIDATION ABLATION ==="

python -u evaluation/ablation_patchcore_v4.py \
    --gpu 0

echo "=== ALL EXPERIMENTS FINISHED ==="
