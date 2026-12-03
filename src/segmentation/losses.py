"""Loss functions for imbalanced multilabel segmentation."""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


def calculate_class_weights(
    annotations_file,
    split_file,
    height=256,
    width=1600,
    max_weight=30.0
):

    samples = pd.read_csv(split_file)

    annotations = pd.read_csv(annotations_file)
    annotations = annotations.dropna(
        subset=["EncodedPixels"]
    )

    annotations = annotations[
        annotations["ImageId"].isin(
            samples["image_id"]
        )
    ]

    positive_pixels = np.zeros(4, dtype=np.float64)

    for row in annotations.itertuples(index=False):

        values = np.asarray(
            str(row.EncodedPixels).split(),
            dtype=np.int64
        )

        positive_pixels[int(row.ClassId) - 1] += (
            values[1::2].sum()
        )

    total_pixels = len(samples) * height * width

    negative_pixels = total_pixels - positive_pixels

    weights = np.sqrt(
        negative_pixels /
        np.maximum(positive_pixels, 1)
    )

    weights = np.clip(weights, 1, max_weight)

    return torch.tensor(
        weights,
        dtype=torch.float32
    )


class WeightedBCEDiceLoss(nn.Module):

    def __init__(
        self,
        pos_weights,
        bce_weight=0.5,
        dice_weight=0.5,
        eps=1e-6
    ):

        super().__init__()

        self.register_buffer(
            "pos_weights",
            pos_weights.reshape(1, -1, 1, 1)
        )

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.eps = eps

    def forward(self, logits, targets):

        logits = logits.float()
        targets = targets.float()

        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.pos_weights
        )

        probabilities = torch.sigmoid(logits)

        dims = (0, 2, 3)

        intersection = (
            probabilities * targets
        ).sum(dim=dims)

        denominator = (
            probabilities.sum(dim=dims)
            + targets.sum(dim=dims)
        )

        dice = (
            2.0 * intersection + self.eps
        ) / (
            denominator + self.eps
        )

        # BCE handles classes absent from the batch.
        present = targets.sum(dim=dims) > 0

        if present.any():
            dice_loss = 1.0 - dice[present].mean()
        else:
            dice_loss = logits.sum() * 0.0

        return (
            self.bce_weight * bce
            + self.dice_weight * dice_loss
        )
