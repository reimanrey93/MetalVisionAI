"""Streaming segmentation metrics."""

import torch


class SegmentationMetrics:

    def __init__(self, num_classes=4, threshold=0.5):

        self.threshold = threshold

        self.tp = torch.zeros(
            num_classes, dtype=torch.float64
        )

        self.fp = torch.zeros_like(self.tp)
        self.fn = torch.zeros_like(self.tp)
        self.tn = torch.zeros_like(self.tp)

    @torch.no_grad()
    def update(self, logits, targets):

        predictions = (
            torch.sigmoid(logits.float())
            >= self.threshold
        )

        targets = targets > 0.5

        dims = (0, 2, 3)

        self.tp += (
            predictions & targets
        ).sum(dim=dims).cpu()

        self.fp += (
            predictions & ~targets
        ).sum(dim=dims).cpu()

        self.fn += (
            ~predictions & targets
        ).sum(dim=dims).cpu()

        self.tn += (
            ~predictions & ~targets
        ).sum(dim=dims).cpu()

    def compute(self):

        eps = 1e-8

        precision = self.tp / (
            self.tp + self.fp + eps
        )

        recall = self.tp / (
            self.tp + self.fn + eps
        )

        dice = 2 * self.tp / (
            2 * self.tp + self.fp + self.fn + eps
        )

        iou = self.tp / (
            self.tp + self.fp + self.fn + eps
        )

        accuracy = (self.tp + self.tn) / (
            self.tp + self.tn +
            self.fp + self.fn + eps
        )

        result = {
            "macro_dice": float(dice.mean()),
            "macro_iou": float(iou.mean()),
            "macro_precision": float(precision.mean()),
            "macro_recall": float(recall.mean()),
            "macro_accuracy": float(accuracy.mean())
        }

        for i in range(len(self.tp)):

            prefix = f"class_{i+1}"

            result[f"{prefix}_dice"] = float(dice[i])
            result[f"{prefix}_iou"] = float(iou[i])

            result[f"{prefix}_precision"] = (
                float(precision[i])
            )

            result[f"{prefix}_recall"] = (
                float(recall[i])
            )

        return result
