"""Industrial inspection decision engine."""

import numpy as np


def inspect_probabilities(
    probabilities,
    thresholds,
    min_areas
):
    probabilities = np.asarray(probabilities)

    if probabilities.ndim != 3:
        raise ValueError("Expected probabilities with shape C,H,W")

    if len(thresholds) != probabilities.shape[0]:
        raise ValueError("Invalid number of thresholds")

    if len(min_areas) != probabilities.shape[0]:
        raise ValueError("Invalid number of minimum areas")

    defects = []
    output_masks = np.zeros_like(
        probabilities, dtype=np.uint8
    )

    height, width = probabilities.shape[1:]

    for c in range(probabilities.shape[0]):

        mask = probabilities[c] >= thresholds[c]

        area = int(mask.sum())

        if area < min_areas[c]:
            continue

        output_masks[c] = mask.astype(np.uint8)

        defects.append({
            "class_id": c + 1,
            "area_pixels": area,
            "area_percentage": (
                100.0 * area / (height * width)
            ),
            "mean_confidence": float(
                probabilities[c][mask].mean()
            ),
            "max_confidence": float(
                probabilities[c][mask].max()
            )
        })

    return {
        "decision": "REJECT" if defects else "PASS",
        "defective": bool(defects),
        "detected_classes": len(defects),
        "defects": defects,
        "masks": output_masks
    }
