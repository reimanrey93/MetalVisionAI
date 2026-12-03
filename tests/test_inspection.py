import numpy as np

from src.analytics.inspection import inspect_probabilities


def test_normal_image():

    probs = np.zeros((4, 16, 16))

    result = inspect_probabilities(
        probs, [0.5] * 4, [16] * 4
    )

    assert result["decision"] == "PASS"


def test_defective_image():

    probs = np.zeros((4, 16, 16))
    probs[0, :8, :8] = 0.95

    result = inspect_probabilities(
        probs, [0.5] * 4, [16] * 4
    )

    assert result["decision"] == "REJECT"
    assert result["defects"][0]["class_id"] == 1
    assert result["defects"][0]["area_pixels"] == 64


def test_small_false_detection():

    probs = np.zeros((4, 16, 16))
    probs[0, 0, 0] = 0.95

    result = inspect_probabilities(
        probs, [0.5] * 4, [16] * 4
    )

    assert result["decision"] == "PASS"


def test_multiple_defect_classes():

    probs = np.zeros((4, 16, 16))
    probs[0, :8, :8] = 0.95
    probs[2, :8, :8] = 0.95

    result = inspect_probabilities(
        probs, [0.5] * 4, [16] * 4
    )

    assert result["decision"] == "REJECT"
    assert result["detected_classes"] == 2
