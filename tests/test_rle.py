import numpy as np
import pytest

from src.data.rle import decode_rle, encode_rle


def test_empty_mask():
    mask = decode_rle(None, 8, 16)
    assert mask.shape == (8, 16)
    assert mask.sum() == 0


def test_single_pixel():
    mask = decode_rle("1 1", 8, 16)
    assert mask[0, 0] == 1
    assert mask.sum() == 1


def test_column_major_order():
    mask = decode_rle("9 1", 8, 16)
    assert mask[0, 1] == 1


def test_round_trip():
    rng = np.random.default_rng(42)
    mask = rng.integers(
        0, 2, size=(256, 1600), dtype=np.uint8
    )

    encoded = encode_rle(mask)
    decoded = decode_rle(encoded)

    np.testing.assert_array_equal(mask, decoded)


@pytest.mark.parametrize(
    "rle",
    ["1", "0 1", "1 -2", "129 1", "1 5 3 2"]
)
def test_invalid_rle(rle):
    with pytest.raises(ValueError):
        decode_rle(rle, 8, 16)
