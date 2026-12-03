"""Run-length encoding utilities for Severstal masks."""

import numpy as np


def decode_rle(rle, height=256, width=1600):
    """Decode a one-based, column-major RLE mask."""

    mask = np.zeros(height * width, dtype=np.uint8)

    if rle is None or not str(rle).strip():
        return mask.reshape((height, width), order="F")

    if str(rle).lower() == "nan":
        return mask.reshape((height, width), order="F")

    values = np.asarray(str(rle).split(), dtype=np.int64)

    if len(values) % 2 != 0:
        raise ValueError("Invalid RLE length")

    starts = values[0::2] - 1
    lengths = values[1::2]
    ends = starts + lengths

    if (
        np.any(starts < 0)
        or np.any(lengths <= 0)
        or np.any(ends > height * width)
        or np.any(starts[1:] < ends[:-1])
    ):
        raise ValueError("Invalid RLE coordinates")

    for start, end in zip(starts, ends):
        mask[start:end] = 1

    return mask.reshape((height, width), order="F")


def encode_rle(mask):
    """Encode a binary mask using column-major RLE."""

    pixels = (mask > 0).astype(np.uint8).flatten(order="F")
    pixels = np.concatenate(([0], pixels, [0]))

    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]

    return " ".join(map(str, runs))
