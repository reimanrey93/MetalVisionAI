"""Image and mask transformations."""

import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_transforms(training=False):

    transforms = []

    if training:
        transforms.extend([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),

            A.RandomBrightnessContrast(
                brightness_limit=0.15,
                contrast_limit=0.15,
                p=0.3
            ),
        ])

    transforms.extend([
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            max_pixel_value=255.0
        ),

        ToTensorV2(transpose_mask=True)
    ])

    return A.Compose(transforms)
