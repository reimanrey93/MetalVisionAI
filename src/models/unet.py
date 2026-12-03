"""U-Net baseline for multilabel steel defect segmentation."""

import segmentation_models_pytorch as smp


def build_unet(config, pretrained=True):

    return smp.Unet(
        encoder_name=config["encoder"],
        encoder_weights=(
            config["encoder_weights"]
            if pretrained else None
        ),
        in_channels=3,
        classes=4,
        activation=None
    )
