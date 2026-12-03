"""SegFormer architecture for multilabel defect segmentation."""

import segmentation_models_pytorch as smp


def build_segformer(config, pretrained=True):

    return smp.Segformer(
        encoder_name=config["encoder"],

        encoder_weights=(
            config["encoder_weights"]
            if pretrained else None
        ),

        in_channels=3,
        classes=4,

        activation=None
    )
