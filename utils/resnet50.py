"""Minimal TorchVision ResNet50 adapter for recognition experiments."""

import torch.nn as nn
from PIL import Image, ImageOps
from torchvision.models import ResNet50_Weights, resnet50


RESNET50_MODEL_NAME = "torchvision_resnet50_imagenet1k_v2"


class ResNet50Encoder(nn.Module):
    """ResNet50 feature encoder that returns the pre-classifier embedding."""

    def __init__(self, weights=None):
        super().__init__()
        self.backbone = resnet50(weights=weights)
        self.num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

    def forward(self, inputs):
        return self.backbone(inputs)


def create_resnet50_encoder(pretrained=True):
    """Create a ResNet50 encoder with the final classifier removed."""
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    return ResNet50Encoder(weights=weights)


def create_resnet50_eval_transform():
    """Build the official ImageNet V2 preprocessing transform."""
    return ResNet50_Weights.IMAGENET1K_V2.transforms()


def load_resnet50_image(path, max_source_side=2048):
    """Load one image with bounded source dimensions before RGB conversion."""
    if max_source_side <= 0:
        raise ValueError("max_source_side must be positive")

    with Image.open(path) as image:
        image.draft("RGB", (max_source_side, max_source_side))
        if max(image.size) > max_source_side:
            image.thumbnail(
                (max_source_side, max_source_side),
                Image.Resampling.BILINEAR,
            )
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")


class ResNet50ImageLoader:
    """Pickle-safe image loader for Windows DataLoader workers."""

    def __init__(self, max_source_side=2048):
        if max_source_side <= 0:
            raise ValueError("max_source_side must be positive")
        self.max_source_side = max_source_side

    def __call__(self, path):
        return load_resnet50_image(path, self.max_source_side)


def split_resnet50_muon_params(encoder):
    """Partition ResNet50 backbone matrices from AdamW fallback parameters."""
    muon_params = []
    fallback_params = []

    for _, parameter in encoder.named_parameters():
        if parameter.ndim >= 2:
            muon_params.append(parameter)
        else:
            fallback_params.append(parameter)

    muon_ids = {id(parameter) for parameter in muon_params}
    fallback_ids = {id(parameter) for parameter in fallback_params}
    all_ids = {id(parameter) for parameter in encoder.parameters()}

    if muon_ids & fallback_ids:
        raise RuntimeError("ResNet50 Muon parameter groups overlap")
    if muon_ids | fallback_ids != all_ids:
        raise RuntimeError("ResNet50 Muon parameter groups are incomplete")

    return muon_params, fallback_params
