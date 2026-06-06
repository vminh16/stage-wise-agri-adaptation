"""Minimal DINOv3 adapter for agricultural recognition experiments."""

import timm


DINO_MODEL_NAME = "vit_small_patch16_dinov3.lvd1689m"


def create_dinov3_encoder(pretrained=True):
    """Create a feature-only DINOv3 ViT-S/16 encoder."""
    return timm.create_model(
        DINO_MODEL_NAME,
        pretrained=pretrained,
        num_classes=0,
    )


def create_dinov3_eval_transform(encoder):
    """Build model-native deterministic preprocessing for comparable splits."""
    data_config = timm.data.resolve_model_data_config(encoder)
    return timm.data.create_transform(**data_config, is_training=False)


def split_dinov3_muon_params(encoder):
    """Partition hidden transformer matrices from AdamW fallback parameters."""
    muon_params = []
    fallback_params = []

    for name, parameter in encoder.named_parameters():
        if name.startswith("blocks.") and parameter.ndim >= 2:
            muon_params.append(parameter)
        else:
            fallback_params.append(parameter)

    muon_ids = {id(parameter) for parameter in muon_params}
    fallback_ids = {id(parameter) for parameter in fallback_params}
    all_ids = {id(parameter) for parameter in encoder.parameters()}

    if muon_ids & fallback_ids:
        raise RuntimeError("DINOv3 Muon parameter groups overlap")
    if muon_ids | fallback_ids != all_ids:
        raise RuntimeError("DINOv3 Muon parameter groups are incomplete")

    return muon_params, fallback_params
