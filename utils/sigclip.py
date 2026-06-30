"""Minimal SigLIP adapter for CLIP-family recognition experiments."""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


SIGCLIP_MODEL_NAME = "google/siglip-base-patch16-224"
SIGCLIP_PROMPT_TEMPLATE = "This is a photo of {label}."


def clean_sigclip_label(label: str) -> str:
    """Convert folder-style labels into readable prompt labels."""
    return str(label).replace("_", " ").replace("-", " ")


def _pooler_output(outputs):
    if hasattr(outputs, "pooler_output"):
        return outputs.pooler_output
    if torch.is_tensor(outputs):
        return outputs
    if isinstance(outputs, (tuple, list)) and outputs:
        if len(outputs) > 1 and torch.is_tensor(outputs[1]):
            return outputs[1]
        if torch.is_tensor(outputs[0]):
            return outputs[0]
    raise TypeError("SigLIP output does not contain a tensor pooler output")


def _to_device(batch, device):
    return {
        key: value.to(device)
        for key, value in batch.items()
    }


class SigclipImageTransform:
    """PIL-to-tensor transform backed by the Hugging Face image processor."""

    def __init__(self, image_processor):
        self.image_processor = image_processor

    def __call__(self, image):
        encoded = self.image_processor(images=image, return_tensors="pt")
        return encoded["pixel_values"].squeeze(0)


class SigclipEncoderAdapter(nn.Module):
    """Normalize the Hugging Face SigLIP API to the repo's encoder contract."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        if hasattr(model, "config"):
            self.num_features = int(model.config.vision_config.hidden_size)
        else:
            self.num_features = self._infer_num_features()

    def _infer_num_features(self):
        for parameter in self.model.vision_model.parameters():
            if parameter.ndim >= 2:
                return int(parameter.shape[0])
        raise ValueError("Cannot infer SigLIP feature dimension")

    def encode_image(self, pixel_values):
        outputs = self.model.get_image_features(pixel_values=pixel_values)
        return F.normalize(_pooler_output(outputs), dim=-1)

    def encode_text(self, tokenized_batch):
        outputs = self.model.get_text_features(**tokenized_batch)
        return F.normalize(_pooler_output(outputs), dim=-1)

    def forward(self, pixel_values):
        return self.encode_image(pixel_values)


def load_pretrained_sigclip(model_name=SIGCLIP_MODEL_NAME, device="cuda", local_files_only=False):
    """Load a pretrained SigLIP model, image transform, and tokenizer."""
    try:
        from transformers import AutoModel, AutoProcessor
    except ImportError as exc:
        raise ImportError(
            "SigCLIP experiments require transformers. Install requirements.txt in the swat environment."
        ) from exc

    model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
    processor = AutoProcessor.from_pretrained(model_name, local_files_only=local_files_only)
    model.float().to(device)
    return SigclipEncoderAdapter(model), SigclipImageTransform(processor.image_processor), processor.tokenizer


def tokenize_sigclip_prompts(
    classes: Iterable[str],
    tokenizer,
    prompt_template=SIGCLIP_PROMPT_TEMPLATE,
):
    """Tokenize class prompts with SigLIP's max-length padding contract."""
    prompts = [
        prompt_template.format(label=clean_sigclip_label(label))
        for label in classes
    ]
    return tokenizer(prompts, padding="max_length", return_tensors="pt")


def lock_sigclip_text_tower(encoder):
    """Freeze SigLIP's text tower and scalar logit calibration parameters."""
    model = encoder.model if hasattr(encoder, "model") else encoder
    for parameter in model.text_model.parameters():
        parameter.requires_grad = False
    if hasattr(model, "logit_scale"):
        model.logit_scale.requires_grad = False
    if hasattr(model, "logit_bias"):
        model.logit_bias.requires_grad = False


def extract_sigclip_text_weights(
    encoder,
    classes,
    tokenizer,
    device,
    prompt_template=SIGCLIP_PROMPT_TEMPLATE,
):
    """Build normalized text classifier weights from SigLIP prompts."""
    tokenized = tokenize_sigclip_prompts(
        classes,
        tokenizer,
        prompt_template=prompt_template,
    )
    tokenized = _to_device(tokenized, device)
    encoder.eval()
    with torch.no_grad():
        return encoder.encode_text(tokenized).detach()


def split_sigclip_muon_params(encoder):
    """Partition trainable SigLIP vision transformer matrices for Muon."""
    muon_params = []
    fallback_params = []

    for name, parameter in encoder.named_parameters():
        if not parameter.requires_grad:
            continue
        is_vision_transformer_matrix = (
            "vision_model.encoder.layers." in name
            and parameter.ndim >= 2
        )
        if is_vision_transformer_matrix:
            muon_params.append(parameter)
        else:
            fallback_params.append(parameter)

    muon_ids = {id(parameter) for parameter in muon_params}
    fallback_ids = {id(parameter) for parameter in fallback_params}
    trainable_ids = {
        id(parameter)
        for parameter in encoder.parameters()
        if parameter.requires_grad
    }

    if muon_ids & fallback_ids:
        raise RuntimeError("SigLIP Muon parameter groups overlap")
    if muon_ids | fallback_ids != trainable_ids:
        raise RuntimeError("SigLIP Muon parameter groups are incomplete")

    return muon_params, fallback_params
