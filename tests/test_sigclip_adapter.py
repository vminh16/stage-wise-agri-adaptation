import unittest

import torch
import torch.nn as nn

from utils.sigclip import (
    SIGCLIP_PROMPT_TEMPLATE,
    SigclipEncoderAdapter,
    clean_sigclip_label,
    lock_sigclip_text_tower,
    split_sigclip_muon_params,
    tokenize_sigclip_prompts,
)


class Output:
    def __init__(self, pooler_output):
        self.pooler_output = pooler_output


class TinyTextModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)

    def forward(self, input_ids, attention_mask=None):
        del attention_mask
        return Output(self.proj(input_ids.float()))


class TinyVisionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = nn.Linear(4, 4)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([nn.Linear(4, 4)])
        self.norm = nn.LayerNorm(4)

    def forward(self, pixel_values, interpolate_pos_encoding=False):
        del interpolate_pos_encoding
        hidden = self.embeddings(pixel_values)
        hidden = self.encoder.layers[0](hidden)
        return Output(self.norm(hidden))


class TinySigclipModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_model = TinyTextModel()
        self.vision_model = TinyVisionModel()
        self.logit_scale = nn.Parameter(torch.ones(1))
        self.logit_bias = nn.Parameter(torch.zeros(1))

    def get_image_features(self, pixel_values, interpolate_pos_encoding=False):
        return self.vision_model(pixel_values, interpolate_pos_encoding)

    def get_text_features(self, input_ids, attention_mask=None):
        return self.text_model(input_ids, attention_mask)


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, texts, padding, return_tensors):
        self.calls.append(
            {
                "texts": list(texts),
                "padding": padding,
                "return_tensors": return_tensors,
            }
        )
        return {
            "input_ids": torch.ones(len(texts), 4, dtype=torch.long),
            "attention_mask": torch.ones(len(texts), 4, dtype=torch.long),
        }


class TestSigclipAdapter(unittest.TestCase):
    def test_adapter_returns_l2_normalized_image_and_text_features(self):
        adapter = SigclipEncoderAdapter(TinySigclipModel())
        images = torch.randn(3, 4)
        tokens = {
            "input_ids": torch.ones(3, 4, dtype=torch.long),
            "attention_mask": torch.ones(3, 4, dtype=torch.long),
        }

        image_features = adapter.encode_image(images)
        text_features = adapter.encode_text(tokens)

        self.assertEqual(image_features.shape, (3, adapter.num_features))
        self.assertTrue(torch.allclose(image_features.norm(dim=-1), torch.ones(3), atol=1e-5))
        self.assertTrue(torch.allclose(text_features.norm(dim=-1), torch.ones(3), atol=1e-5))

    def test_lock_sigclip_text_tower_freezes_text_and_logits_only(self):
        adapter = SigclipEncoderAdapter(TinySigclipModel())
        lock_sigclip_text_tower(adapter)

        self.assertFalse(any(parameter.requires_grad for parameter in adapter.model.text_model.parameters()))
        self.assertFalse(adapter.model.logit_scale.requires_grad)
        self.assertFalse(adapter.model.logit_bias.requires_grad)
        self.assertTrue(any(parameter.requires_grad for parameter in adapter.model.vision_model.parameters()))

    def test_tokenize_prompts_uses_official_sigclip_padding_contract(self):
        tokenizer = FakeTokenizer()

        tokens = tokenize_sigclip_prompts(
            ["newzealand_apple", "red-grape"],
            tokenizer,
            prompt_template=SIGCLIP_PROMPT_TEMPLATE,
        )

        self.assertEqual(tokens["input_ids"].shape, (2, 4))
        self.assertEqual(tokenizer.calls[0]["padding"], "max_length")
        self.assertEqual(tokenizer.calls[0]["return_tensors"], "pt")
        self.assertEqual(
            tokenizer.calls[0]["texts"],
            [
                "This is a photo of newzealand apple.",
                "This is a photo of red grape.",
            ],
        )

    def test_split_sigclip_muon_params_is_complete_and_disjoint(self):
        adapter = SigclipEncoderAdapter(TinySigclipModel())
        lock_sigclip_text_tower(adapter)
        muon_params, fallback_params = split_sigclip_muon_params(adapter)

        self.assertTrue(muon_params)
        muon_ids = {id(parameter) for parameter in muon_params}
        fallback_ids = {id(parameter) for parameter in fallback_params}
        trainable_ids = {
            id(parameter)
            for parameter in adapter.parameters()
            if parameter.requires_grad
        }

        self.assertFalse(muon_ids & fallback_ids)
        self.assertEqual(muon_ids | fallback_ids, trainable_ids)
        self.assertEqual(clean_sigclip_label("golden-apple_state"), "golden apple state")


if __name__ == "__main__":
    unittest.main()
