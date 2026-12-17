"""Unit tests for SDXL long-prompt chunking and A1111 attention weighting."""

from __future__ import annotations

import os
import sys
import types
import unittest

import torch

sys.path.insert(0, os.path.dirname(__file__))
from prompt_encoder import _apply_token_weights, encode_sdxl_prompts, parse_prompt_attention


class _MockTokenized:
    def __init__(self, input_ids: list[int]) -> None:
        self.input_ids = input_ids


class _MockTokenizer:
    bos_token_id = 49406
    eos_token_id = 49407
    pad_token_id = 49407

    def __call__(self, text: str, truncation: bool = False, add_special_tokens: bool = False):
        words = [w for w in text.replace(",", " , ").split() if w]
        ids = [100 + (abs(hash(w)) % 1000) for w in words]
        return _MockTokenized(ids)


class _MockEncoder:
    def __init__(self, hidden_dim: int, pooled_dim: int | None = None) -> None:
        self.hidden_dim = hidden_dim
        self.pooled_dim = pooled_dim
        self.device = torch.device("cpu")

    def __call__(self, input_ids: torch.Tensor, output_hidden_states: bool = True):
        batch, seq = input_ids.shape
        base = input_ids.to(torch.float32).unsqueeze(-1).repeat(1, 1, self.hidden_dim) / 1000.0
        pooled = (
            torch.ones((batch, self.pooled_dim), dtype=torch.float32)
            if self.pooled_dim
            else torch.zeros((batch, self.hidden_dim), dtype=torch.float32)
        )
        return types.SimpleNamespace(
            hidden_states=(base, base),
            __getitem__=lambda _self, idx: pooled if idx == 0 else base,
        )


class _MockEncoderWithGetItem(_MockEncoder):
    def __init__(self, hidden_dim: int, pooled_dim: int | None = None, out_dtype=torch.float32) -> None:
        super().__init__(hidden_dim, pooled_dim)
        self.out_dtype = out_dtype

    def __call__(self, input_ids: torch.Tensor, output_hidden_states: bool = True):
        batch, seq = input_ids.shape
        base = input_ids.to(self.out_dtype).unsqueeze(-1).repeat(1, 1, self.hidden_dim) / 1000.0
        pooled = torch.ones((batch, self.pooled_dim or self.hidden_dim), dtype=self.out_dtype)

        class _Out:
            def __init__(self, h, p):
                self.hidden_states = (h, h)
                self._p = p

            def __getitem__(self, idx):
                if idx == 0:
                    return self._p
                raise IndexError(idx)

        return _Out(base, pooled)


class PromptEncoderTests(unittest.TestCase):
    def test_parse_prompt_attention_variants(self) -> None:
        parsed = parse_prompt_attention("raw photo, (octane render, anime:1.3), ((sharp)), [blurry]")
        self.assertEqual(parsed[0], ("raw photo, ", 1.0))
        self.assertEqual(parsed[1][0], "octane render, anime")
        self.assertAlmostEqual(parsed[1][1], 1.3, places=4)
        self.assertEqual(parsed[3][0], "sharp")
        self.assertAlmostEqual(parsed[3][1], 1.21, places=4)
        self.assertEqual(parsed[5][0], "blurry")
        self.assertAlmostEqual(parsed[5][1], 1.0 / 1.1, places=4)

    def test_parse_escaped_and_break(self) -> None:
        parsed = parse_prompt_attention(r"escaped \(paren\) BREAK second chunk")
        self.assertEqual(parsed[0], ("escaped (paren)", 1.0))
        self.assertEqual(parsed[1], ("BREAK", -1.0))
        self.assertEqual(parsed[2], ("second chunk", 1.0))

    def test_encode_sdxl_prompts_long_chunking_and_alignment(self) -> None:
        pipe = types.SimpleNamespace(
            tokenizer=_MockTokenizer(),
            tokenizer_2=_MockTokenizer(),
            text_encoder=_MockEncoderWithGetItem(768),
            text_encoder_2=_MockEncoderWithGetItem(1280, 1280),
            unet=types.SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32),
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        long_prompt = " ".join(f"word{i}" for i in range(120)) + ", (anatomy:1.4)"
        short_neg = "(bad hands:1.4)"

        out = encode_sdxl_prompts(pipe, long_prompt, short_neg)
        self.assertEqual(out["prompt_embeds"].shape, (1, 154, 2048))
        self.assertEqual(out["negative_prompt_embeds"].shape, (1, 154, 2048))
        self.assertEqual(out["pooled_prompt_embeds"].shape, (1, 1280))
        self.assertEqual(out["negative_pooled_prompt_embeds"].shape, (1, 1280))
        self.assertFalse(out["prompt_embeds"].is_inference())
        self.assertFalse(out["pooled_prompt_embeds"].is_inference())

        unweighted = encode_sdxl_prompts(pipe, "anatomy", "bad hands")
        weighted = encode_sdxl_prompts(pipe, "(anatomy:1.4)", "bad hands")
        self.assertFalse(torch.allclose(unweighted["prompt_embeds"], weighted["prompt_embeds"]))

    def test_bfloat16_no_nan_and_leading_break_no_empty_chunk(self) -> None:
        pipe = types.SimpleNamespace(
            tokenizer=_MockTokenizer(),
            tokenizer_2=_MockTokenizer(),
            text_encoder=_MockEncoderWithGetItem(768, out_dtype=torch.bfloat16),
            text_encoder_2=_MockEncoderWithGetItem(1280, 1280, out_dtype=torch.bfloat16),
            unet=types.SimpleNamespace(device=torch.device("cpu"), dtype=torch.bfloat16),
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
        )
        out = encode_sdxl_prompts(pipe, "BREAK (detailed portrait:1.4)", "blurry")
        self.assertEqual(out["prompt_embeds"].shape, (1, 77, 2048))
        self.assertFalse(torch.isnan(out["prompt_embeds"]).any().item())
        self.assertFalse(torch.isnan(out["pooled_prompt_embeds"]).any().item())

    def test_zero_mean_hidden_states_do_not_explode_or_flip_sign(self) -> None:
        torch.manual_seed(7)
        hidden = torch.randn((1, 77, 768), dtype=torch.float32)
        hidden = hidden - hidden.mean(dim=(-2, -1), keepdim=True) - 7e-4

        weights = torch.ones((1, 77, 1), dtype=torch.float32)
        weights[:, 1:6, :] = 1.3
        weights[:, 6:10, :] = 1.4

        # Ensure raw weighted signed mean actually crosses zero near zero.
        raw_weighted_mean = float((hidden * weights).mean().item())
        if raw_weighted_mean <= 0.0:
            hidden[:, 1:10, :] += 0.015
            hidden = hidden - hidden.mean(dim=(-2, -1), keepdim=True) - 7e-4
            raw_weighted_mean = float((hidden * weights).mean().item())
        self.assertGreater(raw_weighted_mean, 0.0)
        self.assertLess(abs(raw_weighted_mean), 1e-2)

        out = _apply_token_weights(hidden, weights)
        self.assertFalse(torch.isnan(out).any().item())
        self.assertFalse(torch.isinf(out).any().item())

        orig_rms = float(torch.sqrt(hidden.square().mean()).item())
        out_rms = float(torch.sqrt(out.square().mean()).item())
        self.assertGreaterEqual(out_rms, 0.95 * orig_rms)
        self.assertLessEqual(out_rms, 1.05 * orig_rms)

        cos = float(
            torch.nn.functional.cosine_similarity(
                hidden.reshape(1, -1), out.reshape(1, -1), dim=-1
            ).item()
        )
        self.assertGreater(cos, 0.95)

        unweighted_ratio = float(
            (hidden[:, 1:10, :].norm() / hidden[:, 10:20, :].norm()).item()
        )
        weighted_ratio = float(
            (out[:, 1:10, :].norm() / out[:, 10:20, :].norm()).item()
        )
        self.assertGreater(weighted_ratio, unweighted_ratio)

        ones = torch.ones((1, 77, 1), dtype=torch.float32)
        self.assertTrue(torch.allclose(_apply_token_weights(hidden, ones), hidden))


if __name__ == "__main__":
    unittest.main()
