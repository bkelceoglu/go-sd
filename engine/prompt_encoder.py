"""SDXL long-prompt (>77 token) chunking and A1111/SD.Next attention weighting."""

from __future__ import annotations

import re
from typing import Any

_RE_ATTENTION = re.compile(
    r"""
    \\\(|\\\)|\\\[|\\\]|\\\\|\\|
    \(|\[|
    :\s*([+-]?[.\d]+)\s*\)|
    \)|\]|
    [^\\()\[\]:]+|
    :
    """,
    re.X,
)
_RE_BREAK = re.compile(r"\s*\bBREAK\b\s*")
_CHUNK_BODY_TOKENS = 75
_CHUNK_TOTAL_TOKENS = 77


def parse_prompt_attention(text: str) -> list[tuple[str, float]]:
    """Parse A1111/SD.Next `(term:1.3)`, `(term)`, `[term]` weighting syntax."""
    if not text:
        return [("", 1.0)]

    res: list[list[Any]] = []
    round_brackets: list[int] = []
    square_brackets: list[int] = []
    round_mult = 1.1
    square_mult = 1.0 / 1.1

    def multiply_range(start: int, mult: float) -> None:
        for idx in range(start, len(res)):
            res[idx][1] *= mult

    for match in _RE_ATTENTION.finditer(text):
        token = match.group(0)
        weight_str = match.group(1)
        if token.startswith("\\"):
            res.append([token[1:], 1.0])
        elif token == "(":
            round_brackets.append(len(res))
        elif token == "[":
            square_brackets.append(len(res))
        elif weight_str is not None and round_brackets:
            try:
                weight = float(weight_str)
            except ValueError:
                weight = 1.0
            multiply_range(round_brackets.pop(), weight)
        elif token == ")" and round_brackets:
            multiply_range(round_brackets.pop(), round_mult)
        elif token == "]" and square_brackets:
            multiply_range(square_brackets.pop(), square_mult)
        else:
            parts = _RE_BREAK.split(token)
            for idx, part in enumerate(parts):
                if idx > 0:
                    res.append(["BREAK", -1.0])
                if part:
                    res.append([part, 1.0])

    for pos in round_brackets:
        multiply_range(pos, round_mult)
    for pos in square_brackets:
        multiply_range(pos, square_mult)

    if not res:
        return [("", 1.0)]
    return _merge_adjacent_segments(res)


def _merge_adjacent_segments(segments: list[list[Any]]) -> list[tuple[str, float]]:
    merged: list[tuple[str, float]] = []
    for text, weight in segments:
        if merged and merged[-1][1] == weight and text != "BREAK" and merged[-1][0] != "BREAK":
            merged[-1] = (merged[-1][0] + text, weight)
        else:
            merged.append((text, float(weight)))
    return merged


def _tokenize_to_chunks(tokenizer: Any, text: str) -> tuple[list[list[int]], list[list[float]]]:
    """Tokenize weighted text into fixed 77-token chunks with BOS/EOS/PAD."""
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    parsed = parse_prompt_attention(text)
    chunks_tokens: list[list[int]] = []
    chunks_weights: list[list[float]] = []
    cur_tokens: list[int] = []
    cur_weights: list[float] = []

    def flush_chunk() -> None:
        nonlocal cur_tokens, cur_weights
        pad_len = _CHUNK_BODY_TOKENS - len(cur_tokens)
        full_tokens = [bos_id] + cur_tokens + [eos_id] + [pad_id] * pad_len
        full_weights = [1.0] + cur_weights + [1.0] * (pad_len + 1)
        chunks_tokens.append(full_tokens)
        chunks_weights.append(full_weights)
        cur_tokens = []
        cur_weights = []

    for segment, weight in parsed:
        if segment == "BREAK" and weight < 0:
            if cur_tokens:
                flush_chunk()
            continue
        token_ids = tokenizer(segment, truncation=False, add_special_tokens=False).input_ids
        for tok in token_ids:
            if len(cur_tokens) >= _CHUNK_BODY_TOKENS:
                flush_chunk()
            cur_tokens.append(int(tok))
            cur_weights.append(float(weight))

    if cur_tokens or not chunks_tokens:
        flush_chunk()
    return chunks_tokens, chunks_weights


def _pad_chunk_count(
    tokenizer: Any,
    tokens: list[list[int]],
    weights: list[list[float]],
    target_chunks: int,
) -> tuple[list[list[int]], list[list[float]]]:
    if len(tokens) >= target_chunks:
        return tokens, weights
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    empty_tokens = [bos_id, eos_id] + [pad_id] * _CHUNK_BODY_TOKENS
    empty_weights = [1.0] * _CHUNK_TOTAL_TOKENS
    while len(tokens) < target_chunks:
        tokens.append(list(empty_tokens))
        weights.append(list(empty_weights))
    return tokens, weights


def _apply_token_weights(hidden_f32: Any, weights: Any) -> Any:
    """Scale token embeddings by weights while preserving per-chunk RMS energy without sign flips."""
    import torch

    weighted = hidden_f32 * weights
    orig_rms = torch.sqrt(hidden_f32.square().mean(dim=(-2, -1), keepdim=True)).clamp(min=1e-6)
    new_rms = torch.sqrt(weighted.square().mean(dim=(-2, -1), keepdim=True))
    valid = new_rms >= 1e-6
    scale = (orig_rms / new_rms.clamp(min=1e-6)).clamp(min=0.5, max=2.0)
    return torch.where(valid, weighted * scale, weighted)


def _encode_chunks(
    text_encoder: Any,
    token_chunks: list[list[int]],
    weight_chunks: list[list[float]],
    device: Any,
    return_pooled: bool,
):
    import torch

    enc_device = getattr(text_encoder, "device", device)
    input_ids = torch.tensor(token_chunks, dtype=torch.long, device=enc_device)
    outputs = text_encoder(input_ids, output_hidden_states=True)
    hidden = outputs.hidden_states[-2]
    pooled = None
    if return_pooled:
        pooled_src = getattr(outputs, "text_embeds", None)
        if pooled_src is None:
            pooled_src = outputs[0]
        pooled = pooled_src[0:1]

    hidden_f32 = hidden.to(torch.float32)
    weights = torch.tensor(weight_chunks, dtype=torch.float32, device=enc_device).unsqueeze(-1)
    weighted = _apply_token_weights(hidden_f32, weights)

    seq_embeds = weighted.to(dtype=hidden.dtype).reshape(1, -1, hidden.shape[-1])
    return seq_embeds, pooled


def encode_sdxl_prompts(pipe: Any, prompt: str, negative_prompt: str) -> dict[str, Any]:
    """Encode SDXL positive & negative prompts with >77-token chunking and weighting."""
    import torch

    device = pipe.text_encoder.device if hasattr(pipe, "text_encoder") else pipe.device
    target_dtype = pipe.unet.dtype if hasattr(pipe, "unet") else pipe.dtype

    pos_t1, pos_w1 = _tokenize_to_chunks(pipe.tokenizer, prompt)
    neg_t1, neg_w1 = _tokenize_to_chunks(pipe.tokenizer, negative_prompt)
    pos_t2, pos_w2 = _tokenize_to_chunks(pipe.tokenizer_2, prompt)
    neg_t2, neg_w2 = _tokenize_to_chunks(pipe.tokenizer_2, negative_prompt)

    max_chunks = max(len(pos_t1), len(neg_t1), len(pos_t2), len(neg_t2))
    pos_t1, pos_w1 = _pad_chunk_count(pipe.tokenizer, pos_t1, pos_w1, max_chunks)
    neg_t1, neg_w1 = _pad_chunk_count(pipe.tokenizer, neg_t1, neg_w1, max_chunks)
    pos_t2, pos_w2 = _pad_chunk_count(pipe.tokenizer_2, pos_t2, pos_w2, max_chunks)
    neg_t2, neg_w2 = _pad_chunk_count(pipe.tokenizer_2, neg_t2, neg_w2, max_chunks)

    with torch.no_grad():
        pos_e1, _ = _encode_chunks(pipe.text_encoder, pos_t1, pos_w1, device, False)
        neg_e1, _ = _encode_chunks(pipe.text_encoder, neg_t1, neg_w1, device, False)
        pos_e2, pos_pooled = _encode_chunks(pipe.text_encoder_2, pos_t2, pos_w2, device, True)
        neg_e2, neg_pooled = _encode_chunks(pipe.text_encoder_2, neg_t2, neg_w2, device, True)

    unet_device = pipe.unet.device if hasattr(pipe, "unet") else device
    return {
        "prompt_embeds": torch.cat([pos_e1, pos_e2], dim=-1).to(device=unet_device, dtype=target_dtype),
        "negative_prompt_embeds": torch.cat([neg_e1, neg_e2], dim=-1).to(device=unet_device, dtype=target_dtype),
        "pooled_prompt_embeds": pos_pooled.to(device=unet_device, dtype=target_dtype),
        "negative_pooled_prompt_embeds": neg_pooled.to(device=unet_device, dtype=target_dtype),
    }
