#!/usr/bin/env python3
"""Zero-shot CLIP visual style analyzer backed by an externalized style taxonomy JSON."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def load_taxonomy(path: str) -> dict[str, Any]:
    """Load style taxonomy JSON containing model_id, default_negative, and categories."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or not isinstance(data.get("categories"), dict):
        raise ValueError(f"invalid taxonomy format in {path}")
    return data


def slugify(text: str) -> str:
    """Normalize text into a safe [a-z0-9_]+ style preset identifier."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    if not cleaned:
        return "custom_style"
    if not cleaned.startswith("custom_"):
        cleaned = f"custom_{cleaned}"
    return cleaned


def merge_unique_terms(*parts: str) -> str:
    """Merge comma-separated prompt fragments while preserving order and deduplicating."""
    seen: set[str] = set()
    ordered: list[str] = []
    for part in parts:
        for raw_term in (part or "").split(","):
            term = raw_term.strip()
            key = term.lower()
            if term and key not in seen:
                seen.add(key)
                ordered.append(term)
    return ", ".join(ordered)


class ClipScorer:
    """CPU-only CLIP scorer so style extraction never competes with GPU SDXL VRAM."""

    def __init__(self, model_id: str, cache_dir: str | None = None) -> None:
        from transformers import CLIPModel, CLIPProcessor

        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        kwargs: dict[str, Any] = {}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        self._processor = CLIPProcessor.from_pretrained(model_id, **kwargs)
        self._model = CLIPModel.from_pretrained(model_id, **kwargs)
        self._model.to("cpu")
        self._model.eval()

    def score_candidates(self, image: Any, entries: list[dict[str, Any]]) -> list[tuple[dict[str, Any], float]]:
        import torch

        if not entries:
            return []
        prompts = [str(item.get("clip_prompt") or item.get("label") or "") for item in entries]
        inputs = self._processor(text=prompts, images=image, return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = self._model(**inputs)
            probs = outputs.logits_per_image.softmax(dim=1).squeeze(0).tolist()
        if isinstance(probs, float):
            probs = [probs]
        scored = [(entry, float(score)) for entry, score in zip(entries, probs)]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored


def build_style_recipe(
    taxonomy: dict[str, Any],
    scored_by_category: dict[str, list[tuple[dict[str, Any], float]]],
) -> dict[str, Any]:
    """Assemble editable StylePreset fields and detected_traits from scored categories."""
    medium_hits = scored_by_category.get("medium") or []
    if not medium_hits:
        raise ValueError("taxonomy produced no medium candidates")
    medium_entry, medium_score = medium_hits[0]

    detected_traits: list[dict[str, Any]] = [
        {"category": "medium", "label": medium_entry["label"], "score": round(medium_score, 3)}
    ]
    positive_parts = [medium_entry.get("positive_tags", "")]
    secondary_label = ""

    for category in ("lighting", "palette", "texture", "framing"):
        hits = scored_by_category.get(category) or []
        if not hits:
            continue
        entry, score = hits[0]
        if score <= 0:
            continue
        if category == "lighting":
            secondary_label = str(entry.get("label") or "")
        positive_parts.append(entry.get("positive_tags", ""))
        detected_traits.append({
            "category": category,
            "label": entry["label"],
            "score": round(score, 3),
        })

    medium_label = str(medium_entry.get("label") or "Custom Style")
    name = f"{medium_label} ({secondary_label})" if secondary_label else medium_label
    negative_prompt = merge_unique_terms(
        str(medium_entry.get("negative_tags") or ""),
        str(taxonomy.get("default_negative") or ""),
    )

    return {
        "id": slugify(name),
        "name": name,
        "positive_suffix": merge_unique_terms(*positive_parts),
        "negative_prompt": negative_prompt,
        "detected_traits": detected_traits,
    }


def analyze_image(
    image_path: str,
    taxonomy_path: str,
    cache_dir: str | None = None,
    model_override: str = "",
    scorer: Any = None,
) -> dict[str, Any]:
    """Run visual style analysis on image_path using taxonomy_path and return recipe JSON."""
    from PIL import Image

    taxonomy = load_taxonomy(taxonomy_path)
    model_id = (model_override or taxonomy.get("model_id") or "openai/clip-vit-base-patch32").strip()
    active_scorer = scorer or ClipScorer(model_id=model_id, cache_dir=cache_dir)

    with Image.open(image_path) as img:
        rgb_img = img.convert("RGB")

    scored: dict[str, list[tuple[dict[str, Any], float]]] = {}
    for category, entries in taxonomy["categories"].items():
        if isinstance(entries, list) and entries:
            scored[category] = active_scorer.score_candidates(rgb_img, entries)

    return build_style_recipe(taxonomy, scored)


def main() -> None:
    parser = argparse.ArgumentParser(description="CLIP-based visual style extractor for GO-SD")
    parser.add_argument("--image", required=True, help="Path to reference image file")
    parser.add_argument("--taxonomy", required=True, help="Path to style_taxonomy.json")
    parser.add_argument("--cache-dir", default="", help="Optional cache directory for HuggingFace CLIP files")
    parser.add_argument("--model", default="", help="Optional HuggingFace CLIP model ID override")
    args = parser.parse_args()

    try:
        result = analyze_image(
            image_path=args.image,
            taxonomy_path=args.taxonomy,
            cache_dir=args.cache_dir or None,
            model_override=args.model,
        )
        sys.stdout.write(json.dumps(result) + "\n")
    except Exception as exc:
        sys.stderr.write(f"style analyzer error: {exc}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
