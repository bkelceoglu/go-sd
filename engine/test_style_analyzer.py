"""Unit tests for CLIP visual style analyzer and externalized style taxonomy."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from style_analyzer import analyze_image, load_taxonomy, merge_unique_terms, slugify


class _MockScorer:
    def __init__(self, preferred_ids: set[str]) -> None:
        self.preferred_ids = preferred_ids

    def score_candidates(self, _image, entries):
        scored = []
        for entry in entries:
            score = 0.88 if entry.get("id") in self.preferred_ids else 0.05
            scored.append((entry, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored


class StyleAnalyzerTests(unittest.TestCase):
    def _taxonomy_path(self) -> str:
        repo_root = os.path.dirname(os.path.dirname(__file__))
        return os.path.join(repo_root, "config", "style_taxonomy.json")

    def test_load_repo_taxonomy_categories(self) -> None:
        taxonomy = load_taxonomy(self._taxonomy_path())
        for cat in ("medium", "lighting", "palette", "texture", "framing"):
            self.assertIn(cat, taxonomy["categories"])
            self.assertGreater(len(taxonomy["categories"][cat]), 0)

    def test_slugify_and_merge_unique_terms(self) -> None:
        self.assertEqual(slugify("Oil Painting (Warm Golden Hour)!"), "custom_oil_painting_warm_golden_hour")
        self.assertEqual(slugify("custom_already"), "custom_already")
        self.assertEqual(slugify("   "), "custom_style")
        merged = merge_unique_terms("oil painting, impasto", "Impasto, warm tones, ", "warm tones")
        self.assertEqual(merged, "oil painting, impasto, warm tones")

    def test_analyze_image_photo_vs_oil_painting(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            img_path = tmp.name
        try:
            Image.new("RGB", (128, 128), (180, 140, 110)).save(img_path)

            photo_res = analyze_image(
                img_path,
                self._taxonomy_path(),
                scorer=_MockScorer({"raw_35mm_photo", "golden_hour", "warm_earthy", "film_grain", "shallow_dof"}),
            )
            self.assertTrue(photo_res["id"].startswith("custom_"))
            self.assertIn("Raw 35mm Photography", photo_res["name"])
            self.assertIn("35mm", photo_res["positive_suffix"])
            self.assertIn("anime", photo_res["negative_prompt"])
            self.assertEqual(len(photo_res["detected_traits"]), 5)

            oil_res = analyze_image(
                img_path,
                self._taxonomy_path(),
                scorer=_MockScorer({"oil_painting", "chiaroscuro", "moody_muted", "canvas_brush", "wide_environmental"}),
            )
            self.assertIn("Oil Painting", oil_res["name"])
            self.assertIn("impasto", oil_res["positive_suffix"])
            self.assertIn("photograph", oil_res["negative_prompt"])
            self.assertNotEqual(photo_res["id"], oil_res["id"])
        finally:
            if os.path.exists(img_path):
                os.remove(img_path)


if __name__ == "__main__":
    unittest.main()
