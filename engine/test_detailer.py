"""Unit tests for ADetailer / NudeNet region detection and feathered inpaint compositing."""

from __future__ import annotations

import os
import sys
import types
import unittest

from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from detailer import RegionDetailer, build_feathered_mask, compute_padded_crop, select_target_classes


class _FakeDetector:
    def detect(self, _path: str):
        return [
            {"class": "FACE_FEMALE", "score": 0.91, "box": [100, 50, 120, 120]},
            {"class": "FEMALE_GENITALIA_EXPOSED", "score": 0.78, "box": [150, 300, 80, 80]},
            {"class": "FEET_COVERED", "score": 0.95, "box": [10, 10, 40, 40]},
            {"class": "BUTTOCKS_EXPOSED", "score": 0.15, "box": [20, 20, 40, 40]},
        ]


class DetailerTests(unittest.TestCase):
    def test_select_target_classes(self) -> None:
        self.assertIn("FACE_FEMALE", select_target_classes("faces"))
        self.assertNotIn("FEMALE_GENITALIA_EXPOSED", select_target_classes("faces"))
        self.assertIn("FEMALE_GENITALIA_EXPOSED", select_target_classes("anatomy"))
        self.assertNotIn("FACE_FEMALE", select_target_classes("anatomy"))

    def test_compute_padded_crop_and_mask(self) -> None:
        # Box [10, 10, 100, 100]: side = 150, half = 75, center = (60, 60) -> (0, 0, 135, 135)
        x1, y1, x2, y2 = compute_padded_crop([10, 10, 100, 100], 512, 512, pad_ratio=0.25)
        self.assertEqual((x1, y1, x2, y2), (0, 0, 135, 135))
        mask = build_feathered_mask(x2 - x1, y2 - y1, [10, 10, 100, 100], (x1, y1))
        self.assertEqual(mask.size, (135, 135))
        self.assertGreater(mask.getpixel((60, 60)), 200)

        # Centered box produces a 1:1 square crop
        sx1, sy1, sx2, sy2 = compute_padded_crop([200, 180, 80, 120], 512, 512, pad_ratio=0.25)
        self.assertEqual(sx2 - sx1, sy2 - sy1)

        # Box near bottom-right edge stays strictly clamped inside [0, img_w] / [0, img_h]
        ex1, ey1, ex2, ey2 = compute_padded_crop([490, 495, 22, 17], 512, 512, pad_ratio=0.25)
        self.assertGreaterEqual(ex1, 0)
        self.assertGreaterEqual(ey1, 0)
        self.assertLessEqual(ex2, 512)
        self.assertLessEqual(ey2, 512)
        self.assertGreaterEqual(ex2 - ex1, 8)
        self.assertGreaterEqual(ey2 - ey1, 8)

    def test_refine_image_composites_detected_regions_and_neutralizes_ip_for_anatomy(self) -> None:
        base = Image.new("RGB", (512, 512), (20, 20, 20))
        detailer = RegionDetailer(detector=_FakeDetector())

        class _FakeIPCtrl:
            def __init__(self) -> None:
                self.loaded_key = ("repo", "sub")
                self.neutralized = 0
                self.restored = 0

            def neutralize_for_inpaint(self) -> dict:
                self.neutralized += 1
                return {"ip_adapter_image": ["blank", "blank"]}

            def restore_last_scale(self) -> None:
                self.restored += 1

        ip_ctrl = _FakeIPCtrl()
        seen_ip_images = []

        def fake_inpaint_factory(_pipe):
            def run(**kwargs):
                seen_ip_images.append(kwargs.get("ip_adapter_image"))
                w, h = kwargs["width"], kwargs["height"]
                return types.SimpleNamespace(images=[Image.new("RGB", (w, h), (220, 180, 160))])

            return run

        refined = detailer.refine_image(
            pipe=object(),
            image=base,
            prompt_kwargs={},
            ip_kwargs={"ip_adapter_image": ["orig_style", "orig_face"]},
            generator=None,
            req={"detailer_mode": "auto", "detailer_confidence": 0.35, "detailer_denoise": 0.35},
            inpaint_factory=fake_inpaint_factory,
            ip_ctrl=ip_ctrl,
        )
        self.assertEqual(refined.size, (512, 512))
        # Untouched corner remains dark
        self.assertEqual(refined.getpixel((0, 0)), (20, 20, 20))
        # Detected face center was refined
        self.assertGreater(refined.getpixel((160, 110))[0], 150)
        # Face preserved original ip_kwargs; anatomy neutralized ip_ctrl and finally restored it
        self.assertEqual(seen_ip_images[0], ["orig_style", "orig_face"])
        self.assertEqual(seen_ip_images[1], ["blank", "blank"])
        self.assertEqual(ip_ctrl.neutralized, 1)
        self.assertGreaterEqual(ip_ctrl.restored, 1)

    def test_refine_image_neutralizes_faces_when_regional_masks_active(self) -> None:
        base = Image.new("RGB", (512, 512), (20, 20, 20))
        detailer = RegionDetailer(detector=_FakeDetector())

        class _MaskedIPCtrl:
            def __init__(self) -> None:
                self.loaded_key = ("repo", "sub")
                self.has_regional_masks = True
                self.neutralized = 0
                self.restored = 0

            def neutralize_for_inpaint(self) -> dict:
                self.neutralized += 1
                return {"ip_adapter_image": ["blank", "blank", "blank"]}

            def restore_last_scale(self) -> None:
                self.restored += 1

        ip_ctrl = _MaskedIPCtrl()
        seen_calls = []

        def fake_inpaint_factory(_pipe):
            def run(**kwargs):
                seen_calls.append(kwargs.get("ip_adapter_image"))
                w, h = kwargs["width"], kwargs["height"]
                return types.SimpleNamespace(images=[Image.new("RGB", (w, h), (210, 170, 150))])

            return run

        detailer.refine_image(
            pipe=object(),
            image=base,
            prompt_kwargs={},
            ip_kwargs={"ip_adapter_image_embeds": ["e0", "e1", "e2"], "cross_attention_kwargs": {"ip_adapter_masks": []}},
            generator=None,
            req={"detailer_mode": "faces", "detailer_confidence": 0.35, "detailer_denoise": 0.35},
            inpaint_factory=fake_inpaint_factory,
            ip_ctrl=ip_ctrl,
        )
        self.assertEqual(ip_ctrl.neutralized, 1)
        self.assertEqual(seen_calls[0], ["blank", "blank", "blank"])
        self.assertGreaterEqual(ip_ctrl.restored, 1)


if __name__ == "__main__":
    unittest.main()
