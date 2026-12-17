"""Unit tests for CPU foreground isolation, YuNet/Haar face cropping, and subject role dispatch."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(__file__))
import subject_extractor


class TestSubjectExtractor(unittest.TestCase):
    def test_pad_to_square_rgb_modes(self) -> None:
        rect = Image.new("RGB", (200, 100), (40, 80, 120))
        sq_default = subject_extractor.pad_to_square_rgb(rect, target_size=128)
        self.assertEqual(sq_default.size, (128, 128))

        sq_gray = subject_extractor.pad_to_square_rgb(rect, target_size=128, bg_color=(128, 128, 128))
        self.assertEqual(sq_gray.size, (128, 128))
        self.assertEqual(sq_gray.getpixel((64, 5)), (128, 128, 128))

    def test_crop_human_face_bounds_and_size(self) -> None:
        img = Image.new("RGB", (600, 400), (30, 30, 30))
        cropped = subject_extractor.crop_human_face(img, (10, 10, 80, 80), target_size=256)
        self.assertEqual(cropped.size, (256, 256))

        zero_box = subject_extractor.crop_human_face(img, (700, 500, 20, 20), target_size=256)
        self.assertEqual(zero_box.size, (256, 256))

    def test_isolate_foreground_object_grabcut_and_solid_fallback(self) -> None:
        scene = Image.new("RGB", (256, 256), (12, 18, 28))
        ImageDraw.Draw(scene).ellipse([78, 78, 178, 178], fill=(235, 90, 40))

        isolated = subject_extractor.isolate_foreground_object(
            scene, cache_dir=None, fg_repo="", fg_file="", target_size=512
        )
        self.assertEqual(isolated.size, (512, 512))
        self.assertEqual(isolated.mode, "RGB")
        # Corners of an isolated foreground crop sit on neutral gray (128, 128, 128)
        corner_px = isolated.getpixel((2, 2))
        center_px = isolated.getpixel((256, 256))
        self.assertGreater(corner_px[0], 100)
        self.assertGreater(center_px[0], 180)

        solid = Image.new("RGB", (128, 128), (50, 90, 130))
        solid_out = subject_extractor.isolate_foreground_object(
            solid, cache_dir=None, fg_repo="", fg_file="", target_size=512
        )
        self.assertEqual(solid_out.size, (512, 512))
        self.assertEqual(solid_out.getpixel((64, 64)), (50, 90, 130))

    def test_extract_subject_role_dispatch(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            img = Image.new("RGB", (200, 200), (20, 20, 20))
            ImageDraw.Draw(img).rectangle([60, 60, 140, 140], fill=(240, 200, 60))
            img.save(tmp_path)

            with mock.patch.object(subject_extractor, "detect_largest_human_face", return_value=(60, 60, 80, 80)):
                pil_auto, role_auto = subject_extractor.extract_subject(tmp_path, role="auto")
                self.assertEqual(role_auto, "face")
                self.assertEqual(pil_auto.size, (512, 512))

                pil_obj, role_obj = subject_extractor.extract_subject(tmp_path, role="object")
                self.assertEqual(role_obj, "object")
                self.assertEqual(pil_obj.size, (512, 512))

            with mock.patch.object(subject_extractor, "detect_largest_human_face", return_value=None):
                pil_forced_face, role_forced_face = subject_extractor.extract_subject(tmp_path, role="face")
                self.assertEqual(role_forced_face, "face")
                self.assertEqual(pil_forced_face.size, (512, 512))

                pil_auto_obj, role_auto_obj = subject_extractor.extract_subject(tmp_path, role="auto")
                self.assertEqual(role_auto_obj, "object")
                self.assertEqual(pil_auto_obj.size, (512, 512))
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


if __name__ == "__main__":
    unittest.main()
