"""Unit tests for masked SDXL inpaint and full-image img2img editing."""

from __future__ import annotations

import os
import tempfile
import unittest
from types import SimpleNamespace

from PIL import Image

from editor import compute_padded_crop_box, extract_control_map, run_edit_pass


class EditorTests(unittest.TestCase):
    def test_only_masked_preserves_unmasked_pixels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_path = os.path.join(tmp, "src.png")
            mask_path = os.path.join(tmp, "mask.png")

            src = Image.new("RGB", (256, 256), color=(20, 40, 60))
            src.save(src_path)

            mask = Image.new("L", (256, 256), color=0)
            for y in range(96, 160):
                for x in range(96, 160):
                    mask.putpixel((x, y), 255)
            mask.save(mask_path)

            captured = {}

            class FakeInpaintPipe:
                def __call__(self, **kwargs):
                    captured["width"] = kwargs["width"]
                    captured["height"] = kwargs["height"]
                    return SimpleNamespace(images=[Image.new("RGB", (kwargs["width"], kwargs["height"]), (240, 200, 10))])

            out, w, h = run_edit_pass(
                pipe=object(),
                req={
                    "edit_source_path": src_path,
                    "edit_mask_path": mask_path,
                    "edit_mode": "inpaint",
                    "edit_inpaint_area": "only_masked",
                    "edit_padding": 16,
                    "edit_mask_blur": 0,
                    "edit_denoise": 0.75,
                    "steps": 20,
                    "cfg_scale": 6.5,
                },
                prompt_kwargs={"prompt_embeds": None},
                preview_fn=None,
                generator=None,
                req_id="test_1",
                make_callback_fn=lambda *_: None,
                inpaint_factory=lambda _: FakeInpaintPipe(),
            )

            self.assertEqual((w, h), (256, 256))
            self.assertEqual(out.size, (256, 256))
            # Unmasked corner stays untouched
            self.assertEqual(out.getpixel((10, 10)), (20, 40, 60))
            # Masked center changes to fake pipe color
            self.assertEqual(out.getpixel((128, 128)), (240, 200, 10))
            # Crop box + padding scaled up to SDXL native size
            self.assertEqual(max(captured["width"], captured["height"]), 1024)

    def test_empty_mask_raises_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_path = os.path.join(tmp, "src.png")
            mask_path = os.path.join(tmp, "mask.png")
            Image.new("RGB", (128, 128), color=(10, 10, 10)).save(src_path)
            Image.new("L", (128, 128), color=0).save(mask_path)

            with self.assertRaises(ValueError):
                run_edit_pass(
                    pipe=object(),
                    req={"edit_source_path": src_path, "edit_mask_path": mask_path, "edit_mode": "inpaint"},
                    prompt_kwargs={},
                    preview_fn=None,
                    generator=None,
                    req_id="test_empty",
                    make_callback_fn=lambda *_: None,
                    inpaint_factory=lambda _: None,
                )

    def test_img2img_mode_runs_and_preserves_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_path = os.path.join(tmp, "src.png")
            Image.new("RGB", (200, 150), color=(30, 60, 90)).save(src_path)

            class FakeImg2ImgPipe:
                def __call__(self, **kwargs):
                    img = kwargs["image"]
                    return SimpleNamespace(images=[Image.new("RGB", img.size, (100, 150, 200))])

            out, w, h = run_edit_pass(
                pipe=object(),
                req={"edit_source_path": src_path, "edit_mode": "img2img", "edit_denoise": 0.45},
                prompt_kwargs={},
                preview_fn=None,
                generator=None,
                req_id="test_i2i",
                make_callback_fn=lambda *_: None,
                img2img_factory=lambda _: FakeImg2ImgPipe(),
            )
            self.assertEqual((w, h), (200, 150))
            self.assertEqual(out.size, (200, 150))

    def test_padded_crop_clamps_to_bounds(self) -> None:
        mask = Image.new("L", (100, 100), color=0)
        mask.putpixel((2, 3), 255)
        box = compute_padded_crop_box(mask, 100, 100, padding=20)
        self.assertEqual(box, (0, 0, 23, 24))

    def test_lama_mode_removes_region_and_preserves_outside(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_path = os.path.join(tmp, "src.png")
            mask_path = os.path.join(tmp, "mask.png")

            src = Image.new("RGB", (128, 128), color=(30, 30, 30))
            for y in range(48, 80):
                for x in range(48, 80):
                    src.putpixel((x, y), (255, 255, 255))
            src.save(src_path)

            mask = Image.new("L", (128, 128), color=0)
            for y in range(48, 80):
                for x in range(48, 80):
                    mask.putpixel((x, y), 255)
            mask.save(mask_path)

            class FakeLama:
                def __call__(self, img, m):
                    return Image.new("RGB", img.size, (32, 32, 32))

            out, w, h = run_edit_pass(
                pipe=object(),
                req={"edit_source_path": src_path, "edit_mask_path": mask_path, "edit_mode": "lama", "edit_mask_blur": 2},
                prompt_kwargs={},
                preview_fn=None,
                generator=None,
                req_id="test_lama",
                make_callback_fn=lambda *_: None,
                lama_factory=lambda: FakeLama(),
            )
            self.assertEqual((w, h), (128, 128))
            self.assertEqual(out.getpixel((10, 10)), (30, 30, 30))
            self.assertEqual(out.getpixel((64, 64)), (32, 32, 32))

    def test_controlnet_sketch_invert_and_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_path = os.path.join(tmp, "sketch.png")
            # White paper with a dark stroke in the center
            src = Image.new("RGB", (128, 128), color=(250, 250, 250))
            for x in range(40, 88):
                src.putpixel((x, 64), (15, 15, 15))
            src.save(src_path)

            ctrl_map = extract_control_map(src, preprocessor="sketch_invert")
            self.assertEqual(ctrl_map.getpixel((10, 10)), (0, 0, 0))
            self.assertGreater(ctrl_map.getpixel((64, 64))[0], 200)

            captured = {}

            class FakeCNPipe:
                def __call__(self, **kwargs):
                    captured["scale"] = kwargs["controlnet_conditioning_scale"]
                    captured["end"] = kwargs["control_guidance_end"]
                    return SimpleNamespace(images=[Image.new("RGB", (kwargs["width"], kwargs["height"]), (10, 20, 30))])

            out, w, h = run_edit_pass(
                pipe=object(),
                req={
                    "edit_source_path": src_path,
                    "edit_mode": "controlnet",
                    "controlnet_repo_id": "diffusers/controlnet-canny-sdxl-1.0-small",
                    "controlnet_preprocessor": "sketch_invert",
                    "controlnet_scale": 0.72,
                    "controlnet_end": 0.80,
                    "steps": 20,
                },
                prompt_kwargs={},
                preview_fn=None,
                generator=None,
                req_id="test_cn",
                make_callback_fn=lambda *_: None,
                controlnet_factory=lambda *_: FakeCNPipe(),
            )
            self.assertEqual((w, h), (128, 128))
            self.assertAlmostEqual(captured["scale"], 0.72)
            self.assertAlmostEqual(captured["end"], 0.80)


if __name__ == "__main__":
    unittest.main()
