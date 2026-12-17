import os
import tempfile
import unittest
from unittest import mock

import torch
from PIL import Image

from reference_blender import (
    blend_clip_embeddings_balanced,
    build_slot_mask_tensor,
    compute_auto_region_boxes,
    encode_multi_slot_embed,
    encode_single_slot_embed,
    encode_style_slot_embed,
    normalize_weights,
    pack_ip_adapter_slot_embed,
    resolve_region_box,
    weight_clip_embeddings_fusion,
)
import worker


class _MockPipe:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.unet = mock.MagicMock()
        self.unet.dtype = torch.float32
        self.unet.encoder_hid_proj = None
        self.image_encoder = None
        self.loaded_calls: list[dict] = []
        self.scales_history: list = []

    def encode_image(self, image, _device, _num_images_per_prompt, output_hidden_states=False):
        if not output_hidden_states:
            raise AssertionError("expected output_hidden_states=True")
        count = len(image) if isinstance(image, list) else 1
        pos = torch.stack([torch.full((4, 8), float(i + 1)) for i in range(count)], dim=0)
        neg = torch.zeros((count, 4, 8), dtype=torch.float32)
        return pos, neg

    def load_ip_adapter(self, repo_id, **kwargs):
        self.loaded_calls.append({"repo_id": repo_id, **kwargs})

    def unload_ip_adapter(self):
        self.loaded_calls.append({"unloaded": True})

    def set_ip_adapter_scale(self, scale):
        self.scales_history.append(scale)


class TestReferenceBlender(unittest.TestCase):
    def test_normalize_weights(self):
        self.assertRaises(ValueError, normalize_weights, [])
        norm = normalize_weights([0.0, 2.0, 0.5])
        self.assertAlmostEqual(sum(norm), 1.0, places=6)
        self.assertAlmostEqual(norm[0], 0.05 / 1.55, places=6)
        self.assertAlmostEqual(norm[1], 1.0 / 1.55, places=6)

    def test_blend_clip_embeddings_balanced_preserves_norm_and_bias(self):
        v1 = torch.zeros((4, 8), dtype=torch.float32)
        v1[:, 0] = 3.0
        v2 = torch.zeros((4, 8), dtype=torch.float32)
        v2[:, 1] = 3.0
        pos_stack = torch.stack([v1, v2], dim=0)
        neg_stack = torch.zeros_like(pos_stack)

        pos_out, neg_out = blend_clip_embeddings_balanced(pos_stack, neg_stack, [0.8, 0.2])
        self.assertEqual(tuple(pos_out.shape), (1, 4, 8))
        self.assertEqual(tuple(neg_out.shape), (1, 4, 8))
        self.assertAlmostEqual(float(torch.linalg.vector_norm(pos_out[0, 0]).item()), 3.0, places=4)
        self.assertGreater(float(pos_out[0, 0, 0].item()), float(pos_out[0, 0, 1].item()))

    def test_weight_clip_embeddings_fusion(self):
        pos_stack = torch.stack([
            torch.full((4, 8), 2.0),
            torch.full((4, 8), 2.0),
        ], dim=0)
        neg_stack = torch.zeros_like(pos_stack)

        pos_out, neg_out = weight_clip_embeddings_fusion(pos_stack, neg_stack, [1.0, 0.5])
        self.assertEqual(tuple(pos_out.shape), (2, 4, 8))
        self.assertEqual(tuple(neg_out.shape), (2, 4, 8))
        self.assertAlmostEqual(float(pos_out[0, 0, 0].item()), 2.0, places=5)
        self.assertAlmostEqual(float(pos_out[1, 0, 0].item()), 1.0, places=5)

    def test_pack_ip_adapter_slot_embed_cfg_shapes(self):
        pos = torch.ones((3, 4, 8), dtype=torch.float32)
        neg = torch.zeros((3, 4, 8), dtype=torch.float32)

        cfg_tensor = pack_ip_adapter_slot_embed(pos, neg, do_cfg=True)
        no_cfg_tensor = pack_ip_adapter_slot_embed(pos, neg, do_cfg=False)
        self.assertEqual(tuple(cfg_tensor.shape), (2, 3, 4, 8))
        self.assertEqual(tuple(no_cfg_tensor.shape), (1, 3, 4, 8))

    def test_encode_slot_helpers_with_mock_pipe(self):
        pipe = _MockPipe()
        balanced = encode_style_slot_embed(pipe, ["s1", "s2", "s3"], [1.0, 0.5, 0.25], "balanced", do_cfg=True)
        fusion = encode_style_slot_embed(pipe, ["s1", "s2", "s3"], [1.0, 0.5, 0.25], "fusion", do_cfg=True)
        single = encode_single_slot_embed(pipe, "blank", do_cfg=True)
        multi_cfg = encode_multi_slot_embed(pipe, ["o1", "o2", "o3"], do_cfg=True)
        multi_nocfg = encode_multi_slot_embed(pipe, ["o1", "o2"], do_cfg=False)

        self.assertEqual(tuple(balanced.shape), (2, 1, 4, 8))
        self.assertEqual(tuple(fusion.shape), (2, 3, 4, 8))
        self.assertEqual(tuple(single.shape), (2, 1, 4, 8))
        self.assertEqual(tuple(multi_cfg.shape), (2, 3, 4, 8))
        self.assertEqual(tuple(multi_nocfg.shape), (1, 2, 4, 8))

    def test_auto_region_boxes_and_slot_mask_tensor(self):
        for n in range(1, 6):
            boxes = compute_auto_region_boxes(n)
            self.assertEqual(len(boxes), n)
        self.assertEqual(resolve_region_box("left", 1, 2), (0.0, 0.0, 0.56, 1.0))
        self.assertEqual(resolve_region_box("full", 0, 3), (0.0, 0.0, 1.0, 1.0))

        mask_tensor = build_slot_mask_tensor(
            [
                ((0.0, 0.0, 0.56, 1.0), 1.0),
                ((0.44, 0.0, 1.0, 1.0), 0.5),
            ],
            width=128,
            height=128,
        )
        self.assertEqual(tuple(mask_tensor.shape), (1, 2, 128, 128))
        self.assertGreater(float(mask_tensor[0, 0].max()), 0.9)
        self.assertLessEqual(float(mask_tensor[0, 1].max()), 0.55)
        self.assertGreater(float(mask_tensor[0, 1].max()), 0.40)

    def test_ip_adapter_controller_single_mixed_and_multi_object_flows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            style_path = os.path.join(tmpdir, "style.png")
            face_path = os.path.join(tmpdir, "face.png")
            obj1_path = os.path.join(tmpdir, "obj1.png")
            obj2_path = os.path.join(tmpdir, "obj2.png")
            obj3_path = os.path.join(tmpdir, "obj3.png")
            for p in (style_path, face_path, obj1_path, obj2_path, obj3_path):
                Image.new("RGB", (64, 64), (180, 120, 90)).save(p)

            def fake_extract(path, role="auto", **_kwargs):
                pil = Image.new("RGB", (64, 64), (100, 150, 200))
                if role == "face" or os.path.basename(path).startswith("face"):
                    return pil, "face"
                return pil, "object"

            with mock.patch.object(worker, "extract_subject", side_effect=fake_extract):
                # 1. Single face + style -> 2 slots, damped up.block_0[1], no masks
                pipe1 = _MockPipe()
                ctrl1 = worker.IPAdapterController(pipe1)
                cond1 = ctrl1.build_conditioning(
                    {
                        "style_images": [{"path": style_path, "weight": 1.0}],
                        "subject_images": [{"path": face_path, "strength": 0.80, "role": "face"}],
                        "width": 128,
                        "height": 128,
                    },
                    req_id="job_1",
                    total_steps=10,
                )
                self.assertIn("ip_adapter_image", cond1)
                self.assertNotIn("cross_attention_kwargs", cond1)
                self.assertEqual(len(ctrl1.last_scale), 2)
                self.assertAlmostEqual(ctrl1.last_scale[1]["up"]["block_0"][1], round(0.80 * 0.35, 3))

                # 2. Mixed face + object + style -> 3 slots with regional masks
                cond2 = ctrl1.build_conditioning(
                    {
                        "style_images": [{"path": style_path, "weight": 1.0}],
                        "subject_images": [
                            {"path": face_path, "strength": 0.90, "role": "face", "region": "left"},
                            {"path": obj1_path, "strength": 0.70, "role": "object", "region": "right"},
                        ],
                        "width": 128,
                        "height": 128,
                    },
                    req_id="job_2",
                    total_steps=10,
                )
                self.assertEqual(len(cond2["ip_adapter_image_embeds"]), 3)
                masks2 = cond2["cross_attention_kwargs"]["ip_adapter_masks"]
                self.assertEqual(len(masks2), 3)
                self.assertIsNone(masks2[0])
                self.assertEqual(tuple(masks2[1].shape), (1, 1, 128, 128))
                self.assertEqual(tuple(masks2[2].shape), (1, 1, 128, 128))
                self.assertTrue(ctrl1.has_regional_masks)

                neutral = ctrl1.neutralize_for_inpaint()
                self.assertEqual(len(neutral["ip_adapter_image"]), 3)
                self.assertEqual(pipe1.scales_history[-1], [0.0, 0.0, 0.0])

                # 3. Three objects (no face) -> 2 slots with 3-image mask tensor in slot 1
                cond3 = ctrl1.build_conditioning(
                    {
                        "subject_images": [
                            {"path": obj1_path, "strength": 0.80, "role": "object"},
                            {"path": obj2_path, "strength": 0.60, "role": "object"},
                            {"path": obj3_path, "strength": 0.40, "role": "object"},
                        ],
                        "width": 128,
                        "height": 128,
                    },
                    req_id="job_3",
                    total_steps=10,
                )
                self.assertEqual(len(cond3["ip_adapter_image_embeds"]), 2)
                masks3 = cond3["cross_attention_kwargs"]["ip_adapter_masks"]
                self.assertEqual(len(masks3), 2)
                self.assertIsNone(masks3[0])
                self.assertEqual(tuple(masks3[1].shape), (1, 3, 128, 128))


if __name__ == "__main__":
    unittest.main()
