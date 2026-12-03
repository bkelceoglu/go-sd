"""Regression tests ensuring engine modules never poison PEFT/model weights as inference tensors."""

from __future__ import annotations

import os
import unittest

import torch
import torch.nn as nn
from peft import LoraConfig, inject_adapter_in_model


class InferenceSafetyTests(unittest.TestCase):
    def test_no_inference_mode_in_engine_modules(self) -> None:
        engine_dir = os.path.dirname(__file__)
        for filename in ("worker.py", "prompt_encoder.py", "detailer.py"):
            with open(os.path.join(engine_dir, filename), encoding="utf-8") as fh:
                src = fh.read()
            self.assertNotIn(
                "inference_mode",
                src,
                f"{filename} must use torch.no_grad() instead of torch.inference_mode()",
            )

    def test_peft_adapter_survives_no_grad_dtype_cast_and_reactivation(self) -> None:
        model = nn.Sequential(nn.Linear(16, 16))
        cfg = LoraConfig(r=4, target_modules=["0"])
        inject_adapter_in_model(cfg, model, adapter_name="active_lora")

        with torch.no_grad():
            model.to(dtype=torch.bfloat16)

        self.assertTrue(all(not p.is_inference() for p in model.parameters()))
        for mod in model.modules():
            if hasattr(mod, "set_adapter"):
                mod.set_adapter(["active_lora"])


if __name__ == "__main__":
    unittest.main()
