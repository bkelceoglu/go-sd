# LoRA Models (`models/Lora/`)

Place SDXL `.safetensors` LoRA files in this directory. They are automatically discovered by `GET /api/loras` and appear in the Studio LoRA selector.

## Auto-Matching (`catalog.json`)

When the UI LoRA selector is set to **Auto (Smart Match)**, GO-SD reads optional rules from `catalog.json` to pick the best LoRA for the active style preset and prompt keywords:

```json
[
  {
    "id": "anatomy_detail_xl",
    "name": "Anatomy & Skin Detail XL",
    "filename": "anatomy_detail_xl.safetensors",
    "default_weight": 0.7,
    "trigger_words": "detailed skin, natural anatomy",
    "style_ids": ["erotic_boudoir", "realistic_photo"],
    "keywords": ["nude", "naked", "boudoir", "intimate"]
  }
]
```
