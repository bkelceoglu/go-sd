"""ADetailer-style region detection (NudeNet) and feathered SDXL inpaint refinement."""

from __future__ import annotations

import os
import tempfile
from typing import Any

from PIL import Image, ImageFilter

_FACE_CLASSES = {"FACE_FEMALE", "FACE_MALE"}
_ANATOMY_CLASSES = {
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "BUTTOCKS_EXPOSED",
    "ANUS_EXPOSED",
}
_MODE_TARGETS = {
    "auto": _FACE_CLASSES | _ANATOMY_CLASSES,
    "faces": _FACE_CLASSES,
    "anatomy": _ANATOMY_CLASSES,
}


def select_target_classes(mode: str) -> set[str]:
    return _MODE_TARGETS.get((mode or "auto").strip().lower(), _MODE_TARGETS["auto"])


def compute_padded_crop(
    box: list[int],
    img_w: int,
    img_h: int,
    pad_ratio: float = 0.25,
) -> tuple[int, int, int, int]:
    """Expand [x, y, w, h] into a centered square crop and clamp inside image bounds."""
    x, y, w, h = box
    side = max(8, int(max(w, h) * (1.0 + 2.0 * pad_ratio)))
    half = side // 2
    cx = x + w // 2
    cy = y + h // 2
    x1 = max(0, cx - half)
    y1 = max(0, cy - half)
    x2 = min(img_w, cx + half)
    y2 = min(img_h, cy + half)
    if x2 - x1 < 8:
        x2 = min(img_w, x1 + 8)
        x1 = max(0, x2 - 8)
    if y2 - y1 < 8:
        y2 = min(img_h, y1 + 8)
        y1 = max(0, y2 - 8)
    return x1, y1, x2, y2


def _compute_inpaint_dims(crop_w: int, crop_h: int, max_side: int = 768) -> tuple[int, int]:
    """Preserve crop aspect ratio up to max_side, rounded to multiples of 8."""
    if crop_w >= crop_h:
        inpaint_w = max_side
        inpaint_h = max(64, (int(round(max_side * crop_h / max(1, crop_w))) // 8) * 8)
    else:
        inpaint_h = max_side
        inpaint_w = max(64, (int(round(max_side * crop_w / max(1, crop_h))) // 8) * 8)
    return inpaint_w, inpaint_h


def build_feathered_mask(
    crop_w: int,
    crop_h: int,
    box: list[int],
    crop_origin: tuple[int, int],
    blur_radius: int = 12,
) -> Image.Image:
    """Create a soft feathered mask inside the crop for seamless inpaint blending."""
    ox, oy = crop_origin
    bx, by, bw, bh = box
    rel_x1 = max(0, bx - ox)
    rel_y1 = max(0, by - oy)
    rel_x2 = min(crop_w, rel_x1 + bw)
    rel_y2 = min(crop_h, rel_y1 + bh)

    mask = Image.new("L", (crop_w, crop_h), 0)
    fill = Image.new("L", (max(1, rel_x2 - rel_x1), max(1, rel_y2 - rel_y1)), 255)
    mask.paste(fill, (rel_x1, rel_y1))
    return mask.filter(ImageFilter.GaussianBlur(radius=blur_radius))


class RegionDetailer:
    """Lazy-loaded NudeNet detector + zero-VRAM-overhead SDXL inpaint refiner."""

    def __init__(self, detector: Any = None) -> None:
        self._detector = detector

    def _ensure_detector(self) -> Any:
        if self._detector is None:
            from nudenet import NudeDetector

            self._detector = NudeDetector()
        return self._detector

    def detect_regions(self, image: Image.Image, mode: str, min_score: float = 0.35) -> list[dict[str, Any]]:
        detector = self._ensure_detector()
        targets = select_target_classes(mode)
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp_path = tmp.name
            image.save(tmp_path, format="PNG")
            raw = detector.detect(tmp_path) or []
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

        filtered = [
            det
            for det in raw
            if det.get("class") in targets and float(det.get("score", 0.0)) >= min_score
        ]
        filtered.sort(key=lambda d: float(d.get("score", 0.0)), reverse=True)
        return filtered[:4]

    def refine_image(
        self,
        pipe: Any,
        image: Image.Image,
        prompt_kwargs: dict[str, Any],
        ip_kwargs: dict[str, Any],
        generator: Any,
        req: dict[str, Any],
        emit_stage: Any = None,
        inpaint_factory: Any = None,
        ip_ctrl: Any = None,
    ) -> Image.Image:
        mode = str(req.get("detailer_mode") or "auto")
        min_score = max(0.20, min(0.85, float(req.get("detailer_confidence") or 0.35)))
        denoise = max(0.15, min(0.65, float(req.get("detailer_denoise") or 0.35)))
        cfg_scale = float(req.get("cfg_scale", 6.0))

        detections = self.detect_regions(image, mode, min_score=min_score)
        if not detections:
            return image

        if inpaint_factory is None:
            from diffusers import StableDiffusionXLInpaintPipeline

            inpaint_pipe = StableDiffusionXLInpaintPipeline.from_pipe(pipe)
        else:
            inpaint_pipe = inpaint_factory(pipe)

        result_img = image.copy()
        neutralized = False
        try:
            for idx, det in enumerate(detections, start=1):
                if emit_stage:
                    emit_stage(f"ADetailer refining {det['class']} ({idx}/{len(detections)})...")
                active_ip_kwargs = ip_kwargs
                needs_neutralize = (
                    det["class"] not in _FACE_CLASSES
                    or bool(getattr(ip_ctrl, "has_regional_masks", False))
                )
                if (
                    needs_neutralize
                    and ip_ctrl is not None
                    and getattr(ip_ctrl, "loaded_key", None) is not None
                ):
                    active_ip_kwargs = ip_ctrl.neutralize_for_inpaint()
                    neutralized = True
                elif neutralized and ip_ctrl is not None:
                    ip_ctrl.restore_last_scale()
                    neutralized = False

                x1, y1, x2, y2 = compute_padded_crop(det["box"], result_img.width, result_img.height)
                crop = result_img.crop((x1, y1, x2, y2))
                mask = build_feathered_mask(crop.width, crop.height, det["box"], (x1, y1))

                inpaint_w, inpaint_h = _compute_inpaint_dims(crop.width, crop.height)
                crop_resized = crop.resize((inpaint_w, inpaint_h), Image.Resampling.LANCZOS)
                mask_resized = mask.resize((inpaint_w, inpaint_h), Image.Resampling.BILINEAR)

                out = inpaint_pipe(
                    image=crop_resized,
                    mask_image=mask_resized,
                    **prompt_kwargs,
                    width=inpaint_w,
                    height=inpaint_h,
                    strength=denoise,
                    num_inference_steps=16,
                    guidance_scale=cfg_scale,
                    generator=generator,
                    **active_ip_kwargs,
                ).images[0]

                refined_crop = out.resize((crop.width, crop.height), Image.Resampling.LANCZOS)
                blended = Image.composite(refined_crop, crop, mask)
                result_img.paste(blended, (x1, y1))
        finally:
            if ip_ctrl is not None:
                ip_ctrl.restore_last_scale()

        return result_img
