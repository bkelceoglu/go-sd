"""SDXL Inpaint (Only Masked / Whole Picture) and Img2Img editing pass."""

from __future__ import annotations

from typing import Any

from PIL import Image, ImageFilter


def align_dims(width: int, height: int, max_side: int = 1024) -> tuple[int, int]:
    """Scale dimensions proportionally so longest side fits max_side and both are multiples of 8."""
    w = max(64, int(width))
    h = max(64, int(height))
    scale = min(1.0, max_side / max(w, h)) if max(w, h) > max_side else (max_side / max(w, h))
    if max(w, h) <= max_side:
        scale = max_side / max(w, h)
    out_w = max(64, (int(round(w * scale)) // 8) * 8)
    out_h = max(64, (int(round(h * scale)) // 8) * 8)
    return out_w, out_h


def compute_padded_crop_box(
    mask: Image.Image,
    img_w: int,
    img_h: int,
    padding: int = 48,
) -> tuple[int, int, int, int] | None:
    """Return (left, top, right, bottom) around non-zero mask pixels with context padding."""
    binary = mask.convert("L").point(lambda p: 255 if p > 16 else 0)
    bbox = binary.getbbox()
    if bbox is None:
        return None
    pad = max(0, int(padding))
    left = max(0, bbox[0] - pad)
    top = max(0, bbox[1] - pad)
    right = min(img_w, bbox[2] + pad)
    bottom = min(img_h, bbox[3] + pad)
    return left, top, right, bottom


def feather_mask(mask: Image.Image, blur_radius: int = 10) -> Image.Image:
    """Apply Gaussian feathering to mask edges for seamless compositing."""
    gray = mask.convert("L")
    radius = max(0, int(blur_radius))
    if radius <= 0:
        return gray
    return gray.filter(ImageFilter.GaussianBlur(radius=radius))


_LAMA_INSTANCE: Any = None
_CN_CACHE: dict[str, Any] = {"repo_id": None, "model": None}


def _get_lama_model(lama_factory: Any = None) -> Any:
    global _LAMA_INSTANCE
    if lama_factory is not None:
        return lama_factory()
    if _LAMA_INSTANCE is None:
        import warnings
        import torch
        from simple_lama_inpainting import SimpleLama

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning, message=r".*torch\.jit\.load.*")
            _LAMA_INSTANCE = SimpleLama(device=torch.device("cpu"))
    return _LAMA_INSTANCE


def _get_controlnet_model(repo_id: str, cache_dir: str, dtype: Any, device: Any, controlnet_factory: Any = None) -> Any:
    if controlnet_factory is not None:
        return controlnet_factory(repo_id)
    if _CN_CACHE["repo_id"] == repo_id and _CN_CACHE["model"] is not None:
        return _CN_CACHE["model"]
    from diffusers import ControlNetModel

    kwargs = {"torch_dtype": dtype}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    model = ControlNetModel.from_pretrained(repo_id, **kwargs).to(device)
    _CN_CACHE["repo_id"] = repo_id
    _CN_CACHE["model"] = model
    return model


def extract_control_map(src: Image.Image, preprocessor: str = "canny") -> Image.Image:
    """Convert a sketch or reference image into a black-background white-line ControlNet map."""
    import cv2
    import numpy as np

    gray = cv2.cvtColor(np.array(src.convert("RGB")), cv2.COLOR_RGB2GRAY)
    mode = (preprocessor or "canny").strip().lower()
    if mode == "sketch_invert":
        inv = 255 - gray
        _, clean = cv2.threshold(inv, 24, 255, cv2.THRESH_TOZERO)
        rgb = cv2.cvtColor(clean, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(rgb)

    edges = cv2.Canny(gray, 80, 180)
    return Image.fromarray(cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB))


def run_edit_pass(
    pipe: Any,
    req: dict,
    prompt_kwargs: dict,
    preview_fn: Any,
    generator: Any,
    req_id: str,
    make_callback_fn: Any,
    inpaint_factory: Any = None,
    img2img_factory: Any = None,
    lama_factory: Any = None,
    controlnet_factory: Any = None,
) -> tuple[Image.Image, int, int]:
    """Execute LaMa object removal, ControlNet sketch-to-art, masked inpaint, or img2img."""
    source_path = (req.get("edit_source_path") or "").strip()
    if not source_path:
        raise ValueError("edit_source_path is required")

    src = Image.open(source_path).convert("RGB")
    mode = (req.get("edit_mode") or "inpaint").strip().lower()
    denoise = max(0.15, min(0.98, float(req.get("edit_denoise") or 0.65)))
    steps = max(4, min(100, int(req.get("steps") or 24)))
    cfg_scale = float(req.get("cfg_scale") or 6.5)

    if mode == "controlnet":
        return _run_controlnet_edit(
            pipe, src, req, prompt_kwargs, steps, cfg_scale,
            preview_fn, generator, req_id, make_callback_fn, controlnet_factory,
        )

    if mode == "img2img":
        return _run_full_img2img(
            pipe, src, prompt_kwargs, denoise, steps, cfg_scale,
            preview_fn, generator, req_id, make_callback_fn, img2img_factory,
        )

    mask_path = (req.get("edit_mask_path") or "").strip()
    if not mask_path:
        raise ValueError("Mask is required for Inpaint / Object Eraser mode")

    raw_mask = Image.open(mask_path).convert("L")
    if raw_mask.size != src.size:
        raw_mask = raw_mask.resize(src.size, Image.Resampling.BILINEAR)

    if mode == "lama":
        return _run_lama_erase(src, raw_mask, req, lama_factory)

    inpaint_area = (req.get("edit_inpaint_area") or "only_masked").strip().lower()
    padding = int(req.get("edit_padding") if req.get("edit_padding") is not None else 48)
    mask_blur = int(req.get("edit_mask_blur") if req.get("edit_mask_blur") is not None else 10)
    fill_masked = bool(req.get("edit_fill_masked", False))

    if inpaint_area == "whole_picture":
        return _run_whole_inpaint(
            pipe, src, raw_mask, mask_blur, prompt_kwargs, denoise, steps, cfg_scale,
            preview_fn, generator, req_id, make_callback_fn, inpaint_factory, fill_masked,
        )

    return _run_only_masked_inpaint(
        pipe, src, raw_mask, padding, mask_blur, prompt_kwargs, denoise, steps, cfg_scale,
        preview_fn, generator, req_id, make_callback_fn, inpaint_factory, fill_masked,
    )


def _prefill_masked_region(img: Image.Image, mask: Image.Image) -> Image.Image:
    """Replace masked pixels with surrounding color/texture so object erasure does not echo original pixels."""
    try:
        import cv2
        import numpy as np

        rgb = np.array(img.convert("RGB"))
        m = np.array(mask.convert("L"))
        binary = (m > 16).astype(np.uint8) * 255
        kernel = np.ones((7, 7), np.uint8)
        dilated = cv2.dilate(binary, kernel, iterations=1)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        filled_bgr = cv2.inpaint(bgr, dilated, 12, cv2.INPAINT_TELEA)
        return Image.fromarray(cv2.cvtColor(filled_bgr, cv2.COLOR_BGR2RGB))
    except Exception:
        blurred = img.filter(ImageFilter.GaussianBlur(radius=24))
        return Image.composite(blurred, img, mask.convert("L"))


def _wrap_xpu_safe_scheduler(scheduler: Any):
    """Avoid Intel XPU `(timesteps == t).nonzero()` returning empty in diffusers schedulers."""
    orig_fn = getattr(scheduler, "index_for_timestep", None)
    if orig_fn is None:
        return lambda: None

    def safe_index_for_timestep(timestep: Any, schedule_timesteps: Any = None) -> int:
        st = schedule_timesteps if schedule_timesteps is not None else scheduler.timesteps
        t_cpu = timestep.detach().cpu() if hasattr(timestep, "detach") else timestep
        st_cpu = st.detach().cpu() if hasattr(st, "detach") else st
        return orig_fn(t_cpu, st_cpu)

    scheduler.index_for_timestep = safe_index_for_timestep
    return lambda: setattr(scheduler, "index_for_timestep", orig_fn)


def _run_controlnet_edit(
    pipe: Any,
    src: Image.Image,
    req: dict,
    prompt_kwargs: dict,
    steps: int,
    cfg_scale: float,
    preview_fn: Any,
    generator: Any,
    req_id: str,
    make_callback_fn: Any,
    controlnet_factory: Any,
) -> tuple[Image.Image, int, int]:
    repo_id = (req.get("controlnet_repo_id") or "diffusers/controlnet-canny-sdxl-1.0-small").strip()
    cache_dir = (req.get("controlnet_cache_dir") or "").strip()
    preprocessor = (req.get("controlnet_preprocessor") or "canny").strip().lower()
    cn_scale = max(0.1, min(1.5, float(req.get("controlnet_scale") or 0.75)))
    cn_end = max(0.2, min(1.0, float(req.get("controlnet_end") or 0.85)))

    target_w, target_h = align_dims(src.width, src.height, max_side=max(src.width, src.height, 1024))
    control_map = extract_control_map(src, preprocessor=preprocessor)
    if control_map.size != (target_w, target_h):
        control_map = control_map.resize((target_w, target_h), Image.Resampling.LANCZOS)

    if callable(controlnet_factory):
        cn_pipe = controlnet_factory(pipe, repo_id)
    else:
        from diffusers import StableDiffusionXLControlNetPipeline

        cn_dtype = pipe.unet.dtype if hasattr(pipe, "unet") else pipe.dtype
        cn_device = pipe.unet.device if hasattr(pipe, "unet") else pipe.device
        cn_model = _get_controlnet_model(repo_id, cache_dir, cn_dtype, cn_device)
        cn_pipe = StableDiffusionXLControlNetPipeline.from_pipe(pipe, controlnet=cn_model)

    cb = make_callback_fn(req_id, steps, preview_fn, f"ControlNet ({preprocessor})...")
    restore_scheduler = _wrap_xpu_safe_scheduler(getattr(cn_pipe, "scheduler", None))
    try:
        out = cn_pipe(
            **prompt_kwargs,
            image=control_map,
            width=target_w,
            height=target_h,
            num_inference_steps=steps,
            guidance_scale=cfg_scale,
            controlnet_conditioning_scale=cn_scale,
            control_guidance_end=cn_end,
            generator=generator,
            callback_on_step_end=cb,
            callback_on_step_end_tensor_inputs=["latents"],
        ).images[0]
    finally:
        restore_scheduler()
    if out.size != src.size:
        out = out.resize(src.size, Image.Resampling.LANCZOS)
    return out, src.width, src.height


def _run_lama_erase(
    src: Image.Image,
    raw_mask: Image.Image,
    req: dict,
    lama_factory: Any,
) -> tuple[Image.Image, int, int]:
    if compute_padded_crop_box(raw_mask, src.width, src.height, padding=0) is None:
        raise ValueError("Mask is empty; paint the object to remove")

    # Slightly dilate the binary mask to cleanly capture bright fringes around the object
    dilated_mask = raw_mask.point(lambda p: 255 if p > 16 else 0).filter(ImageFilter.MaxFilter(7))
    lama = _get_lama_model(lama_factory)
    out = lama(src, dilated_mask).convert("RGB")
    if out.size != src.size:
        out = out.resize(src.size, Image.Resampling.LANCZOS)

    mask_blur = int(req.get("edit_mask_blur") if req.get("edit_mask_blur") is not None else 6)
    soft_mask = feather_mask(dilated_mask, blur_radius=min(8, max(2, mask_blur)))
    return Image.composite(out, src, soft_mask), src.width, src.height


def _create_inpaint_pipe(pipe: Any, inpaint_factory: Any) -> Any:
    if inpaint_factory is not None:
        return inpaint_factory(pipe)
    from diffusers import StableDiffusionXLInpaintPipeline

    return StableDiffusionXLInpaintPipeline.from_pipe(pipe)


def _create_img2img_pipe(pipe: Any, img2img_factory: Any) -> Any:
    if img2img_factory is not None:
        return img2img_factory(pipe)
    from diffusers import StableDiffusionXLImg2ImgPipeline

    return StableDiffusionXLImg2ImgPipeline.from_pipe(pipe)


def _run_full_img2img(
    pipe: Any,
    src: Image.Image,
    prompt_kwargs: dict,
    denoise: float,
    steps: int,
    cfg_scale: float,
    preview_fn: Any,
    generator: Any,
    req_id: str,
    make_callback_fn: Any,
    img2img_factory: Any,
) -> tuple[Image.Image, int, int]:
    target_w, target_h = align_dims(src.width, src.height, max_side=max(src.width, src.height, 1024))
    resized_src = src.resize((target_w, target_h), Image.Resampling.LANCZOS) if src.size != (target_w, target_h) else src
    img2img_pipe = _create_img2img_pipe(pipe, img2img_factory)
    effective_steps = max(1, int(steps * denoise))
    cb = make_callback_fn(req_id, effective_steps, preview_fn, "Editing full image (Img2Img)...")
    out = img2img_pipe(
        image=resized_src,
        **prompt_kwargs,
        strength=denoise,
        num_inference_steps=steps,
        guidance_scale=cfg_scale,
        generator=generator,
        callback_on_step_end=cb,
        callback_on_step_end_tensor_inputs=["latents"],
    ).images[0]
    if out.size != src.size:
        out = out.resize(src.size, Image.Resampling.LANCZOS)
    return out, src.width, src.height


def _run_only_masked_inpaint(
    pipe: Any,
    src: Image.Image,
    raw_mask: Image.Image,
    padding: int,
    mask_blur: int,
    prompt_kwargs: dict,
    denoise: float,
    steps: int,
    cfg_scale: float,
    preview_fn: Any,
    generator: Any,
    req_id: str,
    make_callback_fn: Any,
    inpaint_factory: Any,
    fill_masked: bool = False,
) -> tuple[Image.Image, int, int]:
    box = compute_padded_crop_box(raw_mask, src.width, src.height, padding=padding)
    if box is None:
        raise ValueError("Mask is empty; paint the region to edit or switch to Full Img2Img mode")

    crop_img = src.crop(box)
    crop_mask = raw_mask.crop(box)
    seed_crop = _prefill_masked_region(crop_img, crop_mask) if fill_masked else crop_img
    inpaint_w, inpaint_h = align_dims(crop_img.width, crop_img.height, max_side=1024)
    img_in = seed_crop.resize((inpaint_w, inpaint_h), Image.Resampling.LANCZOS)
    mask_in = crop_mask.resize((inpaint_w, inpaint_h), Image.Resampling.BILINEAR)

    inpaint_pipe = _create_inpaint_pipe(pipe, inpaint_factory)
    effective_steps = max(1, int(steps * denoise))
    cb = make_callback_fn(req_id, effective_steps, preview_fn, f"Inpainting region ({inpaint_w}x{inpaint_h})...")
    edited_crop = inpaint_pipe(
        image=img_in,
        mask_image=mask_in,
        **prompt_kwargs,
        width=inpaint_w,
        height=inpaint_h,
        strength=denoise,
        num_inference_steps=steps,
        guidance_scale=cfg_scale,
        generator=generator,
        callback_on_step_end=cb,
        callback_on_step_end_tensor_inputs=["latents"],
    ).images[0]

    edited_crop = edited_crop.resize(crop_img.size, Image.Resampling.LANCZOS)
    soft_mask = feather_mask(crop_mask, blur_radius=mask_blur)
    composited_crop = Image.composite(edited_crop, crop_img, soft_mask)

    final_img = src.copy()
    final_img.paste(composited_crop, (box[0], box[1]))
    return final_img, src.width, src.height


def _run_whole_inpaint(
    pipe: Any,
    src: Image.Image,
    raw_mask: Image.Image,
    mask_blur: int,
    prompt_kwargs: dict,
    denoise: float,
    steps: int,
    cfg_scale: float,
    preview_fn: Any,
    generator: Any,
    req_id: str,
    make_callback_fn: Any,
    inpaint_factory: Any,
    fill_masked: bool = False,
) -> tuple[Image.Image, int, int]:
    if compute_padded_crop_box(raw_mask, src.width, src.height, padding=0) is None:
        raise ValueError("Mask is empty; paint the region to edit or switch to Full Img2Img mode")

    seed_src = _prefill_masked_region(src, raw_mask) if fill_masked else src
    inpaint_w, inpaint_h = align_dims(src.width, src.height, max_side=max(src.width, src.height, 1024))
    img_in = seed_src.resize((inpaint_w, inpaint_h), Image.Resampling.LANCZOS) if seed_src.size != (inpaint_w, inpaint_h) else seed_src
    mask_in = raw_mask.resize((inpaint_w, inpaint_h), Image.Resampling.BILINEAR) if raw_mask.size != (inpaint_w, inpaint_h) else raw_mask

    inpaint_pipe = _create_inpaint_pipe(pipe, inpaint_factory)
    effective_steps = max(1, int(steps * denoise))
    cb = make_callback_fn(req_id, effective_steps, preview_fn, "Inpainting (whole picture context)...")
    out = inpaint_pipe(
        image=img_in,
        mask_image=mask_in,
        **prompt_kwargs,
        width=inpaint_w,
        height=inpaint_h,
        strength=denoise,
        num_inference_steps=steps,
        guidance_scale=cfg_scale,
        generator=generator,
        callback_on_step_end=cb,
        callback_on_step_end_tensor_inputs=["latents"],
    ).images[0]

    if out.size != src.size:
        out = out.resize(src.size, Image.Resampling.LANCZOS)
    soft_mask = feather_mask(raw_mask, blur_radius=mask_blur)
    return Image.composite(out, src, soft_mask), src.width, src.height
