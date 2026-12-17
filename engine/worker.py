#!/usr/bin/env python3
"""
Headless Micro-Worker for Stable Diffusion XL + Dual IP-Adapter Plus (InstantStyle & Face/Pet Identity).
Communicates with the Go orchestrator via stdin/stdout JSON-RPC.
Zero WebUI, zero Gradio, zero HTTP server overhead.
"""

import argparse
import base64
import gc
import io
import json
import os
import sys
import time

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("DIFFUSERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")

_ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
if _ENGINE_DIR not in sys.path:
    sys.path.insert(0, _ENGINE_DIR)


def emit_json(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def select_device():
    import torch

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu", torch.bfloat16
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def flush_device_cache(target_device: str) -> None:
    import torch

    if target_device == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.empty_cache()
    elif target_device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


from subject_extractor import (
    extract_subject,
    normalize_subject_role,
    pad_to_square_rgb,
)


def prepare_reference_pil(image_path: str):
    """Loads an image, applies EXIF orientation, and square-pads without cropping."""
    from PIL import Image, ImageOps

    with Image.open(image_path) as raw_img:
        rgb = ImageOps.exif_transpose(raw_img).convert("RGB")
    return pad_to_square_rgb(rgb, 512)


def prepare_subject_pil(image_path: str, cache_dir: str | None = None):
    """Backward-compatible wrapper returning (prepared_pil, is_human_face)."""
    pil_img, resolved_role = extract_subject(image_path, role="auto", cache_dir=cache_dir)
    return pil_img, resolved_role == "face"


def _extract_style_specs(req: dict) -> list[tuple[str, float]]:
    """Collect ordered (path, weight) pairs from style_images with single-path fallback."""
    specs: list[tuple[str, float]] = []
    for item in req.get("style_images") or []:
        if not isinstance(item, dict):
            continue
        path = (item.get("path") or "").strip()
        if path and os.path.isfile(path):
            raw_w = item.get("weight", 1.0)
            weight = max(0.05, min(1.0, float(1.0 if raw_w is None or raw_w <= 0 else raw_w)))
            specs.append((path, weight))
    if specs:
        return specs

    single_path = (req.get("style_image_path") or "").strip()
    if single_path and os.path.isfile(single_path):
        return [(single_path, 1.0)]
    return []


def _normalize_subject_region(region: str | None) -> str:
    cleaned = (region or "auto").strip().lower()
    if cleaned in {"left", "right", "center", "top_left", "top_right", "full"}:
        return cleaned
    return "auto"


def _extract_subject_specs(req: dict) -> list[dict]:
    """Collect ordered subject conditioning specs with single-path backward fallback."""
    default_strength = float(req.get("subject_strength", 0.75) or 0.75)
    specs: list[dict] = []
    for item in req.get("subject_images") or []:
        if not isinstance(item, dict):
            continue
        path = (item.get("path") or "").strip()
        if not path or not os.path.isfile(path):
            continue
        raw_s = item.get("strength")
        strength = max(0.20, min(1.20, float(default_strength if raw_s is None or raw_s <= 0 else raw_s)))
        specs.append({
            "path": path,
            "strength": strength,
            "role": normalize_subject_role(item.get("role")),
            "region": _normalize_subject_region(item.get("region")),
        })
    if specs:
        return specs

    single_path = (req.get("subject_image_path") or "").strip()
    if single_path and os.path.isfile(single_path):
        return [{
            "path": single_path,
            "strength": max(0.20, min(1.20, default_strength)),
            "role": "auto",
            "region": "auto",
        }]
    return []


class IPAdapterController:
    """Manages lazy loading and dynamic 2/3-slot (Style + Face + Object) conditioning on SDXL."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.loaded_key = None
        self.last_scale = None
        self.slot_count = 0
        self.has_regional_masks = False
        from PIL import Image

        self.blank_pil = Image.new("RGB", (224, 224), (128, 128, 128))

    def build_conditioning(self, req: dict, req_id: str, total_steps: int) -> dict:
        style_specs = _extract_style_specs(req)
        subject_specs = _extract_subject_specs(req)
        if not style_specs and not subject_specs:
            return self._clear_conditioning()

        extracted = self._prepare_subjects(subject_specs, req)
        face_items = [item for item in extracted if item["resolved_role"] == "face"]
        object_items = [item for item in extracted if item["resolved_role"] != "face"]
        use_three_slots = len(face_items) > 0 and len(object_items) > 0

        weight_names, mode_label = self._resolve_adapter_weights(req, face_items, object_items)
        self._ensure_loaded(req, req_id, total_steps, weight_names, mode_label)

        has_style = len(style_specs) > 0
        scales = self._build_slot_scales(req, has_style, use_three_slots, face_items, object_items)
        self.last_scale = scales
        self.pipe.set_ip_adapter_scale(self.last_scale)

        use_masks = len(extracted) >= 2
        self.has_regional_masks = use_masks

        if not use_three_slots and len(style_specs) <= 1 and len(extracted) <= 1:
            style_img = prepare_reference_pil(style_specs[0][0]) if has_style else self.blank_pil
            subject_img = extracted[0]["pil"] if extracted else self.blank_pil
            return {"ip_adapter_image": [style_img, subject_img]}

        return self._build_embed_conditioning(
            req, style_specs, extracted, face_items, object_items, use_three_slots, use_masks
        )

    def _clear_conditioning(self) -> dict:
        self.has_regional_masks = False
        if self.loaded_key is not None:
            slots = max(2, self.slot_count)
            self.last_scale = [0.0] * slots
            self.pipe.set_ip_adapter_scale(self.last_scale)
            return {"ip_adapter_image": [self.blank_pil] * slots}
        self.last_scale = None
        return {}

    @staticmethod
    def _prepare_subjects(subject_specs: list[dict], req: dict) -> list[dict]:
        cache_dir = req.get("ip_cache_dir")
        fg_repo = req.get("fg_model_repo") or ""
        fg_file = req.get("fg_model_file") or "u2netp.onnx"
        prepared: list[dict] = []
        for idx, spec in enumerate(subject_specs):
            pil_img, resolved_role = extract_subject(
                spec["path"],
                role=spec["role"],
                cache_dir=cache_dir,
                fg_repo=fg_repo,
                fg_file=fg_file,
            )
            prepared.append({
                "global_idx": idx,
                "pil": pil_img,
                "strength": spec["strength"],
                "region": spec["region"],
                "resolved_role": resolved_role,
            })
        return prepared

    @staticmethod
    def _resolve_adapter_weights(req: dict, face_items: list[dict], object_items: list[dict]) -> tuple[tuple[str, ...], str]:
        general_w = req.get("ip_weight_name") or "ip-adapter-plus_sdxl_vit-h.safetensors"
        face_w = req.get("ip_face_weight_name") or "ip-adapter-plus-face_sdxl_vit-h.safetensors"
        if face_items and object_items:
            return (general_w, face_w, general_w), "Multi-Subject Scene"
        if face_items:
            return (general_w, face_w), "Portrait Face"
        return (general_w, general_w), "Subject/Style"

    def _build_slot_scales(
        self,
        req: dict,
        has_style: bool,
        use_three_slots: bool,
        face_items: list[dict],
        object_items: list[dict],
    ) -> list:
        style_strength = float(req.get("style_strength", 0.9))
        layout_ratio = float(req.get("style_layout_ratio", 0.45))
        style_scale = (
            {
                "down": {"block_2": [0.0, round(style_strength * layout_ratio, 3)]},
                "up": {"block_0": [0.0, style_strength, 0.0]},
            }
            if has_style
            else 0.0
        )

        if use_three_slots:
            face_max = max(item["strength"] for item in face_items)
            obj_max = max(item["strength"] for item in object_items)
            return [
                style_scale,
                self._build_subject_scale(face_max, is_human_face=True, has_style=has_style),
                self._build_subject_scale(obj_max, is_human_face=False, has_style=has_style),
            ]

        active_items = face_items or object_items
        if not active_items:
            return [style_scale, 0.0]
        subj_max = max(item["strength"] for item in active_items)
        return [
            style_scale,
            self._build_subject_scale(subj_max, is_human_face=bool(face_items), has_style=has_style),
        ]

    def _build_embed_conditioning(
        self,
        req: dict,
        style_specs: list[tuple[str, float]],
        extracted: list[dict],
        face_items: list[dict],
        object_items: list[dict],
        use_three_slots: bool,
        use_masks: bool,
    ) -> dict:
        from reference_blender import (
            encode_multi_slot_embed,
            encode_single_slot_embed,
            encode_style_slot_embed,
        )

        do_cfg = float(req.get("cfg_scale", 6.0)) > 1.0
        blend_mode = (req.get("style_blend_mode") or "balanced").strip().lower()
        if style_specs:
            style_pils = [prepare_reference_pil(path) for path, _ in style_specs]
            weights = [weight for _, weight in style_specs]
            style_embed = encode_style_slot_embed(self.pipe, style_pils, weights, blend_mode, do_cfg)
        else:
            style_embed = encode_single_slot_embed(self.pipe, self.blank_pil, do_cfg)

        slot_groups = [face_items, object_items] if use_three_slots else [face_items or object_items]
        embeds = [style_embed]
        masks = [None]
        width = int(req.get("width", 1024))
        height = int(req.get("height", 1024))
        total_subjects = len(extracted)

        for group in slot_groups:
            if not group:
                embeds.append(encode_single_slot_embed(self.pipe, self.blank_pil, do_cfg))
                masks.append(None)
                continue
            pils = [item["pil"] for item in group]
            embeds.append(
                encode_multi_slot_embed(self.pipe, pils, do_cfg)
                if len(pils) > 1
                else encode_single_slot_embed(self.pipe, pils[0], do_cfg)
            )
            masks.append(self._build_group_mask(group, total_subjects, width, height) if use_masks else None)

        out: dict = {"ip_adapter_image_embeds": embeds}
        if use_masks:
            out["cross_attention_kwargs"] = {"ip_adapter_masks": masks}
        return out

    @staticmethod
    def _build_group_mask(group: list[dict], total_subjects: int, width: int, height: int):
        from reference_blender import build_slot_mask_tensor, resolve_region_box

        max_s = max(item["strength"] for item in group)
        boxes_and_amps = [
            (resolve_region_box(item["region"], item["global_idx"], total_subjects), item["strength"] / max_s)
            for item in group
        ]
        return build_slot_mask_tensor(boxes_and_amps, width, height)

    def neutralize_for_inpaint(self) -> dict:
        if self.loaded_key is None:
            return {}
        slots = max(2, self.slot_count)
        self.pipe.set_ip_adapter_scale([0.0] * slots)
        return {"ip_adapter_image": [self.blank_pil] * slots}

    def restore_last_scale(self) -> None:
        if self.loaded_key is not None and self.last_scale is not None:
            self.pipe.set_ip_adapter_scale(self.last_scale)

    @staticmethod
    def _build_subject_scale(s: float, is_human_face: bool, has_style: bool = False) -> dict:
        style_block_scale = round(s * 0.35, 3) if has_style else s
        if is_human_face:
            return {
                "down": {"block_1": 0.0, "block_2": [round(s * 0.9, 3), s]},
                "mid": s,
                "up": {
                    "block_0": [s, style_block_scale, round(s * 0.9, 3)],
                    "block_1": [round(s * 0.15, 3), 0.0, 0.0],
                },
            }
        return {
            "down": {"block_1": 0.0, "block_2": [round(s * 0.8, 3), s]},
            "mid": round(s * 0.9, 3),
            "up": {
                "block_0": [round(s * 0.9, 3), style_block_scale, round(s * 0.8, 3)],
                "block_1": 0.0,
            },
        }

    def _ensure_loaded(
        self,
        req: dict,
        req_id: str,
        total_steps: int,
        weight_names: tuple[str, ...],
        mode_label: str,
    ) -> None:
        repo_id = req.get("ip_repo_id") or "h94/IP-Adapter"
        subfolder = req.get("ip_subfolder") or "sdxl_models"
        encoder_folder = req.get("ip_encoder_folder") or "models/image_encoder"
        cache_dir = req.get("ip_cache_dir") or None

        target_key = (repo_id, subfolder, weight_names, encoder_folder)
        if self.loaded_key == target_key:
            return

        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

        local_only = self._are_weights_cached(cache_dir, repo_id, subfolder, weight_names, encoder_folder)
        stage_msg = (
            f"Activating cached {mode_label} IP-Adapter on GPU..."
            if local_only
            else f"Downloading {mode_label} IP-Adapter (one-time setup)..."
        )
        emit_json({
            "status": "progress",
            "id": req_id,
            "step": 0,
            "total_steps": total_steps,
            "percentage": 4,
            "stage_message": stage_msg,
        })

        if self.loaded_key is not None:
            self.pipe.unload_ip_adapter()

        self.pipe.load_ip_adapter(
            repo_id,
            subfolder=[subfolder] * len(weight_names),
            weight_name=list(weight_names),
            image_encoder_folder=encoder_folder,
            cache_dir=cache_dir,
            local_files_only=local_only,
        )
        self._stabilize_ip_adapter_precision()
        self.loaded_key = target_key
        self.slot_count = len(weight_names)

    def _stabilize_ip_adapter_precision(self) -> None:
        """
        Keep CLIP vision encoder and Perceiver Resampler in float32 so Intel Arc XPU
        16-bit SDPA kernels never emit NaNs, then cast projected tokens back to UNet dtype.
        """
        import torch

        unet_dtype = self.pipe.unet.dtype
        if getattr(self.pipe, "image_encoder", None) is not None:
            self.pipe.image_encoder.to(device=self.pipe.device, dtype=torch.float32)

        hid_proj = getattr(self.pipe.unet, "encoder_hid_proj", None)
        if hid_proj is None:
            return

        hid_proj.to(device=self.pipe.device, dtype=torch.float32)
        orig_forward = hid_proj.forward

        def fp32_safe_forward(image_embeds):
            if isinstance(image_embeds, list):
                fp32_embeds = [emb.to(dtype=torch.float32) for emb in image_embeds]
            else:
                fp32_embeds = image_embeds.to(dtype=torch.float32)
            projected = orig_forward(fp32_embeds)
            if isinstance(projected, list):
                return [p.to(dtype=unet_dtype) for p in projected]
            if isinstance(projected, tuple):
                return tuple(p.to(dtype=unet_dtype) for p in projected)
            return projected.to(dtype=unet_dtype)

        hid_proj.forward = fp32_safe_forward

    @staticmethod
    def _are_weights_cached(
        cache_dir: str | None,
        repo_id: str,
        subfolder: str,
        weight_names: tuple[str, ...],
        encoder_folder: str,
    ) -> bool:
        if not cache_dir or not os.path.isdir(cache_dir):
            return False
        repo_dir_name = "models--" + repo_id.replace("/", "--")
        snapshots_dir = os.path.join(cache_dir, repo_dir_name, "snapshots")
        if not os.path.isdir(snapshots_dir):
            return False
        for snap in os.listdir(snapshots_dir):
            snap_root = os.path.join(snapshots_dir, snap)
            enc_cfg = os.path.join(snap_root, encoder_folder, "config.json")
            if not os.path.exists(enc_cfg):
                continue
            if all(os.path.exists(os.path.join(snap_root, subfolder, wt)) for wt in set(weight_names)):
                return True
        return False


def load_sdxl_pipeline(model_path: str, target_device: str, dtype):
    from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionXLPipeline

    emit_json({
        "status": "loading",
        "percentage": 30,
        "message": "Reading safetensors checkpoint & components...",
        "model": model_path,
        "device": target_device,
    })

    pipe = StableDiffusionXLPipeline.from_single_file(
        model_path,
        torch_dtype=dtype,
        use_safetensors=True,
    )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

    emit_json({
        "status": "loading",
        "percentage": 75,
        "message": f"Transferring UNet & VAE pipeline to {target_device}...",
        "model": model_path,
        "device": target_device,
    })
    pipe.to(target_device)

    if hasattr(pipe, "vae") and pipe.vae is not None:
        emit_json({
            "status": "loading",
            "percentage": 90,
            "message": f"Configuring VAE slicing & tiling on {target_device}...",
            "model": model_path,
            "device": target_device,
        })
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()

    return pipe


def build_latent_previewer():
    import torch
    from PIL import Image

    latent_factors_cache = {}

    def latents_to_b64_preview(latents_tensor):
        try:
            dev = latents_tensor.device
            if dev not in latent_factors_cache:
                latent_factors_cache[dev] = torch.tensor(
                    [
                        [-0.064, 0.113, 0.029],
                        [-0.015, 0.031, 0.033],
                        [0.076, -0.068, -0.054],
                        [-0.036, 0.036, 0.070],
                    ],
                    dtype=torch.float32,
                    device=dev,
                )

            latent_slice = latents_tensor[0].permute(1, 2, 0).to(torch.float32)
            rgb = torch.matmul(latent_slice, latent_factors_cache[dev])
            rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-5)
            rgb = (rgb * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()

            img = Image.fromarray(rgb).resize((128, 128), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=60)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
        except Exception:
            return None

    return latents_to_b64_preview


def _apply_scheduler(pipe, scheduler_name: str, base_cfg: dict) -> None:
    from diffusers import (
        DPMSolverMultistepScheduler,
        EulerAncestralDiscreteScheduler,
        EulerDiscreteScheduler,
        UniPCMultistepScheduler,
    )

    key = (scheduler_name or "euler_a").strip().lower()
    cfg = dict(base_cfg)
    builders = {
        "euler_a": lambda: EulerAncestralDiscreteScheduler.from_config(cfg),
        "euler": lambda: EulerDiscreteScheduler.from_config(cfg),
        "dpmpp_2m_karras": lambda: DPMSolverMultistepScheduler.from_config(
            cfg, use_karras_sigmas=True, algorithm_type="dpmsolver++"
        ),
        "dpmpp_2m_sde_karras": lambda: DPMSolverMultistepScheduler.from_config(
            cfg, use_karras_sigmas=True, algorithm_type="sde-dpmsolver++"
        ),
        "unipc": lambda: UniPCMultistepScheduler.from_config(cfg),
    }
    builder = builders.get(key, builders["euler_a"])
    pipe.scheduler = builder()


def _make_step_callback(req_id: str, total_steps: int, preview_fn, stage_message: str = ""):
    def on_step_end(_pipe_inst, step_index, _timestep, callback_kwargs):
        step_curr = step_index + 1
        pct = min(100, int((step_curr / max(1, total_steps)) * 100))
        msg = {
            "status": "progress",
            "id": req_id,
            "step": step_curr,
            "total_steps": total_steps,
            "percentage": pct,
        }
        if stage_message:
            msg["stage_message"] = stage_message
        if step_curr % 2 == 0 or step_curr == 1 or step_curr == total_steps:
            latents_val = callback_kwargs.get("latents")
            if latents_val is not None:
                preview_b64 = preview_fn(latents_val)
                if preview_b64:
                    msg["preview"] = preview_b64
        emit_json(msg)
        return callback_kwargs

    return on_step_end


def _run_hires_pass(pipe, base_image, req: dict, prompt_kwargs: dict, ip_kwargs: dict, preview_fn, generator, req_id: str):
    from diffusers import StableDiffusionXLImg2ImgPipeline
    from PIL import Image

    scale = max(1.1, min(2.0, float(req.get("hires_scale") or 1.5)))
    denoise = max(0.15, min(0.75, float(req.get("hires_denoise") or 0.40)))
    base_steps = int(req.get("steps", 20))
    hires_steps = int(req.get("hires_steps") or max(10, int(base_steps * 0.6)))
    cfg_scale = float(req.get("cfg_scale", 6.0))

    target_w = max(64, (int(base_image.width * scale) // 8) * 8)
    target_h = max(64, (int(base_image.height * scale) // 8) * 8)
    upscaled = base_image.resize((target_w, target_h), Image.Resampling.LANCZOS)

    img2img = StableDiffusionXLImg2ImgPipeline.from_pipe(pipe)
    effective_steps = max(1, int(hires_steps * denoise))
    cb = _make_step_callback(req_id, effective_steps, preview_fn, f"Hires.fix {target_w}x{target_h}...")
    refined = img2img(
        image=upscaled,
        **prompt_kwargs,
        strength=denoise,
        num_inference_steps=hires_steps,
        guidance_scale=cfg_scale,
        generator=generator,
        callback_on_step_end=cb,
        callback_on_step_end_tensor_inputs=["latents"],
        **ip_kwargs,
    )
    return refined.images[0], target_w, target_h


class LoraController:
    """Caches the active LoRA adapter on the pipeline to avoid redundant reloads."""

    def __init__(self) -> None:
        self.active_path: str | None = None
        self.adapter_name = "active_lora"

    def apply(self, pipe, lora_path: str, lora_weight: float, req_id: str) -> None:
        clean_path = (lora_path or "").strip()
        if not clean_path:
            if self.active_path is not None:
                pipe.unload_lora_weights()
                self.active_path = None
            return

        weight = max(0.1, min(1.5, float(lora_weight or 0.7)))
        if clean_path == self.active_path:
            pipe.set_adapters([self.adapter_name], adapter_weights=[weight])
            return

        if self.active_path is not None:
            pipe.unload_lora_weights()
            self.active_path = None

        emit_json({
            "status": "progress",
            "id": req_id,
            "step": 0,
            "total_steps": 1,
            "percentage": 0,
            "stage_message": f"Loading LoRA {os.path.basename(clean_path)} ({weight:.2f})...",
        })
        try:
            pipe.load_lora_weights(
                os.path.dirname(clean_path),
                weight_name=os.path.basename(clean_path),
                adapter_name=self.adapter_name,
            )
            pipe.set_adapters([self.adapter_name], adapter_weights=[weight])
            self.active_path = clean_path
        except Exception:
            try:
                pipe.unload_lora_weights()
            except Exception:
                pass
            self.active_path = None
            raise


def run_generation_job(
    pipe,
    ip_ctrl: IPAdapterController,
    lora_ctrl: LoraController,
    detailer,
    preview_fn,
    base_scheduler_cfg: dict,
    req: dict,
    target_device: str,
) -> None:
    import torch

    req_id = req.get("id", "job_unknown")
    prompt = req.get("prompt", "")
    negative_prompt = req.get("negative_prompt", "")
    width = int(req.get("width", 1024))
    height = int(req.get("height", 1024))
    steps = int(req.get("steps", 20))
    cfg_scale = float(req.get("cfg_scale", 6.0))
    seed = int(req.get("seed", -1))
    output_path = req.get("output_path") or f"/tmp/sd_{req_id}_{int(time.time())}.jpg"

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    t0 = time.time()

    try:
        actual_seed = seed if seed >= 0 else torch.randint(0, 2**32 - 1, (1,)).item()
        generator = torch.Generator(device="cpu").manual_seed(actual_seed)

        is_lama_edit = (req.get("command") == "edit") and ((req.get("edit_mode") or "").strip().lower() == "lama")
        if is_lama_edit:
            emit_json({
                "status": "progress",
                "id": req_id,
                "step": 1,
                "total_steps": 1,
                "percentage": 45,
                "stage_message": "Removing object with LaMa...",
            })
            with torch.no_grad():
                from editor import run_edit_pass

                final_img, out_w, out_h = run_edit_pass(
                    pipe, req, {}, preview_fn, generator, req_id, _make_step_callback
                )
                dpi = max(72, min(1200, int(req.get("dpi") or 72)))
                final_img.save(output_path, quality=95, dpi=(dpi, dpi))
        else:
            _apply_scheduler(pipe, req.get("scheduler", "euler_a"), base_scheduler_cfg)
            lora_ctrl.apply(pipe, req.get("lora_path", ""), float(req.get("lora_weight") or 0.7), req_id)
            ip_kwargs = ip_ctrl.build_conditioning(req, req_id, steps)
            from prompt_encoder import encode_sdxl_prompts
            prompt_kwargs = encode_sdxl_prompts(pipe, prompt, negative_prompt)

            on_step_end = _make_step_callback(req_id, steps, preview_fn)

            with torch.no_grad():
                if req.get("command") == "edit" or (req.get("edit_source_path") or "").strip():
                    from editor import run_edit_pass

                    final_img, out_w, out_h = run_edit_pass(
                        pipe, req, prompt_kwargs, preview_fn, generator, req_id, _make_step_callback
                    )
                else:
                    result = pipe(
                        **prompt_kwargs,
                        num_inference_steps=steps,
                        guidance_scale=cfg_scale,
                        width=width,
                        height=height,
                        generator=generator,
                        callback_on_step_end=on_step_end,
                        callback_on_step_end_tensor_inputs=["latents"],
                        **ip_kwargs,
                    )
                    final_img = result.images[0]
                    out_w, out_h = width, height
                    if bool(req.get("hires_enabled", False)):
                        final_img, out_w, out_h = _run_hires_pass(
                            pipe, final_img, req, prompt_kwargs, ip_kwargs, preview_fn, generator, req_id
                        )
                    if bool(req.get("detailer_enabled", False)):
                        final_img = detailer.refine_image(
                            pipe,
                            final_img,
                            prompt_kwargs,
                            ip_kwargs,
                            generator,
                            req,
                            emit_stage=lambda msg: emit_json({
                                "status": "progress",
                                "id": req_id,
                                "step": steps,
                                "total_steps": steps,
                                "percentage": 95,
                                "stage_message": msg,
                            }),
                            ip_ctrl=ip_ctrl,
                        )
                dpi = max(72, min(1200, int(req.get("dpi") or 72)))
                final_img.save(output_path, quality=95, dpi=(dpi, dpi))

        elapsed = time.time() - t0
        flush_device_cache(target_device)

        emit_json({
            "id": req_id,
            "status": "success",
            "output_path": output_path,
            "elapsed_seconds": round(elapsed, 2),
            "seed": actual_seed,
            "width": out_w,
            "height": out_h,
        })
    except Exception as exc:
        import traceback

        tb_lines = traceback.format_exc().strip().splitlines()
        traceback.print_exc(file=sys.stderr)
        loc = ""
        for line in reversed(tb_lines):
            if line.strip().startswith("File "):
                loc = f" ({line.strip()})"
                break
        flush_device_cache(target_device)
        emit_json({
            "id": req_id,
            "status": "error",
            "error": f"{exc}{loc}",
            "elapsed_seconds": round(time.time() - t0, 2),
        })


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless SDXL + IP-Adapter Worker")
    parser.add_argument("--model", type=str, required=True, help="Path to .safetensors model")
    parser.add_argument("--device", type=str, default="", help="Device override (xpu, cuda, cpu)")
    args = parser.parse_args()

    detected_device, dtype = select_device()
    target_device = args.device if args.device else detected_device

    emit_json({
        "status": "loading",
        "percentage": 15,
        "message": f"Initializing PyTorch runtime on {target_device}...",
        "model": args.model,
        "device": target_device,
    })

    try:
        pipe = load_sdxl_pipeline(args.model, target_device, dtype)
        base_scheduler_cfg = dict(pipe.scheduler.config)
        ip_ctrl = IPAdapterController(pipe)
        lora_ctrl = LoraController()
        from detailer import RegionDetailer
        detailer = RegionDetailer()
        preview_fn = build_latent_previewer()
        emit_json({
            "status": "ready",
            "percentage": 100,
            "message": f"Engine active on {target_device}",
            "model": args.model,
            "device": target_device,
            "dtype": str(dtype),
        })
    except Exception as exc:
        emit_json({"status": "fatal_error", "error": str(exc)})
        sys.exit(1)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            emit_json({"status": "error", "error": f"invalid json: {exc}"})
            continue

        cmd = req.get("command")
        if cmd == "exit":
            emit_json({"status": "exiting"})
            break
        if cmd == "unload":
            del detailer
            del lora_ctrl
            del ip_ctrl
            del pipe
            flush_device_cache(target_device)
            emit_json({"status": "unloaded"})
            break
        if cmd == "ping":
            emit_json({"status": "pong", "device": target_device})
            continue

        run_generation_job(pipe, ip_ctrl, lora_ctrl, detailer, preview_fn, base_scheduler_cfg, req, target_device)


if __name__ == "__main__":
    main()
