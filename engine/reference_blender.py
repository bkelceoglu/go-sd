"""Pure multi-image CLIP embedding blending helpers for IP-Adapter conditioning."""

from __future__ import annotations

from typing import Any


def normalize_weights(weights: list[float]) -> list[float]:
    """Clamp style weights into [0.05, 1.0] and normalize them to sum to 1.0."""
    if not weights:
        raise ValueError("weights must not be empty")
    clamped = [max(0.05, min(1.0, float(w))) for w in weights]
    total = sum(clamped)
    return [w / total for w in clamped]


def blend_clip_embeddings_balanced(
    pos_stack: Any,
    neg_stack: Any,
    weights: list[float],
) -> tuple[Any, Any]:
    """
    Blend N CLIP image embeddings [N, seq, dim] into one [1, seq, dim] embedding
    while preserving token norms so mixed styles stay crisp.
    """
    import torch

    if pos_stack.shape[0] != len(weights):
        raise ValueError(f"Expected {pos_stack.shape[0]} weights, got {len(weights)}")

    norm_weights = normalize_weights(weights)
    w = torch.tensor(norm_weights, dtype=torch.float32, device=pos_stack.device).view(-1, 1, 1)

    pos_f32 = pos_stack.to(dtype=torch.float32)
    neg_f32 = neg_stack.to(dtype=torch.float32)

    centroid = (pos_f32 * w).sum(dim=0, keepdim=True)
    src_norms = torch.linalg.vector_norm(pos_f32, dim=-1, keepdim=True)
    target_norm = (src_norms * w).sum(dim=0, keepdim=True)
    centroid_norm = torch.linalg.vector_norm(centroid, dim=-1, keepdim=True).clamp(min=1e-6)

    pos_blended = centroid * (target_norm / centroid_norm)
    neg_blended = (neg_f32 * w).sum(dim=0, keepdim=True)
    return pos_blended, neg_blended


def weight_clip_embeddings_fusion(
    pos_stack: Any,
    neg_stack: Any,
    weights: list[float],
) -> tuple[Any, Any]:
    """
    Preserve all N images as separate attention token groups [N, seq, dim],
    interpolating weaker styles toward their negative baseline.
    """
    import torch

    if pos_stack.shape[0] != len(weights):
        raise ValueError(f"Expected {pos_stack.shape[0]} weights, got {len(weights)}")

    clamped = [max(0.05, min(1.0, float(w))) for w in weights]
    max_w = max(clamped)
    ratios = [c / max_w for c in clamped]
    r = torch.tensor(ratios, dtype=torch.float32, device=pos_stack.device).view(-1, 1, 1)

    pos_f32 = pos_stack.to(dtype=torch.float32)
    neg_f32 = neg_stack.to(dtype=torch.float32)
    pos_weighted = neg_f32 + r * (pos_f32 - neg_f32)
    return pos_weighted, neg_f32


def pack_ip_adapter_slot_embed(pos: Any, neg: Any, do_cfg: bool) -> Any:
    """Pack [M, seq, dim] embeddings into [2, M, seq, dim] (CFG) or [1, M, seq, dim]."""
    import torch

    pos_b = pos.unsqueeze(0)
    if not do_cfg:
        return pos_b
    neg_b = neg.unsqueeze(0)
    return torch.cat([neg_b, pos_b], dim=0)


def encode_style_slot_embed(
    pipe: Any,
    style_pils: list[Any],
    weights: list[float],
    blend_mode: str,
    do_cfg: bool,
) -> Any:
    """Encode and blend N style PIL images for the Style IP-Adapter slot."""
    import torch

    if not style_pils:
        raise ValueError("style_pils must not be empty")

    with torch.no_grad():
        pos, neg = pipe.encode_image(style_pils, pipe.device, 1, output_hidden_states=True)
        pos_f32 = pos.to(dtype=torch.float32)
        neg_f32 = neg.to(dtype=torch.float32)

        mode = (blend_mode or "balanced").strip().lower()
        if mode == "fusion":
            pos_out, neg_out = weight_clip_embeddings_fusion(pos_f32, neg_f32, weights)
        else:
            pos_out, neg_out = blend_clip_embeddings_balanced(pos_f32, neg_f32, weights)

        return pack_ip_adapter_slot_embed(pos_out, neg_out, do_cfg)


def encode_single_slot_embed(pipe: Any, pil_img: Any, do_cfg: bool) -> Any:
    """Encode one PIL image (or blank placeholder) as a 4D IP-Adapter slot tensor."""
    import torch

    with torch.no_grad():
        pos, neg = pipe.encode_image(pil_img, pipe.device, 1, output_hidden_states=True)
        return pack_ip_adapter_slot_embed(pos.to(dtype=torch.float32), neg.to(dtype=torch.float32), do_cfg)


def encode_multi_slot_embed(pipe: Any, pil_imgs: list[Any], do_cfg: bool) -> Any:
    """Encode N subject/object PIL images into one [batch, N, seq, dim] IP-Adapter slot tensor."""
    import torch

    if not pil_imgs:
        raise ValueError("pil_imgs must not be empty")

    with torch.no_grad():
        pos, neg = pipe.encode_image(pil_imgs, pipe.device, 1, output_hidden_states=True)
        return pack_ip_adapter_slot_embed(pos.to(dtype=torch.float32), neg.to(dtype=torch.float32), do_cfg)


_AUTO_REGION_LAYOUTS: dict[int, list[tuple[float, float, float, float]]] = {
    1: [(0.0, 0.0, 1.0, 1.0)],
    2: [(0.0, 0.0, 0.56, 1.0), (0.44, 0.0, 1.0, 1.0)],
    3: [(0.0, 0.0, 0.40, 1.0), (0.30, 0.0, 0.70, 1.0), (0.60, 0.0, 1.0, 1.0)],
    4: [
        (0.0, 0.0, 0.55, 0.55),
        (0.45, 0.0, 1.0, 0.55),
        (0.0, 0.45, 0.55, 1.0),
        (0.45, 0.45, 1.0, 1.0),
    ],
    5: [
        (0.0, 0.0, 0.40, 0.55),
        (0.30, 0.0, 0.70, 0.55),
        (0.60, 0.0, 1.0, 0.55),
        (0.05, 0.45, 0.55, 1.0),
        (0.45, 0.45, 0.95, 1.0),
    ],
}

_NAMED_REGION_BOXES: dict[str, tuple[float, float, float, float]] = {
    "full": (0.0, 0.0, 1.0, 1.0),
    "left": (0.0, 0.0, 0.56, 1.0),
    "right": (0.44, 0.0, 1.0, 1.0),
    "center": (0.24, 0.08, 0.76, 0.92),
    "top_left": (0.0, 0.0, 0.55, 0.58),
    "top_right": (0.45, 0.0, 1.0, 0.58),
}


def compute_auto_region_boxes(count: int) -> list[tuple[float, float, float, float]]:
    """Return overlapping soft canvas boxes for N subjects (1..5)."""
    clamped = max(1, min(5, int(count)))
    return list(_AUTO_REGION_LAYOUTS[clamped])


def resolve_region_box(region: str, index: int, total: int) -> tuple[float, float, float, float]:
    """Resolve explicit named region or fall back to balanced auto layout for subject index."""
    cleaned = (region or "auto").strip().lower()
    if cleaned in _NAMED_REGION_BOXES:
        return _NAMED_REGION_BOXES[cleaned]
    boxes = compute_auto_region_boxes(total)
    safe_idx = max(0, min(len(boxes) - 1, int(index)))
    return boxes[safe_idx]


def build_feathered_region_mask_pil(
    box: tuple[float, float, float, float],
    width: int,
    height: int,
    amplitude: float = 1.0,
) -> Any:
    """Create a grayscale soft-feathered spatial attention mask for one subject box."""
    from PIL import Image, ImageDraw, ImageFilter

    mw = max(64, int(width) // 4)
    mh = max(64, int(height) // 4)
    amp_byte = int(round(max(0.05, min(1.0, float(amplitude))) * 255.0))

    mask = Image.new("L", (mw, mh), 0)
    x1 = max(0, min(mw - 1, int(round(box[0] * mw))))
    y1 = max(0, min(mh - 1, int(round(box[1] * mh))))
    x2 = max(x1 + 1, min(mw, int(round(box[2] * mw))))
    y2 = max(y1 + 1, min(mh, int(round(box[3] * mh))))

    ImageDraw.Draw(mask).rectangle([x1, y1, x2, y2], fill=amp_byte)
    if box != (0.0, 0.0, 1.0, 1.0):
        blur_radius = max(4, min(mw, mh) // 10)
        mask = mask.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return mask


def build_slot_mask_tensor(
    boxes_and_amps: list[tuple[tuple[float, float, float, float], float]],
    width: int,
    height: int,
) -> Any:
    """Preprocess M subject masks into [1, M, H, W] float tensor expected by IPAdapterAttnProcessor2_0."""
    from diffusers.image_processor import IPAdapterMaskProcessor

    if not boxes_and_amps:
        raise ValueError("boxes_and_amps must not be empty")

    pil_masks = [
        build_feathered_region_mask_pil(box, width, height, amplitude=amp)
        for box, amp in boxes_and_amps
    ]
    processor = IPAdapterMaskProcessor(do_binarize=False)
    tensor = processor.preprocess(pil_masks, height=int(height), width=int(width))
    if tensor.ndim == 4 and tensor.shape[0] == len(pil_masks) and tensor.shape[1] == 1:
        tensor = tensor.transpose(0, 1)
    return tensor.contiguous()
