"""Automatic human face cropping and CPU foreground object isolation for IP-Adapter subjects."""

from __future__ import annotations

import os
from typing import Any

_NEUTRAL_GRAY = (128, 128, 128)
_VALID_ROLES = {"auto", "face", "object"}
_ONNX_SESSIONS: dict[str, Any] = {}


def normalize_subject_role(role: str | None) -> str:
    """Normalize requested subject role to auto, face, or object."""
    cleaned = (role or "auto").strip().lower()
    return cleaned if cleaned in _VALID_ROLES else "auto"


def pad_to_square_rgb(
    rgb_img: Any,
    target_size: int = 512,
    bg_color: tuple[int, int, int] | None = None,
) -> Any:
    """Square-pad an RGB PIL image without distorting aspect ratio and resize to target_size."""
    from PIL import Image

    w, h = rgb_img.size
    if w == h:
        return rgb_img.resize((target_size, target_size), Image.Resampling.LANCZOS)

    side = max(w, h)
    fill_color = bg_color if bg_color is not None else rgb_img.resize((1, 1), Image.Resampling.BILINEAR).getpixel((0, 0))
    square = Image.new("RGB", (side, side), fill_color)
    square.paste(rgb_img, ((side - w) // 2, (side - h) // 2))
    return square.resize((target_size, target_size), Image.Resampling.LANCZOS)


def ensure_yunet_model(cache_dir: str | None) -> str | None:
    """Resolve or download the lightweight YuNet face detector ONNX file."""
    if not cache_dir:
        return None
    os.makedirs(cache_dir, exist_ok=True)
    onnx_path = os.path.join(cache_dir, "face_detection_yunet_2023mar.onnx")
    if os.path.isfile(onnx_path):
        return onnx_path
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(
            repo_id="opencv/face_detection_yunet",
            filename="face_detection_yunet_2023mar.onnx",
            local_dir=cache_dir,
        )
    except Exception:
        return None


def detect_largest_human_face(rgb_array: Any, cache_dir: str | None = None) -> tuple[int, int, int, int] | None:
    """Detect the largest human face via YuNet DNN detector with Haar cascade fallback."""
    try:
        import cv2
    except ImportError:
        return None

    h, w = rgb_array.shape[:2]
    bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)

    yunet_path = ensure_yunet_model(cache_dir)
    if yunet_path and hasattr(cv2, "FaceDetectorYN"):
        try:
            scale = min(1.0, 640.0 / max(w, h))
            det_w, det_h = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
            resized = cv2.resize(bgr, (det_w, det_h)) if scale < 1.0 else bgr
            detector = cv2.FaceDetectorYN.create(yunet_path, "", (det_w, det_h), 0.72, 0.3, 50)
            _, faces = detector.detect(resized)
            if faces is not None and len(faces) > 0:
                best = max(faces, key=lambda f: float(f[2]) * float(f[3]))
                inv = 1.0 / scale
                return (
                    int(round(best[0] * inv)),
                    int(round(best[1] * inv)),
                    int(round(best[2] * inv)),
                    int(round(best[3] * inv)),
                )
        except Exception:
            pass

    min_face = max(36, min(w, h) // 10)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    eq_gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    for cname in ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml"):
        cpath = os.path.join(cv2.data.haarcascades, cname)
        if not os.path.exists(cpath):
            continue
        boxes = cv2.CascadeClassifier(cpath).detectMultiScale(
            eq_gray, scaleFactor=1.08, minNeighbors=5, minSize=(min_face, min_face)
        )
        if len(boxes) > 0:
            largest = max(boxes, key=lambda b: int(b[2]) * int(b[3]))
            return int(largest[0]), int(largest[1]), int(largest[2]), int(largest[3])
    return None


def crop_human_face(rgb_img: Any, face_box: tuple[int, int, int, int], target_size: int = 512) -> Any:
    """Crop tightly around head/face so room backgrounds never leak into face embeddings."""
    fx, fy, fw, fh = face_box
    img_w, img_h = rgb_img.size
    cx = fx + fw * 0.5
    cy = fy + fh * 0.45
    half_side = max(fw, fh) * 0.85

    left = max(0, int(round(cx - half_side)))
    top = max(0, int(round(cy - half_side)))
    right = min(img_w, int(round(cx + half_side)))
    bottom = min(img_h, int(round(cy + half_side)))
    if right <= left or bottom <= top:
        return pad_to_square_rgb(rgb_img, target_size)

    cropped = rgb_img.crop((left, top, right, bottom))
    return pad_to_square_rgb(cropped, target_size)


def ensure_fg_onnx_model(
    cache_dir: str | None,
    repo_id: str = "",
    filename: str = "u2netp.onnx",
) -> str | None:
    """Resolve cached foreground segmentation ONNX path or optionally download if repo_id is configured."""
    clean_file = (filename or "").strip()
    if not cache_dir or not clean_file:
        return None
    local_path = os.path.join(cache_dir, clean_file)
    if os.path.isfile(local_path):
        return local_path
    clean_repo = (repo_id or "").strip()
    if not clean_repo:
        return None
    try:
        from huggingface_hub import hf_hub_download

        os.makedirs(cache_dir, exist_ok=True)
        return hf_hub_download(repo_id=clean_repo, filename=clean_file, local_dir=cache_dir)
    except Exception:
        return None


def _get_cpu_onnx_session(onnx_path: str) -> Any:
    session = _ONNX_SESSIONS.get(onnx_path)
    if session is None:
        import onnxruntime as ort

        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        _ONNX_SESSIONS[onnx_path] = session
    return session


def _segment_with_u2net_onnx(rgb_array: Any, onnx_path: str) -> Any | None:
    """Run CPU ONNX salient-object segmentation and return a float32 [H, W] alpha mask in [0, 1]."""
    try:
        import cv2
        import numpy as np

        h, w = rgb_array.shape[:2]
        resized = cv2.resize(rgb_array, (320, 320), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm = (resized - mean) / std
        blob = np.transpose(norm, (2, 0, 1))[None, ...]

        session = _get_cpu_onnx_session(onnx_path)
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: blob})
        d0 = np.squeeze(outputs[0]).astype(np.float32)
        if d0.ndim != 2:
            return None
        d_min, d_max = float(d0.min()), float(d0.max())
        if d_max - d_min < 1e-6:
            return None
        alpha_320 = (d0 - d_min) / (d_max - d_min)
        alpha = cv2.resize(alpha_320, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(alpha, 0.0, 1.0).astype(np.float32)
    except Exception:
        return None


def _segment_with_grabcut(rgb_array: Any) -> Any | None:
    """Pure offline OpenCV GrabCut fallback that isolates the central foreground on CPU."""
    try:
        import cv2
        import numpy as np

        h, w = rgb_array.shape[:2]
        if min(h, w) < 16:
            return None

        scale = min(1.0, 320.0 / float(max(h, w)))
        sw = max(16, int(round(w * scale)))
        sh = max(16, int(round(h * scale)))
        small = cv2.resize(rgb_array, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb_array
        bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)

        mask = np.zeros((sh, sw), np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        rect = (int(0.08 * sw), int(0.08 * sh), max(2, int(0.84 * sw)), max(2, int(0.84 * sh)))
        cv2.grabCut(bgr, mask, rect, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_RECT)

        fg_bin = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_clean = cv2.morphologyEx(fg_bin, cv2.MORPH_CLOSE, kernel)
        fg_soft = cv2.GaussianBlur(fg_clean, (5, 5), 0)
        alpha = cv2.resize(fg_soft, (w, h), interpolation=cv2.INTER_LINEAR) if scale < 1.0 else fg_soft
        alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)

        coverage = float(np.mean(alpha > 0.25))
        if coverage < 0.03 or coverage > 0.96:
            return None
        return alpha
    except Exception:
        return None


def _compose_isolated_crop(rgb_img: Any, rgb_array: Any, alpha: Any, target_size: int) -> Any:
    import numpy as np
    from PIL import Image

    h, w = rgb_array.shape[:2]
    ys, xs = np.where(alpha > 0.25)
    if len(xs) == 0 or len(ys) == 0:
        return pad_to_square_rgb(rgb_img, target_size)

    fg_f32 = rgb_array.astype(np.float32)
    bg_f32 = np.array(_NEUTRAL_GRAY, dtype=np.float32).reshape(1, 1, 3)
    alpha_3c = alpha[:, :, None]
    composited = np.clip(fg_f32 * alpha_3c + bg_f32 * (1.0 - alpha_3c), 0.0, 255.0).astype(np.uint8)

    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    pad_x = max(2, int(round((x2 - x1) * 0.10)))
    pad_y = max(2, int(round((y2 - y1) * 0.10)))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w, x2 + pad_x)
    cy2 = min(h, y2 + pad_y)

    cropped_pil = Image.fromarray(composited[cy1:cy2, cx1:cx2], mode="RGB")
    return pad_to_square_rgb(cropped_pil, target_size, bg_color=_NEUTRAL_GRAY)


def isolate_foreground_object(
    rgb_img: Any,
    cache_dir: str | None = None,
    fg_repo: str = "",
    fg_file: str = "u2netp.onnx",
    target_size: int = 512,
) -> Any:
    """Strip clutter background onto neutral gray and tightly square-crop pets, fruits, or objects."""
    import numpy as np

    rgb_array = np.array(rgb_img)
    alpha = None
    onnx_path = ensure_fg_onnx_model(cache_dir, repo_id=fg_repo, filename=fg_file)
    if onnx_path:
        alpha = _segment_with_u2net_onnx(rgb_array, onnx_path)
    if alpha is None:
        alpha = _segment_with_grabcut(rgb_array)

    if alpha is not None:
        coverage = float(np.mean(alpha > 0.25))
        if 0.03 <= coverage <= 0.96:
            return _compose_isolated_crop(rgb_img, rgb_array, alpha, target_size)

    return pad_to_square_rgb(rgb_img, target_size)


def extract_subject(
    image_path: str,
    role: str = "auto",
    cache_dir: str | None = None,
    fg_repo: str = "",
    fg_file: str = "u2netp.onnx",
) -> tuple[Any, str]:
    """
    Extract and normalize one subject image for IP-Adapter conditioning.
    Returns (prepared_512_pil, resolved_role) where resolved_role is "face" or "object".
    """
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(image_path) as raw_img:
        rgb_img = ImageOps.exif_transpose(raw_img).convert("RGB")

    req_role = normalize_subject_role(role)
    if req_role in ("auto", "face"):
        face_box = detect_largest_human_face(np.array(rgb_img), cache_dir)
        if face_box is not None:
            return crop_human_face(rgb_img, face_box, target_size=512), "face"
        if req_role == "face":
            return pad_to_square_rgb(rgb_img, target_size=512), "face"

    isolated = isolate_foreground_object(
        rgb_img,
        cache_dir=cache_dir,
        fg_repo=fg_repo,
        fg_file=fg_file,
        target_size=512,
    )
    return isolated, "object"
