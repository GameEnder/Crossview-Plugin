"""Video preprocessing, MoGe-2 / Depth Anything estimation, and MP4 export for CrossView Warp."""

from __future__ import annotations

import gc
import math
import os
import shutil
import subprocess
import tempfile
from typing import Any, Callable

import cv2
import numpy as np
import torch

MOGE2_REPO_ID = "DeepBeepMeep/3D"
MOGE2_FILENAME = "moge2_vitl_normal.safetensors"
MOGE2_DOWNLOAD_DEF = {
    "repoId": MOGE2_REPO_ID,
    "sourceFolderList": [""],
    "fileList": [[MOGE2_FILENAME]],
}

DEPTH_BACKENDS = [
    ("MoGe-2 Metric (Recommended — matches training warps)", "moge2"),
    ("Depth Anything V2 Large (Relative)", "vitl"),
    ("Depth Anything V2 Base (Fast, Relative)", "vitb"),
    ("Depth Anything V3 Metric Large", "da3_metric_large"),
    ("External Depth Video", "external"),
]

RESOLUTION_PRESETS = [
    "Source Aspect ~0.5 MP (Pass 1 Recommended)",
    "16:9 (832x480)",
    "16:9 (960x544)",
    "16:9 (1280x736)",
    "9:16 (480x832)",
    "9:16 (544x960)",
    "1:1 (512x512)",
    "1:1 (768x768)",
    "Source Size (Aligned 32)",
    "Custom",
]


def snap_h3_frame_count(n: int, min_frames: int = 56) -> int:
    """Snap frame count to MiniMax H3's 17*k + 5 sequence length (>= 2s at 24fps -> 56+)."""
    n = max(int(min_frames), int(n))
    rem = (n - 5) % 17
    if rem != 0:
        n += 17 - rem
    return n


def align32(val: int) -> int:
    return max(64, int(round(val / 32.0)) * 32)


def resolve_target_dimensions(
    src_w: int,
    src_h: int,
    preset: str,
    custom_w: int = 832,
    custom_h: int = 480,
) -> tuple[int, int]:
    """Compute 32-aligned target (width, height) from preset or source aspect."""
    preset = str(preset or "")
    if "832x480" in preset:
        return 832, 480
    if "960x544" in preset:
        return 960, 544
    if "1280x736" in preset:
        return 1280, 736
    if "480x832" in preset:
        return 480, 832
    if "544x960" in preset:
        return 544, 960
    if "512x512" in preset:
        return 512, 512
    if "768x768" in preset:
        return 768, 768
    if preset == "Custom":
        return align32(int(custom_w)), align32(int(custom_h))
    if preset == "Source Size (Aligned 32)":
        return align32(src_w), align32(src_h)
    # Default: Source Aspect ~0.5 MP (matches Cseti's 0.5 MP 1st pass)
    area = 500_000.0
    aspect = max(0.2, min(5.0, float(src_w) / max(1.0, float(src_h))))
    w = align32(int(round(math.sqrt(area * aspect))))
    h = align32(int(round(w / aspect)))
    return w, h


def probe_video_stats(video_path: str) -> dict[str, Any]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Unable to open video file: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        if not math.isfinite(fps) or fps <= 0:
            fps = 24.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if count <= 0 or w <= 0 or h <= 0:
            frames = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frames == 0:
                    h, w = frame.shape[:2]
                frames += 1
            count = frames
    finally:
        cap.release()
    return {"fps": fps, "width": w, "height": h, "frame_count": count, "duration": count / fps if fps else 0.0}


def _resize_crop_frame(frame_rgb: np.ndarray, target_w: int, target_h: int, mode: str = "crop") -> np.ndarray:
    h, w = frame_rgb.shape[:2]
    if w == target_w and h == target_h:
        return frame_rgb
    if mode == "resize":
        interp = cv2.INTER_AREA if (w > target_w or h > target_h) else cv2.INTER_LANCZOS4
        return cv2.resize(frame_rgb, (target_w, target_h), interpolation=interp)
    # Center crop preserving aspect ratio
    scale = max(target_w / float(w), target_h / float(h))
    rw = max(target_w, int(round(w * scale)))
    rh = max(target_h, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    resized = cv2.resize(frame_rgb, (rw, rh), interpolation=interp)
    x0 = max(0, (rw - target_w) // 2)
    y0 = max(0, (rh - target_h) // 2)
    return resized[y0: y0 + target_h, x0: x0 + target_w].copy()


def load_video_frames(
    video_path: str,
    target_w: int,
    target_h: int,
    target_frames: int,
    target_fps: float = 24.0,
    resize_mode: str = "crop",
) -> np.ndarray:
    """Decode and resample video to [target_frames, target_h, target_w, 3] uint8 RGB at 24 fps."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Unable to open video file: {video_path}")
    raw_frames: list[np.ndarray] = []
    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or target_fps)
        if not math.isfinite(src_fps) or src_fps <= 0:
            src_fps = target_fps
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            raw_frames.append(_resize_crop_frame(rgb, target_w, target_h, mode=resize_mode))
            if len(raw_frames) >= max(target_frames * 4, 1500) and len(raw_frames) / src_fps >= target_frames / target_fps:
                break
    finally:
        cap.release()

    if not raw_frames:
        raise ValueError(f"Video contains no readable frames: {video_path}")

    out = np.empty((target_frames, target_h, target_w, 3), dtype=np.uint8)
    ratio = src_fps / float(target_fps)
    max_idx = len(raw_frames) - 1
    for i in range(target_frames):
        src_idx = min(max_idx, int(round(i * ratio)))
        out[i] = raw_frames[src_idx]
    return out


def load_mask_image(mask_input: Any, target_w: int, target_h: int) -> np.ndarray | None:
    """Convert an optional uploaded mask image (path or numpy/PIL) to [H, W] bool."""
    if mask_input is None:
        return None
    from PIL import Image

    if isinstance(mask_input, str):
        img = Image.open(mask_input).convert("L")
        arr = np.asarray(img, dtype=np.float32) / 255.0
    elif isinstance(mask_input, Image.Image):
        arr = np.asarray(mask_input.convert("L"), dtype=np.float32) / 255.0
    elif isinstance(mask_input, np.ndarray):
        arr = mask_input.astype(np.float32)
        if arr.ndim == 3:
            arr = arr[..., :3].mean(axis=-1)
        if arr.max() > 1.0:
            arr = arr / 255.0
    else:
        return None
    if arr.shape != (target_h, target_w):
        arr = cv2.resize(arr, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    return arr > 0.5


def video_has_audio(video_path: str) -> bool:
    try:
        from shared.utils.audio_video import extract_audio_tracks
        return extract_audio_tracks(video_path, query_only=True) > 0
    except Exception:
        pass
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return False
    res = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", video_path],
        capture_output=True,
        text=True,
        check=False,
    )
    return bool(res.stdout.strip())


def save_mp4_video(
    rgb_bhwc: np.ndarray,
    output_path: str,
    fps: float = 24.0,
    audio_source_path: str | None = None,
    crf: int = 14,
) -> str:
    """Write [B, H, W, 3] uint8 RGB frames as high-quality H.264 MP4, optionally muxing audio."""
    import imageio

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    tmp_video = output_path + ".silent.mp4" if audio_source_path else output_path
    writer = imageio.get_writer(
        tmp_video,
        fps=float(fps),
        codec="libx264",
        ffmpeg_log_level="error",
        output_params=["-crf", str(int(crf)), "-pix_fmt", "yuv420p", "-preset", "medium"],
    )
    try:
        for frame in rgb_bhwc:
            writer.append_data(frame)
    finally:
        writer.close()

    if audio_source_path and video_has_audio(audio_source_path):
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            duration = len(rgb_bhwc) / float(fps)
            cmd = [
                ffmpeg_bin, "-y",
                "-i", tmp_video,
                "-i", audio_source_path,
                "-t", f"{duration:.6f}",
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-c:v", "copy",
                "-c:a", "aac",
                "-b:a", "192k",
                "-shortest",
                output_path,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and os.path.isfile(output_path):
                try:
                    os.remove(tmp_video)
                except OSError:
                    pass
                return output_path
        # Fallback if mux failed
        shutil.move(tmp_video, output_path)
    return output_path


def mux_audio_track(video_path: str, audio_source_path: str) -> str:
    """Return a copy of a rendered video with the source soundtrack attached."""
    if not video_has_audio(audio_source_path):
        return video_path
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg is required to attach the source soundtrack.")

    output_dir = os.path.dirname(os.path.abspath(video_path))
    stem = os.path.splitext(os.path.basename(video_path))[0]
    fd, output_path = tempfile.mkstemp(prefix=f"{stem}_audio_", suffix=".mp4", dir=output_dir)
    os.close(fd)
    os.remove(output_path)
    cmd = [
        ffmpeg_bin, "-y",
        "-i", video_path,
        "-i", audio_source_path,
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-af", "apad",
        "-shortest",
        "-movflags", "+faststart",
        output_path,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
            detail = (proc.stderr or "").strip().splitlines()
            raise RuntimeError(detail[-1] if detail else "ffmpeg could not mux the source soundtrack.")
        return output_path
    except Exception:
        try:
            os.remove(output_path)
        except OSError:
            pass
        raise


def estimate_geometry(
    rgb_bhwc: np.ndarray,
    backend: str = "moge2",
    *,
    moge_detail: int = 6,
    external_depth_path: str | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Estimate per-frame geometry for `rgb_bhwc` using MoGe-2, Depth Anything, or external depth.

    Returns a dict with:
        - `backend`: str
        - `metric_z`: [B, H, W] float32 or None
        - `metric_mask`: [B, H, W] bool or None
        - `fx_norm`: float or None
        - `depth_rel`: [B, H, W] float32 in [0, 1] or None
    """
    B, H, W = rgb_bhwc.shape[:3]
    if backend == "external":
        if not external_depth_path:
            raise ValueError("External Depth Video backend selected, but no depth video was provided.")
        d_rgb = load_video_frames(external_depth_path, W, H, B, target_fps=24.0, resize_mode="crop")
        depth_rel = d_rgb.astype(np.float32).mean(axis=-1) / 255.0
        return {
            "backend": "external",
            "metric_z": None,
            "metric_mask": None,
            "fx_norm": None,
            "depth_rel": depth_rel,
        }

    if backend == "moge2":
        return _estimate_moge2(rgb_bhwc, detail=moge_detail, progress_callback=progress_callback)

    return _estimate_depth_anything(rgb_bhwc, variant=backend, progress_callback=progress_callback)


@torch.inference_mode()
def _estimate_moge2(
    rgb_bhwc: np.ndarray,
    *,
    detail: int = 6,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    from accelerate import init_empty_weights
    from mmgp import offload
    from models.recon3d import moge2
    from models.recon3d.dinov2 import QKV_SPLIT_MAP
    from shared.attention import attention_shared_state
    from shared.utils import files_locator as fl
    from shared.utils.download import process_files_def_if_needed

    if progress_callback:
        progress_callback(0, len(rgb_bhwc), "Checking / downloading MoGe-2 weights...")
    process_files_def_if_needed(MOGE2_DOWNLOAD_DEF, status_text="Downloading MoGe-2 ViT-L...")
    moge_path = fl.locate_file(MOGE2_FILENAME)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with init_empty_weights():
        model = moge2.MoGe2.from_config()
    offload.load_model_data(model, moge_path, writable_tensors=False, default_dtype=None, fused_split_map=QKV_SPLIT_MAP)
    model._convertWeightsFloatTo = None
    model.eval().requires_grad_(False)
    model.to(device)

    B, H, W = rgb_bhwc.shape[:3]
    low, high = model.config["num_tokens_range"]
    detail_clamped = max(0, min(9, int(detail)))
    num_tokens = int(low + detail_clamped / 9.0 * (high - low))

    metric_z = np.empty((B, H, W), dtype=np.float32)
    metric_mask = np.empty((B, H, W), dtype=bool)
    fx_norms: list[float] = []

    try:
        with attention_shared_state():
            for i in range(B):
                colors = torch.from_numpy(rgb_bhwc[i]).to(device=device, dtype=torch.float32).div_(255.0)
                output = model(colors.permute(2, 0, 1)[None].contiguous(), num_tokens)
                _points, depth, _normals, mask, intrinsics = moge2.point_map(output, (H, W))
                metric_z[i] = depth.detach().float().cpu().numpy()
                metric_mask[i] = mask.detach().cpu().numpy().astype(bool)
                fx_norms.append(float(intrinsics[0, 0].item()) / float(W))
                if progress_callback:
                    progress_callback(i + 1, B, f"MoGe-2 geometry frame {i + 1}/{B}")
    finally:
        try:
            model.to("cpu")
        except Exception:
            pass
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    fx_norm = float(np.median(fx_norms)) if fx_norms else None
    return {
        "backend": "moge2",
        "metric_z": metric_z,
        "metric_mask": metric_mask,
        "fx_norm": fx_norm,
        "depth_rel": None,
    }


@torch.inference_mode()
def _estimate_depth_anything(
    rgb_bhwc: np.ndarray,
    *,
    variant: str = "vitl",
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    from PIL import Image
    from preprocessing.processors import query_preprocessor_download_def
    from shared.attention import attention_shared_state
    from shared.utils import files_locator as fl
    from shared.utils.download import process_files_def_if_needed

    B, H, W = rgb_bhwc.shape[:3]
    if progress_callback:
        progress_callback(0, B, f"Checking / downloading Depth Anything ({variant})...")
    dl_def = query_preprocessor_download_def("depth", {"depth_anything_v2_variant": variant})
    process_files_def_if_needed(dl_def, status_text=f"Downloading Depth Anything ({variant})...")

    annotator = None
    try:
        with attention_shared_state():
            if variant == "da3_metric_large":
                from preprocessing.depth_anything_v3.depth import DepthV3VideoAnnotator

                annotator = DepthV3VideoAnnotator({
                    "PRETRAINED_MODEL": fl.locate_file("depth/depth_anything_v3_metric_large_bf16.safetensors"),
                    "MODEL_NAME": "da3metric-large",
                    "PROCESS_RES": 0,
                    "CHUNK_SIZE": -1,
                    "CHUNK_OVERLAP": 8,
                })
                pil_frames = [Image.fromarray(f) for f in rgb_bhwc]
                if progress_callback:
                    progress_callback(0, B, f"Running Depth Anything V3 on {B} frames...")
                out_frames = annotator.forward(pil_frames)
                depth_rel = np.stack([f[..., 0].astype(np.float32) / 255.0 for f in out_frames], axis=0)
                if progress_callback:
                    progress_callback(B, B, f"Depth Anything V3 complete ({B}/{B})")
            else:
                from preprocessing.depth_anything_v2.depth import DepthV2Annotator

                model_file = "depth/depth_anything_v2_vitb.pth" if variant == "vitb" else "depth/depth_anything_v2_vitl.pth"
                annotator = DepthV2Annotator({
                    "PRETRAINED_MODEL": fl.locate_file(model_file),
                    "MODEL_VARIANT": variant,
                })
                depth_rel = np.empty((B, H, W), dtype=np.float32)
                for i in range(B):
                    anno = annotator.forward(rgb_bhwc[i])
                    depth_rel[i] = anno[..., 0].astype(np.float32) / 255.0
                    if progress_callback:
                        progress_callback(i + 1, B, f"Depth Anything V2 frame {i + 1}/{B}")
    finally:
        if annotator is not None:
            close_fn = getattr(annotator, "close", None)
            if callable(close_fn):
                close_fn()
            elif hasattr(annotator, "model") and annotator.model is not None:
                try:
                    annotator.model.to("cpu")
                except Exception:
                    pass
            del annotator
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "backend": variant,
        "metric_z": None,
        "metric_mask": None,
        "fx_norm": None,
        "depth_rel": depth_rel,
    }
