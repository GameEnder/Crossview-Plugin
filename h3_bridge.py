"""Bridge between CrossViewWarp conditioning and WanGP's MiniMax-H3 Ref2VA pipeline."""

from __future__ import annotations

import ast
import functools
import os
import textwrap
from typing import Any

CROSSVIEW_LORA_URL = (
    "https://huggingface.co/Cseti/MiniMax-H3_Ref2VA-LoRA-CrossView-Warp_v1/resolve/main/"
    "MiniMax-H3_Ref2VA-LoRA-CrossView-Warp_v1_3500.safetensors"
)
CROSSVIEW_LORA_FILE = "MiniMax-H3_Ref2VA-LoRA-CrossView-Warp_v1_3500.safetensors"

REF2VA_ACCELERATORS: dict[str, dict[str, Any]] = {
    "Lightx2v Ref2V Fusion 8 Steps v1.0 (Recommended)": {
        "lora": "https://huggingface.co/DeepBeepMeep/MiniMax-H3/resolve/main/loras/minimax_h3_lightx2v_ref2v_turbo_fusion_8step_v1.0_lite_r32_bf16.safetensors",
        "multiplier": "1.0",
        "steps": 8,
        "solver": "euler",
        "flow_shift": 12.0,
        "guidance_scale": 1.0,
    },
    "Lightx2v Ref2V 8 Steps v1.1 (768p)": {
        "lora": "https://huggingface.co/DeepBeepMeep/MiniMax-H3/resolve/main/loras/minimax_h3_lightx2v_ref2v_turbo_8step_alpha8_v1.1_768p_bf16.safetensors",
        "multiplier": "1.0",
        "steps": 8,
        "solver": "euler",
        "flow_shift": 12.0,
        "guidance_scale": 1.0,
    },
    "Lightx2v Ref2V 4 Steps v1.0 (768p)": {
        "lora": "https://huggingface.co/DeepBeepMeep/MiniMax-H3/resolve/main/loras/minimax_h3_lightx2v_ref2v_turbo_4step_alpha8_v1.0_768p_bf16.safetensors",
        "multiplier": "1.0",
        "steps": 4,
        "solver": "euler",
        "flow_shift": 12.0,
        "guidance_scale": 1.0,
    },
    "HyperFlow Ref2VA 8 Steps": {
        "lora": "https://huggingface.co/DeepBeepMeep/MiniMax-H3/resolve/main/loras/minimax_h3_hyperflow_8step_lora_bf16.safetensors",
        "multiplier": "1.0",
        "steps": 8,
        "solver": "euler",
        "flow_shift": 12.0,
        "guidance_scale": 1.0,
    },
    "None (Full CFG / Custom Accelerator)": {
        "lora": None,
        "multiplier": "1.0",
        "steps": 30,
        "solver": "res_multistep",
        "flow_shift": 12.0,
        "guidance_scale": 5.0,
    },
}

_OLD_VIDEO_SOURCES_BLOCK = """        video_sources = []
        if video_references and aligned_control is None:
            video_sources.append(input_frames)
            if "+" in (video_prompt_type or ""):
                video_sources.append(input_frames2)
            if "*" in (video_prompt_type or ""):
                video_sources.append(input_frames3)"""

_NEW_VIDEO_SOURCES_BLOCK = """        video_sources = []
        if video_references:
            if aligned_control is None:
                video_sources.append(input_frames)
            if "+" in (video_prompt_type or "") and input_frames2 is not None:
                video_sources.append(input_frames2)
            if "*" in (video_prompt_type or "") and input_frames3 is not None:
                video_sources.append(input_frames3)"""


def ensure_aligned_guide_with_ref_video_support() -> tuple[bool, str]:
    """Allow `video_guide` (aligned guide, `2`) alongside `video_guide2` (Ref2VA reference, `+`) in MiniMaxH3Pipeline.

    ComfyUI-CrossViewWarp + MiniMax-H3_Ref2VA-LoRA-CrossView-Warp_v1 feeds:
      - `video_guide`  (`input_frames`, flag `2`): warped video as aligned guide at frame 0
      - `video_guide2` (`input_frames2`, flag `+`): original source video as <Video 1> Ref2VA reference
    WanGP's upstream `MiniMaxH3Pipeline.generate` skips `video_sources` whenever `aligned_control is not None`.
    This runtime patch enables `input_frames2`/`input_frames3` when `aligned_control` is combined with `+`/`*`
    without modifying any file inside WanGP on disk.
    """
    try:
        from models.minimax_h3 import pipeline as h3_pipe_mod
    except Exception as exc:
        return False, f"MiniMax-H3 pipeline module unavailable: {exc}"

    cls = getattr(h3_pipe_mod, "MiniMaxH3Pipeline", None)
    if cls is None:
        return False, "MiniMaxH3Pipeline class not found."
    if getattr(cls, "_crossview_ref2va_patched", False):
        return True, "already_patched"

    pipe_file = getattr(h3_pipe_mod, "__file__", None)
    if not pipe_file or not os.path.isfile(pipe_file):
        return False, "MiniMax-H3 pipeline source file not found."

    with open(pipe_file, "r", encoding="utf-8") as reader:
        source_text = reader.read()

    if _OLD_VIDEO_SOURCES_BLOCK not in source_text:
        # Upstream may already support aligned_control + input_frames2
        cls._crossview_ref2va_patched = True
        return True, "upstream_compatible"

    tree = ast.parse(source_text, filename=pipe_file)
    target_func = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3Pipeline":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "generate":
                    target_func = item
                    break
            break

    if target_func is None:
        return False, "Could not locate MiniMaxH3Pipeline.generate in AST."

    start_line = (
        min(dec.lineno for dec in target_func.decorator_list)
        if target_func.decorator_list
        else target_func.lineno
    )
    end_line = target_func.end_lineno
    lines = source_text.splitlines(keepends=True)
    method_src = "".join(lines[start_line - 1: end_line])
    dedented_src = textwrap.dedent(method_src)

    old_dedented = textwrap.dedent(_OLD_VIDEO_SOURCES_BLOCK)
    new_dedented = textwrap.dedent(_NEW_VIDEO_SOURCES_BLOCK)
    # Match method-body indentation (4 spaces after class dedent)
    old_body = textwrap.indent(old_dedented, "    ")
    new_body = textwrap.indent(new_dedented, "    ")
    if old_body not in dedented_src:
        return False, "Expected video_sources block not matched inside generate()."

    patched_src = dedented_src.replace(old_body, new_body, 1)
    local_ns: dict[str, Any] = {}
    code = compile(patched_src, pipe_file, "exec")
    exec(code, h3_pipe_mod.__dict__, local_ns)
    if "generate" not in local_ns:
        return False, "Compiled patch did not define generate()."

    cls.generate = local_ns["generate"]
    cls._crossview_ref2va_patched = True
    print("[CrossView-Plugin] Enabled aligned guide (`2`) + Ref2VA reference video (`+`) in MiniMaxH3Pipeline.")
    return True, "patched"


def ensure_h3_vae_progress_callback_compat() -> tuple[bool, str]:
    """Drop Status Pro's unsupported progress_callback before H3 VAE decode.

    Status Pro may pass this keyword to its observed ``decode`` method. The
    Sliding Window Latents wrapper accepts arbitrary kwargs and forwards them
    to ``MiniMaxH3VideoVAE.decode``, whose API does not accept this callback.
    Install an adapter on that class so both wrapper orders remain compatible.
    """
    try:
        from models.minimax_h3.video_vae import MiniMaxH3VideoVAE
    except Exception as exc:
        return False, f"MiniMax-H3 video VAE module unavailable: {exc}"

    if getattr(MiniMaxH3VideoVAE, "_crossview_progress_callback_patched", False):
        return True, "already_patched"

    original_decode = getattr(MiniMaxH3VideoVAE, "decode", None)
    if not callable(original_decode):
        return False, "MiniMaxH3VideoVAE.decode not found."

    @functools.wraps(original_decode)
    def decode_without_unsupported_progress(self, latents, *args, **kwargs):
        kwargs.pop("progress_callback", None)
        return original_decode(self, latents, *args, **kwargs)

    MiniMaxH3VideoVAE.decode = decode_without_unsupported_progress
    MiniMaxH3VideoVAE._crossview_progress_callback_patched = True
    print("[CrossView-Plugin] Enabled Status Pro progress_callback compatibility for MiniMax-H3 VAE decode.")
    return True, "patched"


def is_ref2va_model_def(model_def: dict[str, Any]) -> bool:
    if not isinstance(model_def, dict):
        return False
    arch = str(model_def.get("architecture") or model_def.get("model_type") or "").lower()
    if "ref2va" not in arch:
        return False
    if "tts" in arch or "viggle" in arch or "image" in arch:
        return False
    return True


def build_ref2va_task_settings(
    *,
    model_type: str,
    prompt: str,
    warp_video_path: str,
    source_video_path: str,
    width: int,
    height: int,
    frame_count: int,
    crossview_strength: float = 0.8,
    accelerator_name: str = "Lightx2v Ref2V Fusion 8 Steps v1.0 (Recommended)",
    steps: int = 8,
    flow_shift: float = 12.0,
    sample_solver: str = "euler",
    guidance_scale: float = 1.0,
    seed: int = -1,
    keep_source_audio: bool = False,
    two_phase_upscale: bool = False,
    vae_upsampling: str = "",
    reference_images: list[str] | None = None,
    config: str = "",
) -> dict[str, Any]:
    """Build WanGP settings for CrossView-Warp Ref2VA.

    ``keep_source_audio`` remains in the API for callers, but the two-video
    CrossView task cannot use WanGP's KS validation path; callers attach the
    original soundtrack to the rendered file instead.
    """
    clean_prompt = (prompt or "").strip() or "crossview."
    if "crossview" not in clean_prompt.lower():
        clean_prompt = f"crossview. {clean_prompt}"

    accel = REF2VA_ACCELERATORS.get(accelerator_name) or {}
    accel_lora = accel.get("lora")
    accel_mult = str(accel.get("multiplier", "1.0"))

    loras = [CROSSVIEW_LORA_URL]
    if two_phase_upscale:
        # 2-phase: keep CrossView LoRA in both phases, use selected accelerator (or 1)
        mults = [f"{float(crossview_strength):.3g};{float(crossview_strength):.3g}"]
        if accel_lora:
            loras.append(accel_lora)
            mults.append(f"{accel_mult};{accel_mult}")
    else:
        mults = [f"{float(crossview_strength):.3g}"]
        if accel_lora:
            loras.append(accel_lora)
            mults.append(accel_mult)

    settings: dict[str, Any] = {
        "model_type": model_type,
        "prompt": clean_prompt,
        "resolution": f"{int(width)}x{int(height)}",
        "video_length": int(frame_count),
        "video_prompt_type": "V+U2",
        "video_guide": warp_video_path,
        "video_guide2": source_video_path,
        # WanGP rejects KS for this task because it has two video inputs
        # (the warped guide and the Ref2VA source). Crossview muxes the source
        # soundtrack onto the completed render instead.
        "audio_prompt_type": "",
        "activated_loras": loras,
        "loras_multipliers": " ".join(mults),
        "num_inference_steps": int(steps),
        "flow_shift": float(flow_shift),
        "sample_solver": str(sample_solver),
        "guidance_scale": float(guidance_scale),
        "guidance_phases": 2 if two_phase_upscale else 1,
        "seed": int(seed),
        "image_mode": 0,
        "batch_size": 1,
    }
    if two_phase_upscale:
        settings["num_inference_steps2"] = 3
        settings["switch_threshold"] = 0.834942
    if vae_upsampling:
        settings["spatial_upsampling"] = vae_upsampling
    if config:
        settings["config"] = str(config)
    if isinstance(reference_images, str):
        reference_images = [reference_images]
    refs = []
    for image in reference_images or []:
        if isinstance(image, (tuple, list)) and image:
            image = image[0]
        elif isinstance(image, dict):
            image = image.get("path") or image.get("name") or image.get("url")
        if image is not None and str(image).strip():
            refs.append(str(image))
    if refs:
        # WanGP selects the model-declared image-reference mode from image_refs.
        settings["image_refs"] = refs
    return settings
