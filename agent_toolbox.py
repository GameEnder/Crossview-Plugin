"""Agent toolbox (`wangp_plugins`) exposing CrossView Warp to Showrunner, Deepy Prime, Deepy Python, and MCP."""

from __future__ import annotations

import json
import math
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Literal

from shared.utils.process_locks import acquire_GPU_ressources, any_GPU_process_running, release_GPU_ressources

from .crossview_engine import build_warp, coerce_params
from .geometry_estimator import (
    DEPTH_BACKENDS,
    RESOLUTION_PRESETS,
    align32,
    estimate_geometry,
    load_mask_image,
    load_video_frames,
    mux_audio_track,
    probe_video_stats,
    resolve_target_dimensions,
    save_mp4_video,
    snap_h3_frame_count,
    video_has_audio,
)
from .h3_bridge import (
    CROSSVIEW_LORA_URL,
    REF2VA_ACCELERATORS,
    build_ref2va_task_settings,
    ensure_aligned_guide_with_ref_video_support,
    is_ref2va_model_def,
)

TOOLBOX_ID = "crossview_warp"
TOOLBOX_SUMMARY = (
    "Reshoot or change the camera viewpoint of an existing video or Showrunner shot (orbit azimuth/elevation "
    "or keyframed camera moves), optionally guided by reference images, using MoGe-2 / Depth Anything depth-warping "
    "and MiniMax-H3 Ref2VA + CrossView-Warp LoRA."
)
TOOLBOX_GUIDE = (
    "Use `crossview_warp` when asked to re-render an existing video or shot from a new camera angle, orbit around a "
    "subject, or apply a keyframed camera move.\n"
    "- Call `list_options` first if you need to check which MiniMax-H3 Ref2VA models and accelerators are available.\n"
    "- Call `reshoot` for the full end-to-end pipeline: estimates metric geometry (MoGe-2 recommended), builds the "
    "aligned warp guide + resized source reference, and generates the new viewpoint with MiniMax-H3 Ref2VA.\n"
    "- Call `warp_video` if you only want the depth-warped control video (with magenta disocclusion holes) and orbit diagram.\n"
    "- Translate camera direction into pose values: negative `azimuth` moves camera left around the subject, positive "
    "moves right; positive `elevation` raises it and negative lowers it. `distance` below 1.0 moves closer; above 1.0 "
    "moves farther away. These move the camera relative to the source, not the subject. Put camera movement in these "
    "parameters or `keyframes`, not only in the text prompt. Keep the source action and identity.\n"
    "- Prefer the Green zone (±45° azimuth, +30°/-20° elevation); Yellow zone (±90° azimuth, +45°/-35° elevation) "
    "is the training boundary. Avoid near-zero angle changes (<5° total). Use modest zoom changes; the LoRA follows "
    "orbit angles more reliably than large distance changes.\n"
    "- For a continuous camera move, pass 2+ unique, 1-based in-range keyframes. Each requires numeric `f`, `az`, `el`, "
    "and `dist`; optional fields `vs`, `px`, `py`, `pz` animate lens shift and pivot. Use different `dist` values to "
    "animate zoom. `interp_motion` supports linear, ease_in, ease_out, ease_in_out, and smooth.\n"
    "- `keep_source_aim=true` preserves source framing. `hfov=0` requests automatic MoGe-2 intrinsics; "
    "`vertical_shift` shifts lens framing and does not raise/lower the orbit camera.\n"
    "- Manual pivot uses `pivot_override=true`, X/Y in -100..100 (+X right, +Y down), Z in 0.01..100 "
    "(larger is farther). A supplied frame-0 `pivot_mask` takes precedence over manual pivot coordinates.\n"
    "- Keep `crossview` in `prompt`; describe appearance and newly revealed areas. `reference_images` accepts image "
    "paths, aliases, or Gallery media IDs; refer to them in the prompt as `<Picture 1>`, `<Picture 2>`, etc.\n"
    "- `reshoot` also supports depth backend/resolution/duration, Ref2VA model and accelerator selection, LoRA strength, "
    "steps, flow shift, sampler, CFG, seed, source audio attachment, two-phase upscale, and H3 VAE upsampling. "
    "Use `list_options` for installed choices.\n"
    "- For appearance or scene guidance, pass one or more `reference_images` to `reshoot` and refer to them as "
    "`<Picture 1>`, `<Picture 2>`, etc. in the prompt.\n"
    "- In Showrunner, pass the returned `output_file` to `showrunner` `record_take`, then review the take. "
    "Use `output_file` after source audio is remuxed; the gallery `media_id` may not exist for that file."
)
RESHOOT_ROUTING = (
    "Changing the camera viewpoint, orbiting, or reshooting an existing video or Showrunner shot from a new angle "
    "with CrossView Warp"
)


class _AgentAbort(Exception):
    """Raised when the caller cancels the agent action."""


def _parse_resolution(resolution: str | None, src_w: int, src_h: int) -> tuple[int, int]:
    if not resolution or not str(resolution).strip():
        return resolve_target_dimensions(src_w, src_h, RESOLUTION_PRESETS[0])
    text = str(resolution).strip().lower()
    if "x" in text:
        parts = text.split("x", 1)
        try:
            w, h = int(parts[0].strip()), int(parts[1].strip())
            if w >= 64 and h >= 64:
                return align32(w), align32(h)
        except ValueError:
            pass
    return resolve_target_dimensions(src_w, src_h, str(resolution))


def _resolve_output_file(ctx, output: str | None, default_dir: Path, default_name: str) -> Path:
    if output is not None and str(output).strip():
        raw = str(output).strip()
        p = Path(raw)
        if raw.endswith(("/", "\\")) or p.is_dir():
            p.mkdir(parents=True, exist_ok=True)
            return p / default_name
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    default_dir.mkdir(parents=True, exist_ok=True)
    return default_dir / default_name


def _pick_ref2va_model(ctx, requested_model: str | None) -> str:
    available: list[str] = []
    try:
        for mdef in ctx.session.list_model_defs():
            if not is_ref2va_model_def(mdef):
                continue
            mtype = str(mdef.get("model_type") or mdef.get("architecture") or "").strip()
            if mtype:
                available.append(mtype)
    except Exception:
        pass
    if requested_model and str(requested_model).strip():
        req = str(requested_model).strip()
        if available and req not in available:
            raise ValueError(
                f"Model '{req}' is not a MiniMax-H3 Ref2VA model. Available Ref2VA models: {', '.join(available)}"
            )
        return req
    if "minimax_h3_ref2va_pruned" in available:
        return "minimax_h3_ref2va_pruned"
    if available:
        return available[0]
    return "minimax_h3_ref2va_pruned"


def _pick_accelerator(requested: str | None) -> tuple[str, dict[str, Any]]:
    if not requested or not str(requested).strip():
        name = next(iter(REF2VA_ACCELERATORS))
        return name, REF2VA_ACCELERATORS[name]
    req = str(requested).strip()
    if req in REF2VA_ACCELERATORS:
        return req, REF2VA_ACCELERATORS[req]
    low = req.casefold()
    for name, cfg in REF2VA_ACCELERATORS.items():
        if low in name.casefold():
            return name, cfg
    raise ValueError(
        f"Unknown accelerator '{req}'. Available: {', '.join(REF2VA_ACCELERATORS.keys())}"
    )


class CrossViewAgent:
    """Toolbox handler exposing CrossView Warp actions to WanGP agents & Showrunner."""

    def __init__(self, plugin) -> None:
        self.plugin = plugin

    def register(self) -> None:
        plugin = self.plugin
        plugin.register_deepy_toolbox(
            TOOLBOX_SUMMARY,
            guide=TOOLBOX_GUIDE,
            toolbox_id=TOOLBOX_ID,
            display_name="CrossView Warp",
        )

        plugin.register_deepy_action(
            self.list_options,
            uses_gpu=False,
            summary="List available MiniMax-H3 Ref2VA models, accelerators, depth backends, and angle coverage guidelines.",
            example={"plugin": TOOLBOX_ID, "action": "list_options", "arguments": {}},
        )

        plugin.register_deepy_action(
            self.warp_video,
            uses_gpu=True,
            paths={"source": "read", "output": "write", "pivot_mask": "read"},
            summary="Estimate geometry (MoGe-2 or Depth Anything) and build only the depth-warped control video + orbit diagram.",
            parameters={
                "source": {"description": "Source video path, @alias, or Gallery media id."},
                "output": {"description": "Optional output .mp4 file or folder path for the warp video."},
                "azimuth": {"description": "Horizontal orbit angle relative to source (-180..180, default 0). Negative moves camera left around subject; positive moves right. Best within ±45° (green), ±90° (yellow)."},
                "elevation": {"description": "Vertical orbit angle relative to source (-90..90). Positive raises camera; negative lowers it. Best within +30°/-20° (green)."},
                "distance": {"description": "Relative camera distance (0.1..3.0, default 1.0): below 1 moves closer, above 1 farther. Use modest changes; LoRA follows angles more reliably than distance."},
                "hfov": {"description": "Horizontal FOV in degrees (20..120, or 0 for auto from MoGe-2 intrinsics)."},
                "vertical_shift": {"description": "Vertical lens framing shift fraction (-1..1, default 0); it does not change orbit elevation."},
                "depth_backend": {"enum": [code for _label, code in DEPTH_BACKENDS if code != "external"], "description": "Geometry estimator (moge2 recommended)."},
                "moge_detail": {"minimum": 0, "maximum": 9, "description": "MoGe-2 token detail level (0..9, default 6)."},
                "resolution": {"description": "Optional WxH target (e.g. '832x480') or preset name; omitted uses ~0.5 MP preserving source aspect."},
                "duration_s": {"minimum": 2.4, "maximum": 15.0, "description": "Optional clip duration in seconds (snapped to 17n+5 frames @ 24fps)."},
                "resize_mode": {"enum": ["crop", "resize"], "description": "Fit mode to target resolution."},
                "keep_source_aim": {"description": "Keep source camera aim while orbiting pivot (recommended true)."},
                "pivot_override": {"description": "Use explicit pivot_x/y/z instead of auto central foreground centroid."},
                "pivot_x": {"minimum": -100, "maximum": 100, "description": "Manual pivot X in source-camera depth units (+ right, default 0; range -100..100). Used when pivot_override is true and no pivot_mask is supplied."},
                "pivot_y": {"minimum": -100, "maximum": 100, "description": "Manual pivot Y in source-camera depth units (+ down, default 0; range -100..100). Used when pivot_override is true and no pivot_mask is supplied."},
                "pivot_z": {"minimum": 0.01, "maximum": 100, "description": "Manual pivot depth in source-camera depth units (default 1.05; range 0.01..100). Larger values place the pivot farther from the camera."},
                "pivot_mask": {"description": "Optional subject mask image on frame 0 to anchor the orbit pivot."},
                "scale_smooth": {"minimum": 0, "maximum": 300, "description": "MoGe-2 temporal scale smoothing radius in frames (0=off, e.g. 12 removes flicker)."},
                "keyframes": {"description": "Optional list/JSON of 2+ unique, in-range, 1-based keyframes. Each requires numeric {f, az, el, dist}; optional vs, px, py, pz animate lens shift and pivot. Different dist values animate zoom."},
                "interp_motion": {"enum": ["linear", "ease_in", "ease_out", "ease_in_out", "smooth"], "description": "Camera path interpolation mode."},
                "keep_audio": {"description": "Copy source audio track onto the output warp MP4 if present."},
            },
            example={
                "plugin": TOOLBOX_ID,
                "action": "warp_video",
                "arguments": {"source": "@outputs/clip.mp4", "azimuth": -30, "elevation": 15},
            },
        )

        plugin.register_deepy_action(
            self.reshoot,
            uses_gpu=True,
            paths={"source": "read", "output": "write", "pivot_mask": "read", "reference_images": "read"},
            routing=RESHOOT_ROUTING,
            summary="Reshoot an existing video or Showrunner shot from a new camera angle or keyframed orbit, optionally guided by reference images, using CrossViewWarp + MiniMax-H3 Ref2VA.",
            parameters={
                "source": {"description": "Source video path, @alias, or Gallery media id (e.g. a Showrunner take or input video)."},
                "output": {"description": "Optional output .mp4 file or folder path; omitted saves to @outputs/crossview_warp/."},
                "prompt": {"description": "Text prompt; keeps/prepends the 'crossview.' trigger word. Optionally describe newly revealed disoccluded areas."},
                "reference_images": {"description": "Optional image path(s), @alias(es), or Gallery media ID(s) to guide appearance and scene details. In the prompt, refer to them as <Picture 1>, <Picture 2>, etc."},
                "azimuth": {"description": "Horizontal orbit angle relative to source (-180..180, default 0). Negative moves camera left around subject; positive moves right. Green zone ±45°, Yellow zone ±90°."},
                "elevation": {"description": "Vertical orbit angle relative to source (-90..90). Positive raises camera; negative lowers it. Green zone +30°/-20°, Yellow zone +45°/-35°."},
                "distance": {"description": "Relative camera distance (0.1..3.0, default 1.0): below 1 moves closer, above 1 farther. Use modest changes; LoRA follows angles more reliably than distance."},
                "hfov": {"description": "Horizontal FOV in degrees (20..120, or 0 for auto from MoGe-2)."},
                "vertical_shift": {"description": "Vertical lens framing shift fraction (-1..1, default 0); it does not change orbit elevation."},
                "depth_backend": {"enum": [code for _label, code in DEPTH_BACKENDS if code != "external"], "description": "Geometry backend (moge2 recommended)."},
                "moge_detail": {"minimum": 0, "maximum": 9, "description": "MoGe-2 detail level (0..9, default 6)."},
                "resolution": {"description": "Optional target WxH (e.g. '832x480'); omitted picks ~0.5 MP matching source aspect."},
                "duration_s": {"minimum": 2.4, "maximum": 15.0, "description": "Optional duration in seconds (snapped to 17n+5 @ 24fps)."},
                "resize_mode": {"enum": ["crop", "resize"], "description": "Fit mode to target resolution."},
                "keep_source_aim": {"description": "Keep source camera aim while orbiting pivot (recommended true)."},
                "pivot_override": {"description": "Use explicit pivot_x/y/z instead of auto pivot."},
                "pivot_x": {"minimum": -100, "maximum": 100, "description": "Manual pivot X in source-camera depth units (+ right, default 0; range -100..100). Used when pivot_override is true and no pivot_mask is supplied."},
                "pivot_y": {"minimum": -100, "maximum": 100, "description": "Manual pivot Y in source-camera depth units (+ down, default 0; range -100..100). Used when pivot_override is true and no pivot_mask is supplied."},
                "pivot_z": {"minimum": 0.01, "maximum": 100, "description": "Manual pivot depth in source-camera depth units (default 1.05; range 0.01..100). Larger values place the pivot farther from the camera."},
                "pivot_mask": {"description": "Optional frame-0 mask image of the subject to orbit."},
                "scale_smooth": {"minimum": 0, "maximum": 300, "description": "MoGe-2 temporal scale smoothing radius in frames (0=off)."},
                "keyframes": {"description": "Optional list/JSON of 2+ unique, in-range, 1-based keyframes. Each requires numeric {f, az, el, dist}; optional vs, px, py, pz animate lens shift and pivot. Different dist values animate zoom."},
                "interp_motion": {"enum": ["linear", "ease_in", "ease_out", "ease_in_out", "smooth"], "description": "Camera path interpolation mode."},
                "model_type": {"description": "Optional MiniMax-H3 Ref2VA model id (defaults to minimax_h3_ref2va_pruned or first Ref2VA model)."},
                "accelerator": {"description": "Accelerator preset name (defaults to Lightx2v Ref2V Fusion 8 Steps v1.0)."},
                "lora_strength": {"minimum": 0.0, "maximum": 1.5, "description": "CrossView-Warp LoRA strength (0.8-1.0 recommended, default 0.8)."},
                "steps": {"minimum": 1, "maximum": 50, "description": "Inference steps override (defaults to accelerator's steps, e.g. 8)."},
                "flow_shift": {"minimum": 1.0, "maximum": 20.0, "description": "Flow shift (default 12.0)."},
                "sample_solver": {"enum": ["euler", "res_multistep", "er_sde", "ralston_2s"], "description": "Sampler override."},
                "guidance_scale": {"minimum": 1.0, "maximum": 10.0, "description": "CFG scale override (1.0 for turbo accelerators)."},
                "seed": {"description": "Random seed (-1 = random)."},
                "keep_audio": {"description": "Attach the source video soundtrack to the generated video after generation, if present."},
                "two_phase_upscale": {"description": "Enable 2-phase latent upscale."},
                "vae_upsampling": {"enum": ["", "h3_vae*1", "h3_vae*1.5", "h3_vae*2"], "description": "Optional MiniMax-H3 X2 detail VAE upsampler."},
            },
            example={
                "plugin": TOOLBOX_ID,
                "action": "reshoot",
                "arguments": {
                    "source": "@outputs/clip.mp4",
                    "azimuth": -35,
                    "elevation": 15,
                    "prompt": "crossview.",
                },
            },
        )

    def list_options(self, ctx) -> dict[str, Any]:
        """Return installed Ref2VA models, accelerator presets, depth backends, and CrossView usage hints."""
        ref2va_models = []
        try:
            for mdef in ctx.session.list_model_defs():
                if is_ref2va_model_def(mdef):
                    ref2va_models.append({
                        "model_type": mdef.get("model_type") or mdef.get("architecture"),
                        "name": mdef.get("name"),
                    })
        except Exception:
            pass
        return {
            "status": "done",
            "ref2va_models": ref2va_models,
            "accelerators": [
                {
                    "name": name,
                    "steps": cfg.get("steps"),
                    "solver": cfg.get("solver"),
                    "flow_shift": cfg.get("flow_shift"),
                    "guidance_scale": cfg.get("guidance_scale"),
                }
                for name, cfg in REF2VA_ACCELERATORS.items()
            ],
            "depth_backends": [{"code": code, "label": label} for label, code in DEPTH_BACKENDS if code != "external"],
            "crossview_lora_url": CROSSVIEW_LORA_URL,
            "recommended_lora_strength": [0.8, 1.0],
            "recommended_zones": {
                "green": {"azimuth_deg": [-45, 45], "elevation_deg": [-20, 30]},
                "yellow": {"azimuth_deg": [-90, 90], "elevation_deg": [-35, 45]},
            },
        }

    def _prepare_and_build_warp(
        self,
        ctx,
        *,
        source: str,
        run_dir: Path,
        azimuth: float,
        elevation: float,
        distance: float,
        hfov: float,
        vertical_shift: float,
        depth_backend: str,
        moge_detail: int,
        resolution: str | None,
        duration_s: float | None,
        resize_mode: str,
        keep_source_aim: bool,
        pivot_override: bool,
        pivot_x: float,
        pivot_y: float,
        pivot_z: float,
        pivot_mask: str | None,
        scale_smooth: int,
        depth_ratio: float,
        smooth_depth: bool,
        invert_depth: bool,
        keyframes: str | list[dict[str, Any]] | None,
        interp_motion: str,
        keep_audio: bool,
        progress_span: tuple[int, int] = (0, 100),
    ) -> dict[str, Any]:
        if ctx.cancelled():
            raise _AgentAbort()

        src_path = Path(str(source))
        if not src_path.is_file():
            raise ValueError(f"Source video not found: {source}")

        stats = probe_video_stats(str(src_path))
        target_w, target_h = _parse_resolution(resolution, stats["width"], stats["height"])
        dur = float(duration_s) if duration_s is not None else max(2.4, min(15.0, stats["duration"] or 5.1))
        target_frames = min(362, snap_h3_frame_count(int(round(dur * 24.0)), min_frames=56))

        p_start, p_end = progress_span
        ctx.progress(p_start, 100, f"Decoding {target_frames}f @ {target_w}x{target_h}")
        rgb = load_video_frames(
            str(src_path),
            target_w=target_w,
            target_h=target_h,
            target_frames=target_frames,
            target_fps=24.0,
            resize_mode=resize_mode,
        )
        pmask = load_mask_image(pivot_mask, target_w, target_h) if pivot_mask else None
        has_audio = video_has_audio(str(src_path))

        run_dir.mkdir(parents=True, exist_ok=True)
        source_resized_path = str(run_dir / "source_resized.mp4")
        save_mp4_video(
            rgb,
            source_resized_path,
            fps=24.0,
            audio_source_path=str(src_path) if (keep_audio and has_audio) else None,
        )

        if any_GPU_process_running(ctx.state, "CrossViewWarpAgent"):
            raise RuntimeError("Another GPU process is currently running in WanGP.")

        def on_geom_prog(done: int, total: int, msg: str) -> None:
            if ctx.cancelled():
                raise _AgentAbort()
            pct = p_start + int(round((p_end - p_start) * 0.75 * (done / max(1, total))))
            ctx.progress(pct, 100, msg)

        acquire_GPU_ressources(ctx.state, "CrossViewWarpAgent", "CrossView Warp Geometry")
        try:
            if hasattr(self.plugin, "release_model") and callable(self.plugin.release_model):
                try:
                    self.plugin.release_model()
                except Exception:
                    pass
            geom = estimate_geometry(
                rgb,
                backend=depth_backend,
                moge_detail=int(moge_detail),
                progress_callback=on_geom_prog,
            )
        finally:
            release_GPU_ressources(ctx.state, "CrossViewWarpAgent")

        kf_str = json.dumps(keyframes) if isinstance(keyframes, list) else str(keyframes or "")
        params = coerce_params({
            "azimuth": azimuth,
            "elevation": elevation,
            "distance": distance,
            "hfov": hfov,
            "vertical_shift": vertical_shift,
            "depth_ratio": depth_ratio,
            "smooth_depth": smooth_depth,
            "invert_depth": invert_depth,
            "pivot_override": pivot_override,
            "pivot_x": pivot_x,
            "pivot_y": pivot_y,
            "pivot_z": pivot_z,
            "keep_source_aim": keep_source_aim,
            "use_keyframes": bool(kf_str.strip() and kf_str.strip() not in ("[]", "null")),
            "keyframes": kf_str,
            "interp_motion": interp_motion,
            "scale_smooth": scale_smooth,
        })

        def on_warp_prog(done: int, total: int) -> None:
            pct = p_start + int(round((p_end - p_start) * (0.75 + 0.25 * (done / max(1, total)))))
            ctx.progress(pct, 100, f"Warping frame {done}/{total}")

        def check_abort() -> None:
            if ctx.cancelled():
                raise _AgentAbort()

        warp_rgb, orbit_img, meta = build_warp(
            rgb,
            metric_z=geom["metric_z"],
            metric_mask=geom["metric_mask"],
            fx_norm=geom["fx_norm"],
            depth_rel=geom["depth_rel"],
            pivot_mask=pmask,
            params=params,
            progress_callback=on_warp_prog,
            abort_check=check_abort,
            render_orbit=True,
        )

        warp_path = str(run_dir / "warp.mp4")
        save_mp4_video(
            warp_rgb,
            warp_path,
            fps=24.0,
            audio_source_path=str(src_path) if (keep_audio and has_audio) else None,
            crf=14,
        )
        orbit_path = str(run_dir / "orbit_view.png")
        if orbit_img is not None:
            from PIL import Image
            Image.fromarray(orbit_img).save(orbit_path)

        return {
            "source_resized_path": source_resized_path,
            "warp_path": warp_path,
            "orbit_path": orbit_path,
            "width": target_w,
            "height": target_h,
            "frame_count": target_frames,
            "has_audio": has_audio,
            "meta": meta,
        }

    def warp_video(
        self,
        ctx,
        source: str,
        output: str | None = None,
        azimuth: float = 0.0,
        elevation: float = 20.0,
        distance: float = 1.0,
        hfov: float = 50.0,
        vertical_shift: float = 0.0,
        depth_backend: Literal["moge2", "vitl", "vitb", "da3_metric_large"] = "moge2",
        moge_detail: int = 6,
        resolution: str | None = None,
        duration_s: float | None = None,
        resize_mode: Literal["crop", "resize"] = "crop",
        keep_source_aim: bool = True,
        pivot_override: bool = True,
        pivot_x: float = 0.0,
        pivot_y: float = 0.0,
        pivot_z: float = 1.05,
        pivot_mask: str | None = None,
        scale_smooth: int = 0,
        depth_ratio: float = 6.0,
        smooth_depth: bool = False,
        invert_depth: bool = False,
        keyframes: str | list[dict[str, Any]] | None = None,
        interp_motion: Literal["linear", "ease_in", "ease_out", "ease_in_out", "smooth"] = "linear",
        keep_audio: bool = True,
    ) -> dict[str, Any]:
        """Build the depth-warped control video (with magenta holes) and orbit view diagram."""
        stamp = time.strftime("%Y%m%d_%H%M%S")
        run_dir = ctx.outputs_dir / "crossview_warp" / f"warp_{stamp}"
        try:
            prep = self._prepare_and_build_warp(
                ctx,
                source=source,
                run_dir=run_dir,
                azimuth=azimuth,
                elevation=elevation,
                distance=distance,
                hfov=hfov,
                vertical_shift=vertical_shift,
                depth_backend=depth_backend,
                moge_detail=moge_detail,
                resolution=resolution,
                duration_s=duration_s,
                resize_mode=resize_mode,
                keep_source_aim=keep_source_aim,
                pivot_override=pivot_override,
                pivot_x=pivot_x,
                pivot_y=pivot_y,
                pivot_z=pivot_z,
                pivot_mask=pivot_mask,
                scale_smooth=scale_smooth,
                depth_ratio=depth_ratio,
                smooth_depth=smooth_depth,
                invert_depth=invert_depth,
                keyframes=keyframes,
                interp_motion=interp_motion,
                keep_audio=keep_audio,
                progress_span=(0, 100),
            )
        except _AgentAbort:
            return {"status": "stopped", "message": "CrossView warp cancelled."}

        warp_out = prep["warp_path"]
        if output is not None and str(output).strip():
            dest = _resolve_output_file(ctx, output, run_dir, f"crossview_warp_{stamp}.mp4")
            if str(dest) != warp_out:
                shutil.copy2(warp_out, dest)
                warp_out = str(dest)

        return {
            "status": "done",
            "warp_file": ctx.virtualize(warp_out),
            "source_file": ctx.virtualize(prep["source_resized_path"]),
            "orbit_file": ctx.virtualize(prep["orbit_path"]),
            "width": prep["width"],
            "height": prep["height"],
            "frame_count": prep["frame_count"],
            "has_audio": prep["has_audio"],
            "meta": prep["meta"],
        }

    def reshoot(
        self,
        ctx,
        source: str,
        output: str | None = None,
        prompt: str = "crossview.",
        reference_images: list[str] | str | None = None,
        azimuth: float = 0.0,
        elevation: float = 20.0,
        distance: float = 1.0,
        hfov: float = 50.0,
        vertical_shift: float = 0.0,
        depth_backend: Literal["moge2", "vitl", "vitb", "da3_metric_large"] = "moge2",
        moge_detail: int = 6,
        resolution: str | None = None,
        duration_s: float | None = None,
        resize_mode: Literal["crop", "resize"] = "crop",
        keep_source_aim: bool = True,
        pivot_override: bool = True,
        pivot_x: float = 0.0,
        pivot_y: float = 0.0,
        pivot_z: float = 1.05,
        pivot_mask: str | None = None,
        scale_smooth: int = 0,
        depth_ratio: float = 6.0,
        smooth_depth: bool = False,
        invert_depth: bool = False,
        keyframes: str | list[dict[str, Any]] | None = None,
        interp_motion: Literal["linear", "ease_in", "ease_out", "ease_in_out", "smooth"] = "linear",
        model_type: str | None = None,
        accelerator: str | None = None,
        lora_strength: float = 0.8,
        steps: int | None = None,
        flow_shift: float = 12.0,
        sample_solver: Literal["euler", "res_multistep", "er_sde", "ralston_2s"] | None = None,
        guidance_scale: float | None = None,
        seed: int = -1,
        keep_audio: bool = False,
        two_phase_upscale: bool = False,
        vae_upsampling: Literal["", "h3_vae*1", "h3_vae*1.5", "h3_vae*2"] = "",
    ) -> dict[str, Any]:
        """Full CrossView-Warp pipeline: estimate geometry, warp video, and generate new viewpoint with MiniMax-H3 Ref2VA."""
        ok, msg = ensure_aligned_guide_with_ref_video_support()
        if not ok:
            return {"status": "error", "error": f"MiniMax-H3 Ref2VA bridge failed: {msg}"}

        chosen_model = _pick_ref2va_model(ctx, model_type)
        accel_name, accel_cfg = _pick_accelerator(accelerator)
        resolved_steps = int(steps if steps is not None else accel_cfg.get("steps", 8))
        resolved_solver = str(sample_solver if sample_solver is not None else accel_cfg.get("solver", "euler"))
        resolved_cfg = float(guidance_scale if guidance_scale is not None else accel_cfg.get("guidance_scale", 1.0))

        stamp = time.strftime("%Y%m%d_%H%M%S")
        run_dir = ctx.outputs_dir / "crossview_warp" / f"reshoot_{stamp}"

        try:
            prep = self._prepare_and_build_warp(
                ctx,
                source=source,
                run_dir=run_dir,
                azimuth=azimuth,
                elevation=elevation,
                distance=distance,
                hfov=hfov,
                vertical_shift=vertical_shift,
                depth_backend=depth_backend,
                moge_detail=moge_detail,
                resolution=resolution,
                duration_s=duration_s,
                resize_mode=resize_mode,
                keep_source_aim=keep_source_aim,
                pivot_override=pivot_override,
                pivot_x=pivot_x,
                pivot_y=pivot_y,
                pivot_z=pivot_z,
                pivot_mask=pivot_mask,
                scale_smooth=scale_smooth,
                depth_ratio=depth_ratio,
                smooth_depth=smooth_depth,
                invert_depth=invert_depth,
                keyframes=keyframes,
                interp_motion=interp_motion,
                keep_audio=keep_audio,
                progress_span=(0, 35),
            )
        except _AgentAbort:
            return {"status": "stopped", "message": "CrossView reshoot cancelled during geometry/warp prep."}

        task_settings = build_ref2va_task_settings(
            model_type=chosen_model,
            prompt=prompt,
            warp_video_path=prep["warp_path"],
            source_video_path=prep["source_resized_path"],
            width=prep["width"],
            height=prep["height"],
            frame_count=prep["frame_count"],
            crossview_strength=float(lora_strength),
            accelerator_name=accel_name,
            steps=resolved_steps,
            flow_shift=float(flow_shift),
            sample_solver=resolved_solver,
            guidance_scale=resolved_cfg,
            seed=int(seed),
            keep_source_audio=bool(keep_audio and prep["has_audio"]),
            two_phase_upscale=bool(two_phase_upscale),
            vae_upsampling=vae_upsampling or "",
            reference_images=reference_images,
        )

        class _Callbacks:
            def on_status(self, status):
                text = str(status or "").strip()
                if text:
                    ctx.progress(None, 100, text)

            def on_progress(self, update):
                raw_pct = float(getattr(update, "progress", 0.0) or 0.0)
                mapped = 35 + int(round(0.65 * max(0.0, min(100.0, raw_pct))))
                ctx.progress(mapped, 100, str(getattr(update, "status", "") or "Generating CrossView video..."))

        ctx.progress(35, 100, f"Submitting MiniMax-H3 Ref2VA ({chosen_model})...")
        job = ctx.session.submit_task(task_settings, callbacks=_Callbacks())
        finished = threading.Event()

        def watch_cancel():
            while not finished.wait(0.3):
                if ctx.cancelled() and not job.done:
                    job.cancel()
                    break

        watcher = threading.Thread(target=watch_cancel, name="crossview-agent-cancel", daemon=True)
        watcher.start()
        try:
            result = job.result()
        finally:
            finished.set()
            watcher.join(timeout=2.0)

        if result.cancelled:
            return {
                "status": "stopped",
                "message": "CrossView generation cancelled.",
                "warp_file": ctx.virtualize(prep["warp_path"]),
                "orbit_file": ctx.virtualize(prep["orbit_path"]),
            }
        if not result.success or not result.generated_files:
            err = str(result.errors[0]) if result.errors else "Generation failed without an output file."
            return {"status": "error", "error": err}

        gen_file = str(result.generated_files[0])
        if keep_audio and prep["has_audio"]:
            try:
                gen_file = mux_audio_track(gen_file, source)
            except Exception as exc:
                return {"status": "error", "error": f"Video generated, but source audio could not be attached: {exc}"}
        if output is not None and str(output).strip():
            dest = _resolve_output_file(ctx, output, run_dir, f"crossview_reshoot_{stamp}.mp4")
            if str(dest) != gen_file:
                shutil.copy2(gen_file, dest)
                gen_file = str(dest)

        v_out = ctx.virtualize(gen_file)
        payload: dict[str, Any] = {
            "status": "done",
            "output_file": v_out,
            "generated_files": [v_out],
            "warp_file": ctx.virtualize(prep["warp_path"]),
            "orbit_file": ctx.virtualize(prep["orbit_path"]),
            "model_type": chosen_model,
            "accelerator": accel_name,
            "width": prep["width"],
            "height": prep["height"],
            "frame_count": prep["frame_count"],
            "meta": prep["meta"],
        }
        artifacts = getattr(result, "artifacts", ()) or ()
        if not (keep_audio and prep["has_audio"]) and artifacts and getattr(artifacts[0], "media_id", None):
            payload["media_id"] = artifacts[0].media_id
        return payload
