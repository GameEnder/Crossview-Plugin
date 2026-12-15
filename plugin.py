"""WanGP CrossView Warp Plugin — ComfyUI-CrossViewWarp + MiniMax-H3 Ref2VA CrossView-Warp LoRA."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import gradio as gr
from fastapi import Request
from PIL import Image

from shared.gradio.progress import WangpProgress
from shared.gradio.gallery import AdvancedMediaGallery
from shared.utils.plugins import WAN2GPPlugin
from shared.utils.process_locks import acquire_GPU_ressources, any_GPU_process_running, release_GPU_ressources

from .agent_toolbox import CrossViewAgent
from .crossview_engine import (
    DEFAULT_WARP_PARAMS,
    HAVE_NUMBA,
    PreviewCache,
    build_warp,
    coerce_params,
)
from .geometry_estimator import (
    DEPTH_BACKENDS,
    MOGE2_DOWNLOAD_DEF,
    RESOLUTION_PRESETS,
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
    ensure_h3_vae_progress_callback_compat,
    is_ref2va_model_def,
)

PLUGIN_ID = "CrossViewWarpPlugin"
PLUGIN_NAME = "CrossView Warp"
WEB_PATH = "/crossview_warp_api"
PLUGIN_DIR = Path(__file__).resolve().parent
WIDGET_HTML_PATH = PLUGIN_DIR / "web" / "crossview_widget.html"


class CrossViewWarpPlugin(WAN2GPPlugin):
    """WanGP app plugin implementing CrossViewWarp + MiniMax-H3 Ref2VA CrossView-Warp LoRA."""

    def __init__(self):
        super().__init__()
        self.name = PLUGIN_NAME
        self.version = "1.2.1"
        self.description = (
            "Depth-warped camera viewpoint synthesis for MiniMax-H3 Ref2VA CrossView-Warp LoRA "
            "(MoGe-2 / Depth Anything, 3D Orbit Picker, Live Preview, and Keyframed Camera Moves)."
        )
        self._preview_cache = PreviewCache(max_entries=2)
        self._params_lock = threading.Lock()
        self._current_params: dict[str, Any] = dict(DEFAULT_WARP_PARAMS)
        self._session_lock = threading.Lock()
        self._prepared_clip: dict[str, Any] | None = None
        self._active_job: dict[str, Any] = {"job": None}
        self._generation_preview_lock = threading.Lock()
        self._generation_preview: tuple[bytes, str, int] | None = None
        self._bridge_status: tuple[bool, str] = (False, "not_initialized")

    def query_checkpoint_inventory(self):
        return [
            {
                "name": "MoGe-2 ViT-L",
                "variant": "Default",
                "model_types": ["moge2"],
                "download_defs": [MOGE2_DOWNLOAD_DEF],
            }
        ]

    def setup_ui(self):
        self._bridge_status = ensure_aligned_guide_with_ref_video_support()
        if not self._bridge_status[0]:
            print(f"[CrossView-Plugin] Warning: H3 pipeline bridge status: {self._bridge_status[1]}")
        vae_compat_status = ensure_h3_vae_progress_callback_compat()
        if not vae_compat_status[0]:
            print(f"[CrossView-Plugin] Warning: H3 VAE progress callback compatibility: {vae_compat_status[1]}")

        self.request_global("get_current_model_settings")
        self.request_global("release_model")
        self.request_global("switch_to_model")
        self.request_global("server_config")
        self.request_component("state")
        self.request_component("main_tabs")
        self.request_component("model_choice_target")
        self.request_component("refresh_form_trigger")

        self.register_web_app(WEB_PATH, self._create_web_app)
        self.add_custom_js(self._js_bridge())
        self.add_tab(
            tab_id="crossview_warp",
            label="CrossView Warp",
            component_constructor=self._build_ui,
        )
        CrossViewAgent(self).register()

    def _create_web_app(self):
        from fastapi import FastAPI
        from fastapi.responses import HTMLResponse, JSONResponse, Response

        app = FastAPI(title="CrossView Warp Widget API")

        @app.get("/", response_class=HTMLResponse)
        def widget_page():
            if not WIDGET_HTML_PATH.is_file():
                return HTMLResponse("<h3>CrossView widget HTML missing.</h3>", status_code=404)
            return HTMLResponse(WIDGET_HTML_PATH.read_text(encoding="utf-8"))

        @app.get("/state")
        def get_state():
            with self._params_lock:
                params_copy = dict(self._current_params)
            return JSONResponse({
                "params": params_copy,
                "cache_info": self._preview_cache.get_info("default"),
            })

        @app.get("/denoising-preview")
        def get_denoising_preview():
            with self._generation_preview_lock:
                preview = self._generation_preview
            if preview is None:
                return Response(status_code=204)
            return Response(
                content=preview[0],
                media_type=preview[1],
                headers={"Cache-Control": "no-store", "X-Preview-Version": str(preview[2])},
            )

        @app.post("/params")
        async def set_params(request: Request):
            try:
                payload = await request.json()
            except Exception:
                return JSONResponse({"error": "Invalid JSON"}, status_code=400)
            if not isinstance(payload, dict):
                return JSONResponse({"error": "Payload must be an object"}, status_code=400)
            with self._params_lock:
                merged = dict(self._current_params)
                merged.update(payload)
                self._current_params = coerce_params(merged)
                params_copy = dict(self._current_params)
            return JSONResponse({"params": params_copy})

        @app.post("/render")
        async def render_preview(request: Request):
            try:
                data = await request.json()
            except Exception:
                return JSONResponse({"error": "Invalid JSON"}, status_code=400)

            frame = int(data.get("frame", 1) or 1)
            iso = bool(data.get("iso", False))
            incoming_params = data.get("params")
            with self._params_lock:
                if isinstance(incoming_params, dict):
                    merged = dict(self._current_params)
                    merged.update(incoming_params)
                    params_to_use = coerce_params(merged)
                    self._current_params = params_to_use
                else:
                    params_to_use = dict(self._current_params)

            loop = asyncio.get_running_loop()
            try:
                jpeg_bytes, actual_frame, info = await loop.run_in_executor(
                    None,
                    self._preview_cache.render_frame,
                    "default",
                    frame,
                    params_to_use,
                    iso,
                )
            except KeyError:
                return JSONResponse({"error": "No cached clip — prepare geometry first."}, status_code=409)
            except Exception as exc:
                return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)

            cache_info = self._preview_cache.get_info("default") or {}
            header_info = json.dumps({
                "frame": actual_frame,
                "count": cache_info.get("count", 1),
                "pivot": info,
                "hfov_deg": info.get("hfov_deg"),
            })
            return Response(
                content=jpeg_bytes,
                media_type="image/jpeg",
                headers={
                    "Cache-Control": "no-store",
                    "X-Preview-Frame": str(actual_frame),
                    "X-Preview-Count": str(cache_info.get("count", 1)),
                    "X-Preview-Info": header_info,
                },
            )

        return app

    @staticmethod
    def _js_bridge() -> str:
        return """
        (() => {
          if (window.__crossviewWarpBridgeBound) return;
          window.__crossviewWarpBridgeBound = true;

          const FIELD_MAP = {
            azimuth: "#cvw_azimuth input",
            elevation: "#cvw_elevation input",
            distance: "#cvw_distance input",
            hfov: "#cvw_hfov input",
            vertical_shift: "#cvw_vertical_shift input",
            keep_source_aim: "#cvw_keep_source_aim input[type='checkbox']",
            use_keyframes: "#cvw_use_keyframes input[type='checkbox']",
            keyframes: "#cvw_keyframes textarea, #cvw_keyframes input",
            pivot_override: "#cvw_pivot_override input[type='checkbox']",
            pivot_x: "#cvw_pivot_x input",
            pivot_y: "#cvw_pivot_y input",
            pivot_z: "#cvw_pivot_z input",
          };

          function setGradioInput(selector, value) {
            const els = document.querySelectorAll(selector);
            if (!els || !els.length) return;
            for (const el of els) {
              if (el.type === "checkbox") {
                const target = Boolean(value);
                if (el.checked !== target) {
                  el.checked = target;
                  el.dispatchEvent(new Event("change", { bubbles: true }));
                  el.dispatchEvent(new Event("input", { bubbles: true }));
                }
                continue;
              }
              const nextStr = value === null || value === undefined ? "" : String(value);
              if (el.value !== nextStr) {
                const proto = el.tagName === "TEXTAREA" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
                const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
                if (setter) setter.call(el, nextStr);
                else el.value = nextStr;
                el.dispatchEvent(new Event("input", { bubbles: true }));
                el.dispatchEvent(new Event("change", { bubbles: true }));
              }
            }
          }

          let ignoringFromIframe = false;
          window.addEventListener("message", (event) => {
            const d = event?.data;
            if (!d || d.type !== "crossview_warp_params" || !d.params) return;
            ignoringFromIframe = true;
            try {
              for (const [k, sel] of Object.entries(FIELD_MAP)) {
                if (k in d.params) setGradioInput(sel, d.params[k]);
              }
            } finally {
              setTimeout(() => { ignoringFromIframe = false; }, 50);
            }
          });

          window.crossviewSyncIframeFromGradio = function(paramsObj) {
            if (ignoringFromIframe) return;
            const iframe = document.querySelector("#cvw_widget_iframe iframe, iframe#cvw_widget_frame");
            iframe?.contentWindow?.postMessage({ type: "crossview_warp_sync_from_gradio", params: paramsObj }, "*");
          };

          window.crossviewNotifyCacheReady = function(infoJson) {
            const iframe = document.querySelector("#cvw_widget_iframe iframe, iframe#cvw_widget_frame");
            let info = infoJson;
            if (typeof infoJson === "string") {
              try { info = JSON.parse(infoJson); } catch { info = null; }
            }
            iframe?.contentWindow?.postMessage({ type: "crossview_warp_cache_ready", info }, "*");
          };

          const refreshDenoisingPreview = async () => {
            const container = document.querySelector("#cvw_denoising_preview");
            const image = container?.querySelector("img");
            const video = container?.querySelector("video");
            if (!container || !image || !video) return;
            try {
              const widget = document.querySelector("#cvw_widget_frame");
              const endpoint = new URL(widget?.getAttribute("src") || "./crossview_warp_api/", document.baseURI);
              endpoint.pathname = endpoint.pathname.replace(/\/$/, "") + "/denoising-preview";
              endpoint.search = `t=${Date.now()}`;
              const response = await fetch(endpoint, { cache: "no-store" });
              if (response.status === 204) {
                image.style.display = "none";
                video.style.display = "none";
                delete container.dataset.previewVersion;
                return;
              }
              if (!response.ok) return;
              const version = response.headers.get("X-Preview-Version");
              if (version && container.dataset.previewVersion === version) return;
              const blob = await response.blob();
              const target = response.headers.get("content-type")?.startsWith("video/") ? video : image;
              const other = target === video ? image : video;
              const previous = target.dataset.objectUrl;
              const next = URL.createObjectURL(blob);
              target.src = next;
              target.dataset.objectUrl = next;
              target.style.display = "block";
              other.style.display = "none";
              if (version) container.dataset.previewVersion = version;
              if (previous) URL.revokeObjectURL(previous);
            } catch (_) {}
          };
          refreshDenoisingPreview();
          window.setInterval(refreshDenoisingPreview, 900);
        })();
        """

    def _output_root(self) -> Path:
        base = "outputs"
        if hasattr(self, "server_config") and isinstance(self.server_config, dict):
            base = self.server_config.get("save_path", "outputs") or "outputs"
        out_dir = Path(base) / "crossview_warp"
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def _list_ref2va_models(self, api_session) -> tuple[list[tuple[str, str]], str]:
        choices: list[tuple[str, str]] = []
        default_id = ""
        try:
            defs = api_session.list_model_defs()
            for mdef in defs:
                if not is_ref2va_model_def(mdef):
                    continue
                mtype = str(mdef.get("model_type") or mdef.get("architecture") or "")
                label = str(mdef.get("name") or mtype)
                if mtype:
                    choices.append((f"{label} ({mtype})", mtype))
                    if mtype == "minimax_h3_ref2va_pruned":
                        default_id = mtype
                    elif not default_id and "ref2va" in mtype:
                        default_id = mtype
        except Exception:
            pass
        if not choices:
            choices = [
                ("MiniMax H3 Ref2VA Pruned 20B (minimax_h3_ref2va_pruned)", "minimax_h3_ref2va_pruned"),
                ("MiniMax H3 Ref2VA 33B (minimax_h3_ref2va)", "minimax_h3_ref2va"),
            ]
            default_id = "minimax_h3_ref2va_pruned"
        return choices, default_id

    def _collect_params(
        self,
        azimuth: float,
        elevation: float,
        distance: float,
        hfov: float,
        vertical_shift: float,
        depth_ratio: float,
        smooth_depth: bool,
        invert_depth: bool,
        pivot_override: bool,
        pivot_x: float,
        pivot_y: float,
        pivot_z: float,
        keep_source_aim: bool,
        use_keyframes: bool,
        keyframes: str,
        interp_motion: str,
        scale_smooth: int,
        preview_size: int,
    ) -> dict[str, Any]:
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
            "use_keyframes": use_keyframes,
            "keyframes": keyframes,
            "interp_motion": interp_motion,
            "scale_smooth": scale_smooth,
            "preview_size": preview_size,
        })
        with self._params_lock:
            self._current_params = dict(params)
        return params

    def _build_ui(self, api_session):
        ref2va_choices, default_ref2va = self._list_ref2va_models(api_session)
        accel_names = list(REF2VA_ACCELERATORS.keys())
        default_accel = accel_names[0]

        def h3_config_choices(model_type):
            groups = {}
            try:
                model_def = api_session.get_model_def(model_type) or {}
            except Exception:
                model_def = {}
            for key in ("system_configs", "system_configs2", "system_configs3", "configs"):
                group = model_def.get(key)
                if not isinstance(group, dict):
                    continue
                group_id = group.get("_id")
                if group_id not in ("text_encoder", "video_vae", "priority"):
                    continue
                choices = [(str(group.get("_default_label") or "Default"), "")]
                for option_id, option in group.items():
                    if option_id.startswith("_") or not isinstance(option, dict):
                        continue
                    choices.append((str(option.get("name") or option_id), option_id))
                groups[group_id] = choices
            return groups

        def serialize_h3_config(text_encoder, video_vae, priority):
            return ", ".join(
                f"{key}={value}"
                for key, value in (
                    ("text_encoder", text_encoder),
                    ("video_vae", video_vae),
                    ("priority", priority),
                )
                if value
            )

        initial_h3_configs = h3_config_choices(default_ref2va)

        def prepare_geometry(
            state_value,
            source_video,
            depth_backend,
            external_depth_video,
            moge_detail,
            res_preset,
            custom_w,
            custom_h,
            target_seconds,
            resize_mode,
            pivot_mask_img,
            preview_size,
            progress=WangpProgress(),
        ):
            if not source_video:
                raise gr.Error("Upload a source video first.")

            progress(0.02, desc="Probing source video...")
            stats = probe_video_stats(source_video)
            target_w, target_h = resolve_target_dimensions(
                stats["width"], stats["height"], res_preset, int(custom_w), int(custom_h)
            )
            requested_frames = int(round(float(target_seconds) * 24.0))
            target_frames = snap_h3_frame_count(requested_frames, min_frames=56)

            progress(0.08, desc=f"Decoding {target_frames} frames @ {target_w}x{target_h} (24 fps)...")
            rgb = load_video_frames(
                source_video,
                target_w=target_w,
                target_h=target_h,
                target_frames=target_frames,
                target_fps=24.0,
                resize_mode=resize_mode,
            )
            pivot_mask = load_mask_image(pivot_mask_img, target_w, target_h)
            has_audio = video_has_audio(source_video)

            run_dir = self._output_root() / time.strftime("run_%Y%m%d_%H%M%S")
            run_dir.mkdir(parents=True, exist_ok=True)
            source_resized_path = str(run_dir / "source_resized.mp4")
            save_mp4_video(
                rgb,
                source_resized_path,
                fps=24.0,
                audio_source_path=source_video if has_audio else None,
            )

            if any_GPU_process_running(state_value, PLUGIN_ID):
                raise gr.Error("Another GPU process or generation is currently running. Wait or abort it first.")

            def on_geom_progress(done, total, msg):
                frac = 0.15 + 0.80 * (done / max(1, total))
                progress(frac, desc=msg)

            acquire_GPU_ressources(state_value, PLUGIN_ID, PLUGIN_NAME, gr=gr)
            try:
                if hasattr(self, "release_model") and callable(self.release_model):
                    try:
                        self.release_model()
                    except Exception:
                        pass
                geom = estimate_geometry(
                    rgb,
                    backend=depth_backend,
                    moge_detail=int(moge_detail),
                    external_depth_path=external_depth_video,
                    progress_callback=on_geom_progress,
                )
            finally:
                release_GPU_ressources(state_value, PLUGIN_ID)

            progress(0.96, desc="Caching live preview clip...")
            cache_info = self._preview_cache.seed(
                "default",
                rgb,
                metric_z=geom["metric_z"],
                metric_mask=geom["metric_mask"],
                fx_norm=geom["fx_norm"],
                depth_rel=geom["depth_rel"],
                pivot_mask=pivot_mask,
                preview_size=int(preview_size),
                fps=24.0,
            )

            with self._session_lock:
                self._prepared_clip = {
                    "run_dir": run_dir,
                    "rgb": rgb,
                    "width": target_w,
                    "height": target_h,
                    "frame_count": target_frames,
                    "fps": 24.0,
                    "source_video_raw": source_video,
                    "source_resized_path": source_resized_path,
                    "has_audio": has_audio,
                    "geometry": geom,
                    "pivot_mask": pivot_mask,
                    "warp_video_path": None,
                    "orbit_image_path": None,
                }

            fx_note = ""
            if geom.get("fx_norm"):
                import math
                est_hfov = math.degrees(2.0 * math.atan(1.0 / (2.0 * geom["fx_norm"])))
                fx_note = f" | MoGe-2 est. HFOV: {est_hfov:.1f}°"
            status = (
                f"**Ready:** `{target_frames}` frames @ `{target_w}x{target_h}` (24 fps) | "
                f"Backend: `{depth_backend}`{fx_note} | Audio: `{'yes' if has_audio else 'no'}`"
            )
            progress(1.0, desc="Geometry cached — ready to orbit!")
            return status, source_resized_path, json.dumps(cache_info)

        def _render_full_warp(params: dict[str, Any], progress=None) -> tuple[str, str, dict[str, Any]]:
            with self._session_lock:
                clip = self._prepared_clip
            if clip is None:
                raise gr.Error("Prepare Geometry & Load Preview first.")

            geom = clip["geometry"]
            rgb = clip["rgb"]
            B = clip["frame_count"]

            def on_warp_prog(done, total):
                if progress is not None:
                    progress(done / max(1, total), desc=f"Warping frame {done}/{total}...")

            warp_rgb, orbit_img, meta = build_warp(
                rgb,
                metric_z=geom["metric_z"],
                metric_mask=geom["metric_mask"],
                fx_norm=geom["fx_norm"],
                depth_rel=geom["depth_rel"],
                pivot_mask=clip["pivot_mask"],
                params=params,
                progress_callback=on_warp_prog,
                render_orbit=True,
            )

            run_dir = clip["run_dir"]
            stamp = time.strftime("%H%M%S")
            warp_path = str(run_dir / f"warp_{stamp}.mp4")
            save_mp4_video(
                warp_rgb,
                warp_path,
                fps=24.0,
                audio_source_path=clip["source_video_raw"] if clip["has_audio"] else None,
                crf=14,
            )
            orbit_path = str(run_dir / f"orbit_{stamp}.png")
            if orbit_img is not None:
                Image.fromarray(orbit_img).save(orbit_path)

            with self._session_lock:
                if self._prepared_clip is clip:
                    self._prepared_clip["warp_video_path"] = warp_path
                    self._prepared_clip["orbit_image_path"] = orbit_path
                    self._prepared_clip["last_params"] = dict(params)

            return warp_path, orbit_path, meta

        def build_warp_action(
            azimuth, elevation, distance, hfov, vertical_shift,
            depth_ratio, smooth_depth, invert_depth,
            pivot_override, pivot_x, pivot_y, pivot_z, keep_source_aim,
            use_keyframes, keyframes, interp_motion, scale_smooth, preview_size,
            progress=WangpProgress(),
        ):
            params = self._collect_params(
                azimuth, elevation, distance, hfov, vertical_shift,
                depth_ratio, smooth_depth, invert_depth,
                pivot_override, pivot_x, pivot_y, pivot_z, keep_source_aim,
                use_keyframes, keyframes, interp_motion, scale_smooth, preview_size,
            )
            warp_path, orbit_path, meta = _render_full_warp(params, progress=progress)
            note = (
                f"**Warp Built:** `{meta['frame_count']}` frames @ `{meta['width']}x{meta['height']}` | "
                f"HFOV `{meta['hfov_deg']}°` | Pivot `{meta['pivot']}`"
            )
            return warp_path, orbit_path, note

        def generate_crossview(
            model_type,
            prompt,
            reference_images,
            crossview_strength,
            accel_name,
            steps,
            flow_shift,
            sample_solver,
            guidance_scale,
            seed,
            keep_audio,
            two_phase,
            vae_upsampling,
            text_encoder_config,
            video_vae_config,
            denoising_priority_config,
            previous_takes,
            azimuth, elevation, distance, hfov, vertical_shift,
            depth_ratio, smooth_depth, invert_depth,
            pivot_override, pivot_x, pivot_y, pivot_z, keep_source_aim,
            use_keyframes, keyframes, interp_motion, scale_smooth, preview_size,
            progress=WangpProgress(),
        ):
            ok, msg = ensure_aligned_guide_with_ref_video_support()
            if not ok:
                raise gr.Error(f"MiniMax-H3 pipeline bridge failed: {msg}")

            params = self._collect_params(
                azimuth, elevation, distance, hfov, vertical_shift,
                depth_ratio, smooth_depth, invert_depth,
                pivot_override, pivot_x, pivot_y, pivot_z, keep_source_aim,
                use_keyframes, keyframes, interp_motion, scale_smooth, preview_size,
            )
            with self._session_lock:
                clip = self._prepared_clip
            if clip is None:
                raise gr.Error("Upload a video and click 'Prepare Geometry & Load Preview' first.")

            progress(0.05, desc="Rendering full-resolution CrossView warp...")
            warp_path, orbit_path, _meta = _render_full_warp(params, progress=None)

            task_settings = build_ref2va_task_settings(
                model_type=model_type,
                prompt=prompt,
                warp_video_path=warp_path,
                source_video_path=clip["source_resized_path"],
                width=clip["width"],
                height=clip["height"],
                frame_count=clip["frame_count"],
                crossview_strength=float(crossview_strength),
                accelerator_name=accel_name,
                steps=int(steps),
                flow_shift=float(flow_shift),
                sample_solver=sample_solver,
                guidance_scale=float(guidance_scale),
                seed=int(seed),
                keep_source_audio=bool(keep_audio and clip["has_audio"]),
                two_phase_upscale=bool(two_phase),
                vae_upsampling=vae_upsampling or "",
                reference_images=reference_images,
                config=serialize_h3_config(text_encoder_config, video_vae_config, denoising_priority_config),
            )

            class _Callbacks:
                ratio = 0.08

                def on_status(self, status):
                    text = str(status or "").strip()
                    if text:
                        progress(self.ratio, desc=text)

                def on_progress(self, update):
                    self.ratio = max(0.08, min(0.99, float(getattr(update, "progress", 0)) / 100.0))
                    progress(self.ratio, desc=str(getattr(update, "status", "") or "Generating CrossView video..."))

                def on_preview(self, update):
                    image = getattr(update, "image", None)
                    video = getattr(update, "video", None)
                    if image is None and video is None:
                        return
                    from io import BytesIO

                    if video is not None:
                        preview_bytes, media_type = video, "video/mp4"
                    else:
                        buffer = BytesIO()
                        image.convert("RGB").save(buffer, format="JPEG", quality=85)
                        preview_bytes, media_type = buffer.getvalue(), "image/jpeg"
                    with self_plugin._generation_preview_lock:
                        previous = self_plugin._generation_preview
                        version = (previous[2] + 1) if previous else 1
                        self_plugin._generation_preview = (preview_bytes, media_type, version)

            self_plugin = self
            with self._generation_preview_lock:
                self._generation_preview = None
            job = api_session.submit_task(task_settings, callbacks=_Callbacks())
            self._active_job["job"] = job
            try:
                result = job.result()
            finally:
                if self._active_job.get("job") is job:
                    self._active_job["job"] = None

            if result.success and result.generated_files:
                generated_path = str(result.generated_files[0])
                if keep_audio and clip["has_audio"]:
                    try:
                        generated_path = mux_audio_track(generated_path, clip["source_video_raw"])
                    except Exception as exc:
                        raise gr.Error(f"Video generated, but source audio could not be attached: {exc}") from exc
                take_paths = []
                for item in previous_takes or []:
                    take_path = item[0] if isinstance(item, (list, tuple)) else item
                    if isinstance(take_path, str) and take_path not in take_paths and Path(take_path).is_file():
                        take_paths.append(take_path)
                if generated_path not in take_paths:
                    take_paths.append(generated_path)
                return (
                    gr.update(value=take_paths, selected_index=len(take_paths) - 1, visible=True),
                    warp_path,
                    orbit_path,
                )
            if result.cancelled:
                return gr.update(), warp_path, orbit_path
            errors = list(result.errors or [])
            raise gr.Error(str(errors[0] if errors else "Generation finished without returning an output file."))

        def abort_generation():
            job = self._active_job.get("job")
            if job is not None and not job.done:
                job.cancel()
                gr.Info("Abort requested for CrossView generation.")

        def on_accel_change(accel_name):
            cfg = REF2VA_ACCELERATORS.get(accel_name) or {}
            return (
                cfg.get("steps", 8),
                cfg.get("flow_shift", 12.0),
                cfg.get("solver", "euler"),
                cfg.get("guidance_scale", 1.0),
            )

        def on_model_type_change(selected_model):
            choices = h3_config_choices(selected_model)
            return tuple(
                gr.update(
                    choices=choices.get(group_id, [(default_label, "")]),
                    value="",
                    visible=group_id in choices,
                )
                for group_id, default_label in (
                    ("text_encoder", "Default Text Encoder"),
                    ("video_vae", "Auto"),
                    ("priority", "Lower VRAM"),
                )
            )

        def send_to_media_gen_prepare(
            state_value, model_type, prompt, reference_images, crossview_strength, accel_name,
            steps, flow_shift, sample_solver, guidance_scale, seed,
            keep_audio, two_phase, vae_upsampling, text_encoder_config, video_vae_config, denoising_priority_config,
            azimuth, elevation, distance, hfov, vertical_shift,
            depth_ratio, smooth_depth, invert_depth,
            pivot_override, pivot_x, pivot_y, pivot_z, keep_source_aim,
            use_keyframes, keyframes, interp_motion, scale_smooth, preview_size,
        ):
            params = self._collect_params(
                azimuth, elevation, distance, hfov, vertical_shift,
                depth_ratio, smooth_depth, invert_depth,
                pivot_override, pivot_x, pivot_y, pivot_z, keep_source_aim,
                use_keyframes, keyframes, interp_motion, scale_smooth, preview_size,
            )
            with self._session_lock:
                clip = self._prepared_clip
            if clip is None:
                raise gr.Error("Prepare Geometry & Load Preview first.")
            if keep_audio and clip["has_audio"]:
                raise gr.Error(
                    "Keep Source Audio is attached after generation and is available with Generate CrossView Video. "
                    "The Media Generator handoff cannot attach the audio afterward."
                )
            warp_path = clip.get("warp_video_path")
            if not warp_path or clip.get("last_params") != params:
                warp_path, _, _ = _render_full_warp(params, progress=None)

            task_settings = build_ref2va_task_settings(
                model_type=model_type,
                prompt=prompt,
                warp_video_path=warp_path,
                source_video_path=clip["source_resized_path"],
                width=clip["width"],
                height=clip["height"],
                frame_count=clip["frame_count"],
                crossview_strength=float(crossview_strength),
                accelerator_name=accel_name,
                steps=int(steps),
                flow_shift=float(flow_shift),
                sample_solver=sample_solver,
                guidance_scale=float(guidance_scale),
                seed=int(seed),
                keep_source_audio=bool(keep_audio and clip["has_audio"]),
                two_phase_upscale=bool(two_phase),
                vae_upsampling=vae_upsampling or "",
                reference_images=reference_images,
                config=serialize_h3_config(text_encoder_config, video_vae_config, denoising_priority_config),
            )
            self._pending_media_gen_settings = task_settings
            return self.switch_to_model(model_type, True)

        def apply_pending_to_media_gen(state_value):
            pending = getattr(self, "_pending_media_gen_settings", None)
            if pending:
                settings = self.get_current_model_settings(state_value)
                settings.update(pending)
                self._pending_media_gen_settings = None
                gr.Info("Loaded CrossView warp, source video, and optional image references into Media Generator (V+U2).")
            return time.time()

        # --- Layout ---
        numba_note = "numba JIT active (~10x faster)" if HAVE_NUMBA else "pure-NumPy mode (pip install numba for ~10x speedup)"
        with gr.Column(elem_id="crossview_warp_root"):
            gr.Markdown(
                f"### CrossView Warp — MiniMax-H3 Ref2VA Novel View Synthesis\n"
                f"Implements **ComfyUI-CrossViewWarp** for "
                f"[`Cseti/MiniMax-H3_Ref2VA-LoRA-CrossView-Warp_v1`](https://huggingface.co/Cseti/MiniMax-H3_Ref2VA-LoRA-CrossView-Warp_v1) "
                f"&nbsp;·&nbsp; *Warp engine: {numba_note}*"
            )

            with gr.Row(equal_height=False):
                # Left Column: Input + Geometry + Camera Controls
                with gr.Column(scale=5, min_width=360):
                    source_video = gr.Video(label="Source Video (Cam A)", height=280)

                    with gr.Group():
                        with gr.Row():
                            depth_backend = gr.Dropdown(
                                label="Geometry / Depth Backend",
                                choices=DEPTH_BACKENDS,
                                value="moge2",
                            )
                            moge_detail = gr.Slider(
                                label="MoGe-2 Detail",
                                minimum=0,
                                maximum=9,
                                step=1,
                                value=6,
                            )
                        external_depth_video = gr.Video(
                            label="External Depth Video (only if 'External Depth Video' selected)",
                            height=140,
                            visible=False,
                        )
                        with gr.Row():
                            res_preset = gr.Dropdown(
                                label="Target Resolution",
                                choices=RESOLUTION_PRESETS,
                                value=RESOLUTION_PRESETS[0],
                            )
                            resize_mode = gr.Dropdown(
                                label="Fit Mode",
                                choices=[("Center Crop", "crop"), ("Stretch Resize", "resize")],
                                value="crop",
                            )
                        with gr.Row(visible=False) as custom_res_row:
                            custom_w = gr.Number(label="Width (x32)", value=832, precision=0)
                            custom_h = gr.Number(label="Height (x32)", value=480, precision=0)
                        with gr.Row():
                            target_seconds = gr.Slider(
                                label="Clip Duration (s, snapped to 17n+5 @ 24fps)",
                                minimum=2.4,
                                maximum=15.0,
                                step=0.1,
                                value=5.1,
                            )
                            preview_size = gr.Slider(
                                label="Preview Cache Size (px)",
                                minimum=256,
                                maximum=768,
                                step=32,
                                value=512,
                            )
                        prep_btn = gr.Button("1. Prepare Geometry & Load Preview", variant="primary")
                        prep_progress = WangpProgress.component()
                        prep_status = gr.Markdown("Upload a source video and click **Prepare Geometry & Load Preview**.")
                        cache_info_payload = gr.Textbox(visible=False, elem_id="cvw_cache_info_payload")

                    azimuth = gr.Slider(
                        label="Azimuth (°)", minimum=-180.0, maximum=180.0, step=0.5,
                        value=DEFAULT_WARP_PARAMS["azimuth"], visible=False, elem_id="cvw_azimuth",
                    )
                    elevation = gr.Slider(
                        label="Elevation (°)", minimum=-90.0, maximum=90.0, step=0.5,
                        value=DEFAULT_WARP_PARAMS["elevation"], visible=False, elem_id="cvw_elevation",
                    )
                    distance = gr.Slider(
                        label="Distance (1.0 = source)", minimum=0.1, maximum=3.0, step=0.05,
                        value=DEFAULT_WARP_PARAMS["distance"], visible=False, elem_id="cvw_distance",
                    )
                    hfov = gr.Slider(
                        label="HFOV (°; 0 = auto MoGe)", minimum=0.0, maximum=120.0, step=1.0,
                        value=DEFAULT_WARP_PARAMS["hfov"], visible=False, elem_id="cvw_hfov",
                    )
                    vertical_shift = gr.Slider(
                        label="Vertical Shift", minimum=-1.0, maximum=1.0, step=0.02,
                        value=DEFAULT_WARP_PARAMS["vertical_shift"], visible=False, elem_id="cvw_vertical_shift",
                    )
                    keep_source_aim = gr.Checkbox(
                        label="Keep Source Aim (recommended)",
                        value=DEFAULT_WARP_PARAMS["keep_source_aim"], visible=False, elem_id="cvw_keep_source_aim",
                    )

                    pivot_override = gr.Checkbox(
                        label="Pivot Override", value=True, visible=False, elem_id="cvw_pivot_override",
                    )
                    pivot_x = gr.Slider(
                        label="Pivot X", minimum=-100.0, maximum=100.0, step=0.1,
                        value=DEFAULT_WARP_PARAMS["pivot_x"], visible=False, elem_id="cvw_pivot_x",
                    )
                    pivot_y = gr.Slider(
                        label="Pivot Y", minimum=-100.0, maximum=100.0, step=0.1,
                        value=DEFAULT_WARP_PARAMS["pivot_y"], visible=False, elem_id="cvw_pivot_y",
                    )
                    pivot_z = gr.Slider(
                        label="Pivot Z", minimum=0.01, maximum=100.0, step=0.01,
                        value=DEFAULT_WARP_PARAMS["pivot_z"], visible=False, elem_id="cvw_pivot_z",
                    )

                    with gr.Accordion("MoGe Smoothing & Depth Options", open=False):
                        pivot_mask_img = gr.Image(
                            label="Optional Pivot Mask (frame 0 subject mask)",
                            type="filepath",
                            height=130,
                        )
                        with gr.Row():
                            scale_smooth = gr.Slider(
                                label="MoGe Scale Smooth (±N frames, 0=off)",
                                minimum=0, maximum=300, step=1, value=0,
                            )
                            depth_ratio = gr.Slider(
                                label="Relative Depth Ratio",
                                minimum=1.5, maximum=64.0, step=0.5, value=6.0,
                            )
                        with gr.Row():
                            smooth_depth = gr.Checkbox(label="Smooth Depth (Rel)", value=False)
                            invert_depth = gr.Checkbox(label="Invert Depth (Rel)", value=False)

                    with gr.Accordion("Keyframed Camera Path", open=False):
                        with gr.Row():
                            use_keyframes = gr.Checkbox(
                                label="Use Keyframes",
                                value=False,
                                elem_id="cvw_use_keyframes",
                            )
                            interp_motion = gr.Dropdown(
                                label="Path Motion / Interpolation",
                                choices=["linear", "ease_in", "ease_out", "ease_in_out", "smooth"],
                                value="linear",
                            )
                        keyframes = gr.Textbox(
                            label="Keyframes JSON",
                            value="",
                            lines=2,
                            placeholder='[{"f":1,"az":-30,"el":20,"dist":1.0},{"f":124,"az":45,"el":10,"dist":1.0}]',
                            elem_id="cvw_keyframes",
                        )
                    take_gallery = gr.Gallery(
                        label="Output",
                        show_label=True,
                        value=[],
                        preview=True,
                        columns=[3],
                        rows=[1],
                        object_fit="contain",
                        height=450,
                        selected_index=0,
                        interactive=False,
                        visible=True,
                    )

                # Right Column: Interactive 3D Orbit + Live Preview + Generation
                with gr.Column(scale=7, min_width=520):
                    gr.HTML(
                        value=(
                            f'<div id="cvw_widget_iframe" style="width:100%;height:650px;border:1px solid #2e3240;'
                            f'border-radius:8px;overflow:hidden;background:#16171d;">'
                            f'<iframe id="cvw_widget_frame" src=".{WEB_PATH}/?embedded=1" '
                            f'style="width:100%;height:100%;border:0;display:block;"></iframe></div>'
                        ),
                        padding=False,
                    )

                    with gr.Row():
                        build_warp_btn = gr.Button("2. Build Full-Res Warp Video", variant="secondary")
                    warp_progress = WangpProgress.component()
                    warp_status = gr.Markdown("")

                    with gr.Accordion("CrossView Warp Conditioning Outputs", open=False):
                        with gr.Row():
                            warp_preview = gr.Video(label="Aligned Guide: Warp (magenta = disocclusion)", height=210)
                            source_preview = gr.Video(label="Reference Video <Video 1>: Resized Source", height=210)
                            orbit_preview = gr.Image(label="Orbit View Diagram", height=210)

                    with gr.Group():
                        gr.Markdown("#### 3. Generate with MiniMax-H3 Ref2VA + CrossView-Warp LoRA")
                        with gr.Row():
                            model_type = gr.Dropdown(
                                label="MiniMax-H3 Ref2VA Model",
                                choices=ref2va_choices,
                                value=default_ref2va,
                            )
                            accel_name = gr.Dropdown(
                                label="Accelerator Profile",
                                choices=accel_names,
                                value=default_accel,
                            )
                        with gr.Row():
                            text_encoder_config = gr.Dropdown(
                                label="Text Encoder",
                                choices=initial_h3_configs.get("text_encoder", [("Default Text Encoder", "")]),
                                value="",
                                visible="text_encoder" in initial_h3_configs,
                            )
                            video_vae_config = gr.Dropdown(
                                label="Video VAE",
                                choices=initial_h3_configs.get("video_vae", [("Auto", "")]),
                                value="",
                                visible="video_vae" in initial_h3_configs,
                            )
                            denoising_priority_config = gr.Dropdown(
                                label="DiT Denoising Priority",
                                choices=initial_h3_configs.get("priority", [("Lower VRAM", "")]),
                                value="",
                                visible="priority" in initial_h3_configs,
                            )
                        prompt = gr.Textbox(
                            label="Prompt (keep 'crossview' trigger word; optionally describe newly revealed areas)",
                            value="crossview.",
                            lines=2,
                        )
                        with gr.Group(elem_id="cvw_reference_images_box"):
                            gr.HTML(
                                """<style>
                                #cvw_reference_images_box {
                                  padding: 10px;
                                  border: 1px solid var(--block-border-color);
                                  border-radius: 10px;
                                  background: linear-gradient(125deg, var(--block-background-fill), var(--background-fill-secondary));
                                }
                                #cvw_reference_images_box #cvw_reference_images_upload,
                                #cvw_reference_images_box #cvw_reference_images_upload .wrap,
                                #cvw_reference_images_box #cvw_reference_images_upload [data-testid="file-upload"] {
                                  background-color: transparent !important;
                                }
                                </style>""",
                                elem_id="cvw_reference_images_styles",
                            )
                            reference_image_gallery = AdvancedMediaGallery(
                                media_mode="image",
                                label="Reference Images (optional)",
                                height=250,
                                columns=3,
                                elem_id="cvw_reference_images_upload",
                                single_image_mode=False,
                            )
                            reference_image_gallery.mount()
                            reference_images = reference_image_gallery.gallery
                            reference_images.object_fit = "contain"
                            gr.Markdown("Use **Add** to upload images, select a thumbnail and click **Remove**, or click **Clear** to remove all. Refer to images in the prompt as `<Picture 1>`, `<Picture 2>`, etc.")
                        with gr.Row():
                            crossview_strength = gr.Slider(
                                label="CrossView LoRA Strength",
                                minimum=0.0, maximum=1.5, step=0.05, value=0.8,
                            )
                            steps = gr.Slider(label="Steps", minimum=1, maximum=50, step=1, value=8)
                            flow_shift = gr.Slider(label="Flow Shift", minimum=1.0, maximum=20.0, step=0.5, value=12.0)
                        with gr.Row():
                            sample_solver = gr.Dropdown(
                                label="Sampler",
                                choices=["euler", "res_multistep", "er_sde", "ralston_2s"],
                                value="euler",
                            )
                            guidance_scale = gr.Slider(label="CFG Scale", minimum=1.0, maximum=10.0, step=0.5, value=1.0)
                            seed = gr.Number(label="Seed (-1 = random)", value=-1, precision=0)
                        with gr.Row():
                            keep_audio = gr.Checkbox(label="Keep Source Audio (added after generation)", value=False)
                            two_phase = gr.Checkbox(label="2-Phase Latent Upscale", value=False)
                            vae_upsampling = gr.Dropdown(
                                label="MiniMax-H3 VAE Upsampler",
                                choices=[("Off", ""), ("X2 Detail (h3_vae*1)", "h3_vae*1"), ("X2 Detail 1.5x", "h3_vae*1.5"), ("X2 Detail 2x", "h3_vae*2")],
                                value="",
                            )
                        with gr.Row():
                            gen_btn = gr.Button("Generate CrossView Video", variant="primary")
                            abort_btn = gr.Button("Abort", variant="stop")
                            send_main_btn = gr.Button("Send to Media Generator Tab")
                        gen_progress = WangpProgress.component()
                        gr.HTML(
                            value=(
                                '<div id="cvw_denoising_preview" style="width:100%;margin-top:8px;'
                                'background:#16171d;border:1px solid #2e3240;border-radius:8px;overflow:hidden;'
                                'text-align:center;">'
                                '<img alt="Live denoising preview" style="display:none;max-width:100%;'
                                'max-height:420px;margin:0 auto;object-fit:contain;">'
                                '<video muted loop autoplay playsinline style="display:none;max-width:100%;'
                                'max-height:420px;margin:0 auto;object-fit:contain;"></video>'
                                '</div>'
                            ),
                            padding=False,
                        )

        # Visibility toggles
        depth_backend.change(
            fn=lambda b: gr.update(visible=(b == "external")),
            inputs=[depth_backend],
            outputs=[external_depth_video],
            queue=False,
        )
        res_preset.change(
            fn=lambda p: gr.update(visible=(p == "Custom")),
            inputs=[res_preset],
            outputs=[custom_res_row],
            queue=False,
        )
        accel_name.change(
            fn=on_accel_change,
            inputs=[accel_name],
            outputs=[steps, flow_shift, sample_solver, guidance_scale],
            queue=False,
        )
        model_type.change(
            fn=on_model_type_change,
            inputs=[model_type],
            outputs=[text_encoder_config, video_vae_config, denoising_priority_config],
            queue=False,
        )

        warp_param_inputs = [
            azimuth, elevation, distance, hfov, vertical_shift,
            depth_ratio, smooth_depth, invert_depth,
            pivot_override, pivot_x, pivot_y, pivot_z, keep_source_aim,
            use_keyframes, keyframes, interp_motion, scale_smooth, preview_size,
        ]

        # Push Gradio slider/control changes into the interactive iframe
        for comp in warp_param_inputs:
            comp.change(
                fn=lambda *vals: None,
                inputs=warp_param_inputs,
                outputs=[],
                queue=False,
                show_progress="hidden",
                js="""
                (az, el, dist, hfov, vs, dr, sm, inv, po, px, py, pz, ksa, uk, kfs, im, ss, ps) => {
                  window.crossviewSyncIframeFromGradio?.({
                    azimuth: az, elevation: el, distance: dist, hfov: hfov, vertical_shift: vs,
                    depth_ratio: dr, smooth_depth: sm, invert_depth: inv,
                    pivot_override: po, pivot_x: px, pivot_y: py, pivot_z: pz, keep_source_aim: ksa,
                    use_keyframes: uk, keyframes: kfs, interp_motion: im, scale_smooth: ss, preview_size: ps
                  });
                }
                """,
            )

        # Prepare Geometry
        WangpProgress.bind(
            prep_btn.click,
            prepare_geometry,
            inputs=[
                self.state, source_video, depth_backend, external_depth_video,
                moge_detail, res_preset, custom_w, custom_h, target_seconds,
                resize_mode, pivot_mask_img, preview_size,
            ],
            outputs=[prep_status, source_preview, cache_info_payload],
            component=prep_progress,
        ).then(
            fn=lambda x: None,
            inputs=[cache_info_payload],
            outputs=[],
            queue=False,
            show_progress="hidden",
            js="(info) => { window.crossviewNotifyCacheReady?.(info); }",
        )

        # Build Full-Res Warp
        WangpProgress.bind(
            build_warp_btn.click,
            build_warp_action,
            inputs=warp_param_inputs,
            outputs=[warp_preview, orbit_preview, warp_status],
            component=warp_progress,
        )

        # Generate CrossView Video
        WangpProgress.bind(
            gen_btn.click,
            generate_crossview,
            inputs=[
                model_type, prompt, reference_images, crossview_strength, accel_name,
                steps, flow_shift, sample_solver, guidance_scale, seed,
                keep_audio, two_phase, vae_upsampling,
                text_encoder_config, video_vae_config, denoising_priority_config, take_gallery,
                *warp_param_inputs,
            ],
            outputs=[take_gallery, warp_preview, orbit_preview],
            component=gen_progress,
        )
        abort_btn.click(fn=abort_generation, queue=False)

        # Send to Media Generator Tab
        send_main_btn.click(
            fn=send_to_media_gen_prepare,
            inputs=[
                self.state, model_type, prompt, reference_images, crossview_strength, accel_name,
                steps, flow_shift, sample_solver, guidance_scale, seed,
                keep_audio, two_phase, vae_upsampling,
                text_encoder_config, video_vae_config, denoising_priority_config,
                *warp_param_inputs,
            ],
            outputs=[self.model_choice_target, self.main_tabs],
            show_progress="hidden",
        ).then(
            fn=apply_pending_to_media_gen,
            inputs=[self.state],
            outputs=[self.refresh_form_trigger],
            show_progress="hidden",
        )
