---
name: crossview-warp
description: Reshoot or re-angle existing videos and Showrunner shots using CrossViewWarp depth reprojection and MiniMax-H3 Ref2VA CrossView-Warp LoRA.
---

# CrossView Warp for Showrunner & Deepy Agents

Use the `crossview_warp` plugin toolbox (`wangp_plugins`) to re-render an existing video clip or Showrunner shot from a new camera angle or keyframed camera move.

## When to Use

- The user wants a **new camera angle** on an existing take, shot, or video (e.g., 30 degrees left/right, higher/lower angle, orbit move around a subject).
- Showrunner needs a **reverse-angle / alternate-angle coverage shot** that keeps the exact scene, motion, and identity of an existing shot while shifting the camera viewpoint.

## Workflow

1. **Discover options (optional):**
   ```json
   {"plugin": "crossview_warp", "action": "list_options", "arguments": {}}
   ```
2. **Run `reshoot` on the source clip or shot take:**
   ```json
   {
     "plugin": "crossview_warp",
     "action": "reshoot",
     "arguments": {
       "source": "<video path, @alias, or Gallery media id>",
       "reference_images": ["<image path, @alias, or Gallery media id>"],
       "azimuth": -30,
       "elevation": 15,
       "prompt": "crossview. Use the look and environment from <Picture 1>.",
       "lora_strength": 0.8
     }
   }
   ```
3. **Attach the reshot video to a Showrunner shot (if working in Showrunner):**
   Pass the returned `output_file` (or `media_id`) to `showrunner`:
   ```json
   {
     "plugin": "showrunner",
     "action": "record_take",
     "arguments": {
       "production": "<production_id>",
       "shot": "<shot_id>",
       "media": "<output_file from reshoot>",
       "note": "CrossView reshoot (az -30, el +15)"
     }
   }
   ```
   Then inspect the take as usual before judging it with `verdict`.

## Camera & Prompt Guidelines

- **Translate the requested camera move into parameters before calling `reshoot`:** negative `azimuth` moves the camera left around the subject; positive moves it right. Positive `elevation` raises the camera; negative lowers it. `distance < 1.0` moves closer (tighter), while `distance > 1.0` moves farther away (wider). These are camera orbit changes relative to the source, not subject movement. For example, “slightly left and higher” can use `azimuth: -20, elevation: 30`; “right-side reverse angle” can use `azimuth: 40`; “closer, from below” can use `distance: 0.9, elevation: -15`. Combine directions when requested and keep the source action, subject identity, and timing.
- **Choose a real viewpoint change:** `azimuth` defaults to `0°`; do not leave it at zero when the user asks for a changed angle. Avoid total angle offsets below about `5°`, where the warp is nearly identical to the source. If direction or framing is ambiguous, ask for clarification instead of inventing a dramatic move.
- **Safe angle zones:**
  - **Green (best quality):** `azimuth` in `[-45, 45]`, `elevation` in `[-20, 30]`.
  - **Yellow (training boundary):** `azimuth` in `[-90, 90]`, `elevation` in `[-35, 45]`.
  - Treat angles outside the yellow zone as experimental. The LoRA generally follows orbit angle more reliably than large distance changes, so keep zoom adjustments modest.
- **Camera framing controls:** `keep_source_aim: true` preserves source framing while moving the orbit center and is recommended for ordinary re-shoots. `hfov` is horizontal field of view (20°–120°); use `0` for MoGe-2 automatic intrinsics. `vertical_shift` (-1..1) shifts the lens framing and is not a substitute for changing `elevation` when the requested viewpoint is higher or lower.
- **Zoom and animated zoom:** `distance` ranges from `0.1` to `3.0`; `1.0` is the source distance. Use smaller values to move closer and larger values to move farther. For a camera move that changes zoom, give keyframes different `dist` values. The orbit picker’s mouse wheel and `+`/`−` buttons edit zoom at the current playhead and create a keyframe when keyframing is enabled.
- **Keyframed moves:** Pass at least two keyframes to create a camera move. Each keyframe uses a **1-based** frame number and requires numeric `f`, `az`, `el`, and `dist`. Optional fields are `vs`, `px`, `py`, and `pz` for vertical shift and pivot coordinates. Keep frame numbers unique and within the clip. Example: `[ {"f":1,"az":-25,"el":10,"dist":1.0}, {"f":49,"az":25,"el":20,"dist":0.9} ]`. Supported `interp_motion`: `linear`, `ease_in`, `ease_out`, `ease_in_out`, `smooth` (smooth uses Catmull-Rom). This example starts left and transitions right while moving slightly closer; choose frame numbers that fit the source/duration.
- **Manual pivot:** Set `pivot_override: true` to use `pivot_x`, `pivot_y`, and `pivot_z` in source-camera depth units. X/Y range from `-100` to `100` (positive X right, positive Y down); Z ranges from `0.01` to `100` (larger is farther from camera). A supplied `pivot_mask` on frame 0 takes precedence over manual coordinates. Use `px`, `py`, and `pz` keyframe fields to animate the orbit center. Leave the default pivot unless the user asks to change which point the camera orbits.
- **Reference images:** `reshoot` accepts one or more image paths, aliases, or Gallery media IDs. Refer to each in the prompt as `<Picture 1>`, `<Picture 2>`, etc., and state which visual details each reference should inform. Reference images add appearance/scene information; they do not replace the source video’s motion and camera guide.
- **Prompting:** Keep the `crossview` trigger in the prompt. Describe only intended appearance and newly revealed areas; keep the source action, blocking, and identity consistent for a re-shoot. Do not ask the prompt alone to move the camera: encode the requested move in `azimuth`, `elevation`, `distance`, or `keyframes`.

## Plugin Features and Tool Choice

- `list_options` reports the installed Ref2VA models, accelerator presets, depth backends, recommended angle zones, and LoRA URL. Use it when selecting a specific model or accelerator.
- `warp_video` estimates depth and returns the warped guide (`warp_file`), resized source, orbit diagram, dimensions, frame count, and geometry metadata. Use it to inspect geometry without running H3 generation.
- `reshoot` performs geometry estimation, camera warping, and MiniMax-H3 Ref2VA generation. It returns `output_file`, generated files, warp/orbit artifacts, model, resolution, frame count, and metadata. It accepts optional reference images, duration/resolution, pivot, keyframes, model/accelerator, LoRA strength, steps, sampler, flow shift, CFG, seed, source audio, two-phase upscale, and H3 VAE upsampling.
- Supported geometry backends: `moge2` (recommended metric depth), `vitl` and `vitb` (Depth Anything V2 relative depth), and `da3_metric_large` (Depth Anything V3 metric depth). The UI additionally accepts an external depth video. `moge_detail` is 0–9; `scale_smooth` is a temporal smoothing radius; `smooth_depth` and `invert_depth` alter relative depth processing.
- Generation supports MiniMax-H3 Ref2VA checkpoints, accelerator presets from `list_options`, `lora_strength` (0–1.5; 0.8–1.0 recommended), optional `steps`, `flow_shift`, `sample_solver`, `guidance_scale`, `seed`, `keep_audio`, `two_phase_upscale`, and `vae_upsampling` (`""`, `"h3_vae*1"`, `"h3_vae*1.5"`, `"h3_vae*2"`). Use audio attachment only when preserving the original soundtrack is wanted; audio is added after visual generation.
- The UI provides the 3D orbit picker, drag/navigation controls, fine camera slider arrows, pivot sliders and pivot mask, live warp preview and timeline, ISO depth tint, geometry/warp export, reference-image thumbnails/removal, generation progress/denoising preview, and previous-take thumbnails below the output player. These are UI features; agent calls use `warp_video` and `reshoot` arguments above.
- For Showrunner, pass the returned `output_file` to `showrunner` `record_take`, then review the new take. The plugin does not automatically attach a generated clip to a shot. When source audio is remuxed, use `output_file`; a WanGP gallery `media_id` may not be returned for that file.
