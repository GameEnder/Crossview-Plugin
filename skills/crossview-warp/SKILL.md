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
       "azimuth": -30,
       "elevation": 15,
       "prompt": "crossview.",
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

- **Safe angle zones:**
  - **Green (best quality):** `azimuth` in `[-45, 45]`, `elevation` in `[-20, 30]`.
  - **Yellow (training boundary):** `azimuth` in `[-90, 90]`, `elevation` in `[-35, 45]`.
  - **Avoid near-zero offsets** (total move `< 5°`), where the warp is nearly identical to the source and the LoRA behaves poorly.
- **Zoom / distance:** Zoom in by lowering `distance` below `1.0`; zoom out by raising it above `1.0` (supported range `0.1`–`3.0`). The v1 LoRA follows azimuth/elevation more reliably than large distance changes, so use modest zooms. In a keyframed move, set different `dist` values on keyframes for an animated zoom. The orbit picker zoom controls edit the current frame's distance keyframe, creating one at that frame when needed; use the `KEY` control or pass a keyframe list to set explicit zoom points.
- **Camera controls:** The interactive UI places camera pose and manual pivot controls directly in the 3D Orbit Picker. Azimuth defaults to `0°`; select a non-zero angle for a changed view. The picker also has increment buttons beside camera sliders.
- **Manual pivot:** Set `pivot_override = true` and provide `pivot_x`, `pivot_y`, and `pivot_z` in source-camera depth units. X and Y range from `-100` to `100`; positive X moves right and positive Y moves down. Z ranges from `0.01` to `100`; larger values place the pivot farther away. A supplied `pivot_mask` takes precedence. For animated pivots, put `px`, `py`, and `pz` on keyframes.
- **Prompting:** Keep `crossview` in `prompt` (e.g. `"crossview."`). You may describe what should appear in newly exposed disoccluded regions.
- **Keyframed moves:** Pass `keyframes` as a list of `{"f": frame_1based, "az": deg, "el": deg, "dist": 1.0}` and set `interp_motion` (`"linear"`, `"ease_in_out"`, or `"smooth"` for Catmull-Rom).
- **Geometry backend:** Leave `depth_backend = "moge2"` (default) unless MoGe-2 is unavailable; MoGe-2 matches the LoRA's training warps and estimates `hfov` when `hfov = 0`.
