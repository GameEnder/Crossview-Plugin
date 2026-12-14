# CrossView Warp for WanGP

CrossView Warp is a [WanGP](https://github.com/deepbeepmeep/WanGP) plugin for generating a new camera viewpoint from a source video. It estimates scene depth, creates a warped guide video, and can send that guide and the source video to MiniMax-H3 Ref2VA with the [CrossView-Warp LoRA](https://huggingface.co/Cseti/MiniMax-H3_Ref2VA-LoRA-CrossView-Warp_v1).

The warp workflow is based on [ComfyUI-CrossViewWarp](https://github.com/cseti007/ComfyUI-CrossViewWarp). The plugin adds an interactive orbit picker, live preview, keyframed camera moves, and one-click generation.

## Features

- Estimate geometry with MoGe-2, Depth Anything V2 or V3, or an uploaded depth video.
- Preview camera orbits interactively and inspect warped frames.
- Set camera moves with keyframes and choose linear, eased, or smooth interpolation.
- Generate with MiniMax-H3 Ref2VA and the CrossView-Warp LoRA.
- Optionally attach the source soundtrack to the generated video.
- Use the `crossview_warp` agent toolbox to export geometry or run a full reshoot.

## Requirements

- WanGP with the CrossView Warp plugin enabled.
- A MiniMax-H3 Ref2VA checkpoint for generation. FL2VA checkpoints are not supported for this workflow.
- `ffmpeg` on `PATH` to attach source audio to generated videos.

The plugin uses WanGP's installed geometry models and dependencies. MoGe-2 weights may need to be downloaded through WanGP before first use.

## Installation

### Install through WanGP

1. Open **Apps & PlugIn Manager**.
2. Choose **Install from URL** and enter this repository's GitHub URL.
3. Install and enable **CrossView Warp**, then restart WanGP.


## Quick start

1. Open the **CrossView Warp** tab and upload a source video.
2. Choose a depth backend, output size, and clip duration.
3. Click **Prepare Geometry & Load Preview** and wait for geometry estimation to finish.
4. Adjust the camera with the orbit picker or by dragging on the live preview. Scrub the timeline to inspect frames.
5. Optionally add keyframes for a camera move.
6. Click **Build Full-Res Warp Video** to export the guide, or choose a Ref2VA checkpoint and click **Generate CrossView Video**.

## Camera controls

- Adjust **Azimuth**, **Elevation**, **Distance**, **HFOV**, and **Vertical Shift** with the controls directly beneath the 3D Orbit Picker. Toggle **Keep Source Aim** there to preserve the source framing.
- Drag the orbit sphere to set azimuth and elevation. Drag its background to rotate the sphere view.
- Use the directional buttons at the lower-left of the orbit picker to nudge the camera by 5° per click. With keyframes enabled, they edit the current frame and add a keyframe there if needed.
- Use the **+** and **−** buttons in the orbit picker, or the mouse wheel, to move the camera closer or farther away. With keyframes enabled, zoom changes the distance at the current frame and creates a keyframe there if needed.
- Drag the live preview to orbit; use the mouse wheel to adjust distance.
- Scrub or play the timeline to inspect the warp across the clip.
- Click **KEY** to add or remove a keyframe at the current frame. Right-click a keyframe marker to remove it.
- Toggle **iso** to tint the depth plane at the orbit pivot.
- The green orbit zone is approximately ±45° azimuth and +30°/−20° elevation. The yellow zone extends to approximately ±90° azimuth and +45°/−35° elevation.

## Generation settings

- Include the trigger word `crossview` in the prompt. Describe what should appear in areas revealed by the new viewpoint.
- A LoRA strength of `0.8`–`1.0` is a useful starting range.
- Keep **Keep Source Aim** enabled to preserve the source framing while orbiting around the pivot.
- Use the **Manual Pivot** sliders beneath the 3D Orbit Picker to adjust the orbit center while watching the preview. Enable **Override** to use them; X positive moves right, Y positive moves down, and larger Z moves the pivot farther away. A Pivot Mask takes precedence over these coordinates.
- **Keep Source Audio** attaches the original soundtrack after generation. Audio does not condition generation or synchronize generated speech.
- The optional MiniMax-H3 VAE upsampler offers X2 detail at 1x, 1.5x, or 2x scale.
- Add optional **Reference Images** in the generation panel to guide appearance, props, or scene details. Refer to them in the prompt as `<Picture 1>`, `<Picture 2>`, and so on.

## Showrunner support

CrossView Warp registers the `crossview_warp` toolbox with WanGP. From Showrunner, use `reshoot` with a source video, Gallery media ID, or existing shot take. The tool returns an `output_file` that can be attached to a shot with Showrunner's `record_take` action.

Example reshoot request:

```json
{
  "plugin": "crossview_warp",
  "action": "reshoot",
  "arguments": {
    "source": "<source video or shot take>",
    "azimuth": -30,
    "elevation": 15,
    "reference_images": ["<image path or Gallery media id>"],
    "prompt": "crossview. Use the environment from <Picture 1>.",
    "lora_strength": 0.8
  }
}
```

Then attach the returned `output_file` to the target shot:

```json
{
  "plugin": "showrunner",
  "action": "record_take",
  "arguments": {
    "production": "<production_id>",
    "shot": "<shot_id>",
    "media": "<output_file from reshoot>",
    "note": "CrossView reshoot"
  }
}
```

Review the new take in Showrunner before using it. `reshoot` can also take optional keyframes, a depth backend, duration, and generation settings. Use `list_options` to see which Ref2VA checkpoints and accelerators are available. When source audio is attached after generation, use `output_file`; the original WanGP `media_id` is not returned for that remuxed file.

## Agent toolbox

When enabled, the plugin registers `crossview_warp` for WanGP's supported agent clients:

- `list_options` lists available Ref2VA models, accelerators, and depth backends.
- `warp_video` estimates geometry and exports a warped guide video and orbit diagram.
- `reshoot` runs geometry estimation, warping, and MiniMax-H3 Ref2VA generation.

## Performance

Warping works with NumPy alone. Installing `numba` in WanGP's Python environment can speed up pixel splatting. It is optional and intentionally omitted from `requirements.txt` to avoid changing WanGP's NumPy version:

```bash
pip install numba
```
