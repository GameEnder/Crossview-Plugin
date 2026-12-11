"""CrossView Warp engine for WanGP — pure NumPy/PyTorch port of ComfyUI-CrossViewWarp.

Implements depth-warp conditioning for Cseti/MiniMax-H3_Ref2VA-LoRA-CrossView-Warp_v1:
- Metric geometry (MoGe-2) and relative depth (Depth Anything / external) reprojection
- Z-sorted painter splatting with magenta disocclusion fill (optional numba JIT)
- Static orbit poses and keyframed camera moves (linear / easing / Catmull-Rom spline)
- Live viewfinder preview cache with iso depth-plane tint and pivot projection
- 3D orbit sphere diagram renderer
"""

from __future__ import annotations

import io
import json
import logging
import threading
from collections import OrderedDict
from typing import Any, Callable

import numpy as np
import torch

MAGENTA = np.array([255, 0, 255], dtype=np.uint8)
_PIVOT_BAND = 0.06
_ISO_COLOUR = np.array([80.0, 220.0, 200.0], dtype=np.float32)

DEFAULT_WARP_PARAMS: dict[str, Any] = {
    "azimuth": 0.0,
    "elevation": 20.0,
    "distance": 1.0,
    "hfov": 50.0,
    "vertical_shift": 0.0,
    "depth_ratio": 6.0,
    "smooth_depth": False,
    "invert_depth": False,
    "pivot_override": True,
    "pivot_x": 0.0,
    "pivot_y": 0.0,
    "pivot_z": 1.05,
    "keep_source_aim": True,
    "use_keyframes": False,
    "keyframes": "",
    "interp_motion": "linear",
    "scale_smooth": 0,
    "preview_size": 512,
}

try:
    from numba import njit

    @njit(cache=False)
    def _splat_kernel(tu0, tv0, cols, warp, splat, H, W):
        n = tu0.shape[0]
        for dy in range(-splat, splat + 1):
            for dx in range(-splat, splat + 1):
                for i in range(n):
                    x = tu0[i] + dx
                    y = tv0[i] + dy
                    if 0 <= x < W and 0 <= y < H:
                        warp[y, x, 0] = cols[i, 0]
                        warp[y, x, 1] = cols[i, 1]
                        warp[y, x, 2] = cols[i, 2]

    HAVE_NUMBA = True
except Exception:
    HAVE_NUMBA = False


def dist_scale(d: float) -> float:
    """Map source-distance ratio (0.1..3.0) to orbit-diagram radius multiplier."""
    d = float(d)
    if d <= 1.0:
        return 0.45 + 0.55 * d
    return 1.0 + 0.25 * (d - 1.0)


def _rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _look_at(eye: np.ndarray, target: np.ndarray, world_down: np.ndarray | None = None) -> np.ndarray:
    if world_down is None:
        world_down = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    f = target - eye
    f = f / (np.linalg.norm(f) + 1e-9)
    right = np.cross(world_down, f)
    rn = np.linalg.norm(right)
    if rn < 1e-6:
        right = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), f)
        rn = np.linalg.norm(right)
    right = right / (rn + 1e-9)
    down = np.cross(f, right)
    C = np.eye(4, dtype=np.float64)
    C[:3, 0], C[:3, 1], C[:3, 2], C[:3, 3] = right, down, f, eye
    return C


def _orbit_C_tgt(az_deg: float, el_deg: float, dist: float, pivot: np.ndarray, aim: np.ndarray | None = None) -> np.ndarray:
    """Camera pose orbiting `pivot` at az/el/dist, looking at `aim` (or `pivot`)."""
    R_orbit = _rot_y(np.radians(-az_deg)) @ _rot_x(np.radians(-el_deg))
    eye = pivot + dist * (R_orbit @ (-pivot))
    return _look_at(eye, pivot if aim is None else aim)


def _warp_frame(rgb_ref: np.ndarray, depth_ref: np.ndarray, C_ref: np.ndarray, C_tgt: np.ndarray,
                fx_pix: float, splat: int, cx: float, cy: float) -> np.ndarray:
    """Reproject one RGB+depth frame into target camera pose with magenta disocclusion fill."""
    H, W = depth_ref.shape
    fy_pix = fx_pix
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z = depth_ref
    fin = np.isfinite(z) & (z > 0)
    thr = np.percentile(z[fin], 99.5) if fin.any() else 0.0
    fin = fin & (z < thr)
    Xc = np.stack([(u - W / 2.0) / fx_pix * z, (v - H / 2.0) / fy_pix * z, z], -1).reshape(-1, 3)
    Xw = (C_ref[:3, :3] @ Xc.T).T + C_ref[:3, 3]
    Ci = np.linalg.inv(C_tgt)
    Xd = (Ci[:3, :3] @ Xw.T).T + Ci[:3, 3]
    zt = Xd[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        uf = Xd[:, 0] / zt * fx_pix + cx
        vf = Xd[:, 1] / zt * fy_pix + cy
    ui = np.round(np.nan_to_num(uf, nan=-1e6, posinf=1e6, neginf=-1e6)).astype(int)
    vi = np.round(np.nan_to_num(vf, nan=-1e6, posinf=1e6, neginf=-1e6)).astype(int)
    val = fin.ravel() & (zt > 0)
    order = np.argsort(-zt)
    sel = order[val[order]]
    tu0 = ui[sel]
    tv0 = vi[sel]
    cols = np.ascontiguousarray(rgb_ref.reshape(-1, 3)[sel])
    warp = np.tile(MAGENTA, (H, W, 1))
    done = False
    if HAVE_NUMBA:
        try:
            _splat_kernel(tu0.astype(np.int64), tv0.astype(np.int64), cols, warp, int(splat), H, W)
            done = True
        except Exception:
            done = False
    if not done:
        flat = warp.reshape(-1, 3)
        for dy in range(-splat, splat + 1):
            for dx in range(-splat, splat + 1):
                tu = tu0 + dx
                tv = tv0 + dy
                ok = (tu >= 0) & (tu < W) & (tv >= 0) & (tv < H)
                flat[tv[ok] * W + tu[ok]] = cols[ok]
    return warp.astype(np.uint8)


def _depth_to_z(depth_bhw: np.ndarray, invert: bool, ratio: float = 6.0) -> np.ndarray:
    """Normalize a relative depth stack globally into bounded z (near small, far large)."""
    d = depth_bhw.astype(np.float64)
    if invert:
        d = -d
    lo, hi = float(np.percentile(d, 1)), float(np.percentile(d, 99))
    dn = np.clip((d - lo) / (hi - lo + 1e-9), 0.0, 1.0)
    r = max(float(ratio), 1.01)
    return 1.0 / (1.0 / r + (1.0 - 1.0 / r) * dn)


def _z_from(d32: np.ndarray, invert: bool, ratio: float, lo: float, hi: float) -> np.ndarray:
    d = d32.astype(np.float64)
    if invert:
        d = -d
    dn = np.clip((d - lo) / (hi - lo + 1e-9), 0.0, 1.0)
    r = max(float(ratio), 1.01)
    return 1.0 / (1.0 / r + (1.0 - 1.0 / r) * dn)


def _lohi(d32: np.ndarray, invert: bool) -> tuple[float, float]:
    d = d32.astype(np.float64)
    if invert:
        d = -d
    return float(np.percentile(d, 1)), float(np.percentile(d, 99))


def _smooth_depth_inplace(d32: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    import cv2

    for i in range(d32.shape[0]):
        x = cv2.medianBlur(d32[i].astype(np.float32), 3)
        try:
            x = cv2.ximgproc.guidedFilter(rgb[i], x, radius=8, eps=1e-3)
        except Exception:
            x = cv2.bilateralFilter(x, 9, 0.1, 9.0)
        d32[i] = x
    return d32


# --- Keyframe interpolation ---

def wrap_deg(a: float) -> float:
    return ((a + 180.0) % 360.0) - 180.0


def _ease(t: float, mode: str) -> float:
    if mode == "ease_in_out":
        return float(0.5 - 0.5 * np.cos(np.pi * t))
    if mode == "ease_in":
        return float(t * t)
    if mode == "ease_out":
        return float(1.0 - (1.0 - t) * (1.0 - t))
    return float(t)


def unwrap_seq(degs: list[float]) -> list[float]:
    out = [float(degs[0])]
    for d in degs[1:]:
        out.append(out[-1] + wrap_deg(float(d) - out[-1]))
    return out


def _catmull(p0: float, p1: float, p2: float, p3: float, u: float) -> float:
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u * u
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u * u * u
    )


def _seg_value(vals: list[float], seg: int, u: float, smooth: bool) -> float:
    p1, p2 = vals[seg], vals[seg + 1]
    if not smooth or len(vals) < 3:
        return p1 + (p2 - p1) * u
    p0 = vals[seg - 1] if seg > 0 else p1 + (p1 - p2)
    p3 = vals[seg + 2] if seg + 2 < len(vals) else p2 + (p2 - p1)
    return _catmull(p0, p1, p2, p3, u)


def parse_keyframes(raw: Any, frame_count: int, default_vs: float = 0.0,
                    default_pivot: tuple[float, float, float] = (0.0, 0.0, 1.05)) -> list[dict[str, float | int]]:
    if raw is None:
        return []
    if isinstance(raw, list):
        data = raw
    else:
        text = str(raw).strip()
        if not text or text in ("[]", "null"):
            return []
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise ValueError(
                f"CrossViewWarp: 'keyframes' is not valid JSON ({exc}). Expected a list like "
                '[{"f":1,"az":-30,"el":20,"dist":1.0},{"f":49,"az":45,"el":10,"dist":1.2}]'
            ) from None
    if not isinstance(data, list):
        raise ValueError("CrossViewWarp: 'keyframes' must be a JSON list of keyframe objects.")
    out: list[dict[str, float | int]] = []
    for i, kf in enumerate(data):
        if not isinstance(kf, dict):
            raise ValueError(f"CrossViewWarp: keyframe #{i} is not an object.")
        try:
            f = int(round(float(kf["f"])))
            az, el, dist = float(kf["az"]), float(kf["el"]), float(kf["dist"])
            vs = float(kf.get("vs", default_vs))
            px = float(kf.get("px", default_pivot[0]))
            py = float(kf.get("py", default_pivot[1]))
            pz = float(kf.get("pz", default_pivot[2]))
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"CrossViewWarp: keyframe #{i} needs numeric 'f', 'az', 'el', and 'dist'.") from None
        if f < 1:
            raise ValueError(f"CrossViewWarp: keyframe #{i} sits at frame {f} — frame numbers start at 1.")
        if f > frame_count:
            raise ValueError(
                f"CrossViewWarp: keyframe #{i} sits at frame {f}, but this clip only has {frame_count} frames."
            )
        out.append({"f": f, "az": az, "el": el, "dist": dist, "vs": vs, "px": px, "py": py, "pz": pz})
    out.sort(key=lambda item: item["f"])
    frames_seen = [item["f"] for item in out]
    if len(set(frames_seen)) != len(frames_seen):
        raise ValueError("CrossViewWarp: two keyframes share the same frame number.")
    return out


def prepare_path(kfs: list[dict[str, float | int]]) -> dict[str, list[float | int]]:
    out: dict[str, list[float | int]] = {
        "f": [int(k["f"]) for k in kfs],
        "az": unwrap_seq([float(k["az"]) for k in kfs]),
    }
    for key in ("el", "dist", "vs", "px", "py", "pz"):
        out[key] = [float(k[key]) for k in kfs]
    return out


def sample_path(path: dict[str, list[float | int]], frame: int, easing: str, smooth: bool) -> dict[str, float]:
    fs = path["f"]
    keys = ("az", "el", "dist", "vs", "px", "py", "pz")
    if frame <= fs[0]:
        return {k: float(path[k][0]) for k in keys}
    if frame >= fs[-1]:
        return {k: float(path[k][-1]) for k in keys}
    seg = 0
    for i in range(len(fs) - 1):
        if fs[i] <= frame <= fs[i + 1]:
            seg = i
            break
    u = _ease((frame - fs[seg]) / float(fs[seg + 1] - fs[seg]), easing)
    return {
        "az": wrap_deg(_seg_value(path["az"], seg, u, smooth)),
        "el": float(np.clip(_seg_value(path["el"], seg, u, smooth), -90.0, 90.0)),
        "dist": float(np.clip(_seg_value(path["dist"], seg, u, smooth), 0.1, 3.0)),
        "vs": float(np.clip(_seg_value(path["vs"], seg, u, smooth), -1.0, 1.0)),
        "px": float(_seg_value(path["px"], seg, u, smooth)),
        "py": float(_seg_value(path["py"], seg, u, smooth)),
        "pz": float(max(_seg_value(path["pz"], seg, u, smooth), 0.01)),
    }


def orbit_view_image(azimuth: float, elevation: float, distance: float, size: int = 512,
                     kfs: list[dict[str, float | int]] | None = None, smooth: bool = False) -> np.ndarray:
    """Render the 3D orbit sphere diagram documenting the static pose or keyframed path."""
    from PIL import Image, ImageDraw, ImageFont

    W = H = size
    k = size / 300.0
    S = min(W - 16 * k, H - 12 * k)
    cx, cy = W / 2.0, H / 2.0
    R = (S / 2.0 - 4 * k) * 0.62
    yaw, tilt = 0.24, 0.20

    ZONE_GREEN, ZONE_YELLOW = (45, 30, 20), (90, 45, 35)
    C_GREEN, C_YELLOW = (80, 200, 120), (230, 200, 90)

    def in_ellipse(az, el, zone):
        A, Eup, Edn = zone
        an = az / A
        en = el / Eup if el >= 0 else el / Edn
        return an * an + en * en <= 1.0

    def zone_color(az, el):
        if in_ellipse(az, el, ZONE_GREEN):
            return C_GREEN
        if in_ellipse(az, el, ZONE_YELLOW):
            return C_YELLOW
        return None

    def rot(p):
        x, y, z = p
        cyw, syw = np.cos(yaw), np.sin(yaw)
        ct, st = np.cos(tilt), np.sin(tilt)
        xr = x * cyw + y * syw
        yr = -x * syw + y * cyw
        yv = yr * ct - z * st
        zv = yr * st + z * ct
        return xr, yv, zv

    def pt(a_deg, e_deg):
        a, e = np.radians(a_deg), np.radians(e_deg)
        xr, yv, zv = rot((np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e)))
        return cx + R * xr, cy - R * zv, yv

    img = Image.new("RGBA", (W, H), (27, 27, 31, 255))

    def layer():
        return Image.new("RGBA", (W, H), (0, 0, 0, 0))

    lay = layer()
    d = ImageDraw.Draw(lay)
    d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=(70, 74, 86, 64))
    img = Image.alpha_composite(img, lay)

    lay = layer()
    d = ImageDraw.Draw(lay)
    STEP = 15
    for a0 in range(-90, 90, STEP):
        for e0 in range(-45, 45, STEP):
            col = zone_color(a0 + STEP / 2, e0 + STEP / 2)
            if col is None:
                continue
            quad, dep = [], 0.0
            for aa, ee in ((a0, e0), (a0 + STEP, e0), (a0 + STEP, e0 + STEP), (a0, e0 + STEP)):
                x, y, f = pt(aa, ee)
                quad.append((x, y))
                dep = f
            if dep >= 0:
                continue
            d.polygon(quad, fill=col + (33,))
    img = Image.alpha_composite(img, lay)

    d = ImageDraw.Draw(img)
    lw = max(1, round(1.5 * k))
    for ring in ([(a, 0) for a in range(-180, 181, 8)], [(0, e) for e in range(-90, 91, 8)]):
        for (a1, e1), (a2, e2) in zip(ring[:-1], ring[1:]):
            x1, y1, f1 = pt(a1, e1)
            x2, y2, f2 = pt(a2, e2)
            col = (200, 204, 216, 128) if (f1 < 0 and f2 < 0) else (120, 124, 138, 38)
            d.line([x1, y1, x2, y2], fill=col, width=lw)
    d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=(190, 190, 205, 140), width=lw)

    d.line([cx, cy + 12 * k, cx, cy - 2 * k], fill=(216, 216, 224, 255), width=max(2, round(4 * k)))
    r5 = 5 * k
    d.ellipse([cx - r5, cy - 8 * k - r5, cx + r5, cy - 8 * k + r5], fill=(216, 216, 224, 255))

    try:
        f_dot = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", round(9 * k))
        f_txt = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", round(11 * k))
    except Exception:
        f_dot = f_txt = ImageFont.load_default()

    SNAPS = [(0, 0, "F"), (-45, 0, "L"), (45, 0, "R"), (-90, 0, ""), (90, 0, ""), (0, 30, "H"), (0, -15, "Lo")]
    for a, e, lab in SNAPS:
        sxp, syp, f = pt(a, e)
        rr = (9 if lab else 6) * k
        al = 255 if f < 0 else 90
        fill = (255, 255, 255, al) if (a == 0 and e == 0) else (58, 65, 80, al)
        d.ellipse([sxp - rr, syp - rr, sxp + rr, syp + rr], fill=fill,
                  outline=(154, 162, 181, al), width=max(1, round(1.5 * k)))
        if lab:
            tcol = (20, 22, 27, al) if (a == 0 and e == 0) else (217, 220, 227, al)
            bb = d.textbbox((0, 0), lab, font=f_dot)
            d.text((sxp - (bb[2] - bb[0]) / 2, syp - (bb[3] - bb[1]) / 2 - bb[1]), lab, fill=tcol, font=f_dot)

    def dashed(x1, y1, x2, y2, col, w):
        seg = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5 + 1e-9
        dash, gap = 4 * k, 4 * k
        t = 0.0
        while t < seg:
            t2 = min(t + dash, seg)
            d.line(
                [x1 + (x2 - x1) * t / seg, y1 + (y2 - y1) * t / seg,
                 x1 + (x2 - x1) * t2 / seg, y1 + (y2 - y1) * t2 / seg],
                fill=col,
                width=w,
            )
            t = t2 + gap

    def dim(col, front):
        if front < 0:
            return col + (255,)
        return tuple(round(c + (b - c) * 0.55) for c, b in zip(col, (27, 27, 31))) + (255,)

    if not kfs:
        for i in range(14):
            x1, y1, _ = pt(azimuth * i / 14.0, elevation * i / 14.0)
            x2, y2, _ = pt(azimuth * (i + 1) / 14.0, elevation * (i + 1) / 14.0)
            d.line([x1, y1, x2, y2], fill=(120, 190, 255, 255), width=max(2, round(2.5 * k)))

        sx, sy, front = pt(azimuth, elevation)
        vx, vy = sx - cx, sy - cy
        L = (vx * vx + vy * vy) ** 0.5 + 1e-9
        dashed(cx, cy, cx + vx / L * 1.32 * L, cy + vy / L * 1.32 * L, (120, 190, 255, 90), max(1, round(k)))
        r3 = 3 * k
        d.ellipse([sx - r3, sy - r3, sx + r3, sy + r3], outline=(255, 255, 255, 153), width=max(1, round(k)))

        distF = dist_scale(distance)
        px = cx + vx * distF
        py = cy + vy * distF
        al = 255 if front < 0 else 115
        for dx, dy in ((-8, -6), (8, -6), (-8, 6), (8, 6)):
            d.line([px, py, cx + dx * k, cy + (dy - 6) * k], fill=(120, 190, 255, al), width=max(1, round(k)))
        d.rounded_rectangle(
            [px - 13 * k, py - 9 * k, px + 13 * k, py + 9 * k],
            radius=4 * k,
            fill=(120, 190, 255, al),
            outline=(255, 255, 255, al),
            width=max(2, round(2 * k)),
        )
        r35 = 3.5 * k
        d.ellipse([px + 5 * k - r35, py - r35, px + 5 * k + r35, py + r35], fill=(32, 36, 44, al))
        label = f"az {azimuth:+.0f}  el {elevation:+.0f}  dist {distance:.2f}x"
    else:
        if len(kfs) >= 2:
            az_un = unwrap_seq([float(kf["az"]) for kf in kfs])
            els = [float(kf["el"]) for kf in kfs]
            SUB = 24
            prev = None
            for seg in range(len(kfs) - 1):
                for s in range(SUB + 1):
                    u = s / SUB
                    a = wrap_deg(_seg_value(az_un, seg, u, smooth))
                    e = _seg_value(els, seg, u, smooth)
                    x1, y1, _ = pt(a, e)
                    if prev is not None:
                        d.line([prev[0], prev[1], x1, y1], fill=(95, 206, 128, 255), width=max(2, round(2.5 * k)))
                    prev = (x1, y1)

        for kf in kfs:
            f_no, kaz, kel, kdist = int(kf["f"]), float(kf["az"]), float(kf["el"]), float(kf["dist"])
            kx, ky, kfront = pt(kaz, kel)
            distFk = dist_scale(kdist)
            kpx, kpy = cx + (kx - cx) * distFk, cy + (ky - cy) * distFk
            dashed(kpx, kpy, kx, ky, dim((95, 206, 128), kfront), max(1, round(k)))
            r3 = 3 * k
            d.ellipse([kx - r3, ky - r3, kx + r3, ky + r3], outline=dim((190, 190, 200), kfront), width=max(1, round(k)))
            rr = 10 * k
            d.ellipse([kpx - rr, kpy - rr, kpx + rr, kpy + rr], fill=dim((95, 206, 128), kfront),
                      outline=dim((255, 255, 255), kfront), width=max(2, round(2 * k)))
            lab = str(f_no)
            bb = d.textbbox((0, 0), lab, font=f_dot)
            d.text((kpx - (bb[2] - bb[0]) / 2, kpy - (bb[3] - bb[1]) / 2 - bb[1]), lab, fill=(14, 20, 16, 255), font=f_dot)
        label = f"{len(kfs)} keyframes  f{kfs[0]['f']}-{kfs[-1]['f']}  {'smooth' if smooth else 'linear'}"

    d.text((8 * k, 6 * k), label, fill=(255, 255, 100, 255), font=f_txt)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def coerce_params(params: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(DEFAULT_WARP_PARAMS)
    if not params:
        return out
    for k, default in DEFAULT_WARP_PARAMS.items():
        if k not in params:
            continue
        v = params[k]
        if isinstance(default, bool):
            out[k] = bool(v) if not isinstance(v, str) else v.strip().lower() in ("1", "true", "yes", "on")
        elif isinstance(default, int):
            try:
                out[k] = int(round(float(v)))
            except (TypeError, ValueError):
                out[k] = default
        elif isinstance(default, float):
            try:
                out[k] = float(v)
            except (TypeError, ValueError):
                out[k] = default
        else:
            out[k] = "" if v is None else str(v)
    return out


def _resolve_fx(W: int, hfov: float, fx_norm: float | None) -> tuple[float, float]:
    if 0.0 < hfov < 20.0:
        raise ValueError(
            f"CrossViewWarp: hfov={hfov:.1f} is too narrow. Use 0 for auto from MoGe-2, or >= 20 degrees."
        )
    if hfov > 0.0:
        fx = W / (2.0 * np.tan(np.radians(hfov) / 2.0))
        return float(fx), float(hfov)
    if fx_norm is not None and fx_norm > 0.0:
        fx = float(fx_norm) * W
    else:
        fx = W / (2.0 * np.tan(np.radians(50.0) / 2.0))
    deg = float(np.degrees(2.0 * np.arctan(W / (2.0 * fx))))
    return float(fx), deg


def _compute_auto_pivot(z0: np.ndarray, fx: float, W: int, H: int,
                        pivot_mask: np.ndarray | None = None) -> np.ndarray:
    cc, cch = W / 2.0, H / 2.0
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    Xw0 = np.stack([(uu - cc) / fx * z0, (vv - cch) / fx * z0, z0], -1)
    if pivot_mask is not None:
        m = pivot_mask > 0.5 if pivot_mask.dtype != bool else pivot_mask
        sel = m & np.isfinite(z0) & (z0 > 0)
        if sel.any():
            return np.median(Xw0[sel], axis=0)
    central = np.zeros_like(z0, dtype=bool)
    central[H // 8: 4 * H // 5, W // 5: 4 * W // 5] = True
    fin = np.isfinite(z0) & (z0 > 0) & central
    if not fin.any():
        fin = np.isfinite(z0) & (z0 > 0)
    if not fin.any():
        return np.array([0.0, 0.0, 1.05], dtype=np.float64)
    fin &= z0 < np.percentile(z0[fin], 95.0)
    if not fin.any():
        fin = np.isfinite(z0) & (z0 > 0)
    return np.median(Xw0[fin], axis=0)


def build_warp(
    rgb: np.ndarray,
    *,
    metric_z: np.ndarray | None = None,
    metric_mask: np.ndarray | None = None,
    fx_norm: float | None = None,
    depth_rel: np.ndarray | None = None,
    depth_lohi: tuple[float, float] | None = None,
    pivot_mask: np.ndarray | None = None,
    params: dict[str, Any] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    abort_check: Callable[[], None] | None = None,
    render_orbit: bool = True,
    capture_meta: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Build the depth-warped video frames and optional orbit-view image.

    Args:
        rgb: [B, H, W, 3] uint8 RGB frames.
        metric_z: Optional [B, H, W] float metric depth in metres (from MoGe-2).
        metric_mask: Optional [B, H, W] bool validity mask for `metric_z`.
        fx_norm: Optional normalized focal length (fx_pix / W) from MoGe-2 intrinsics.
        depth_rel: Optional [B, H, W] float relative depth map in [0, 1].
        depth_lohi: Optional precomputed (p1, p99) tuple for preview parity.
        pivot_mask: Optional [H, W] mask on frame 0 defining the orbit subject.
        params: Camera & warp parameters dict.
    """
    kw = coerce_params(params)
    B, H, W = rgb.shape[:3]
    if metric_z is None and depth_rel is None:
        raise ValueError("CrossViewWarp requires either MoGe metric geometry or a depth map.")

    is_metric = metric_z is not None
    if is_metric:
        z = metric_z.astype(np.float64).copy()
        if metric_mask is not None:
            z = np.where(metric_mask, z, np.nan)
        z = np.where(np.isfinite(z) & (z > 0), z, np.nan)
        scale_smooth = int(kw["scale_smooth"])
        if scale_smooth > 0 and B > 1:
            medians = np.array([np.nanmedian(zi) if np.isfinite(zi).any() else 1.0 for zi in z])
            r = scale_smooth
            target = np.array([np.median(medians[max(0, i - r): i + r + 1]) for i in range(B)])
            z = z * (target / np.maximum(medians, 1e-6))[:, None, None]
    else:
        d32 = depth_rel.astype(np.float32).copy()
        if kw["smooth_depth"]:
            _smooth_depth_inplace(d32, rgb)
        if depth_lohi is not None:
            z = _z_from(d32, kw["invert_depth"], kw["depth_ratio"], depth_lohi[0], depth_lohi[1])
        else:
            z = _depth_to_z(d32, kw["invert_depth"], kw["depth_ratio"])

    fx, hfov_deg = _resolve_fx(W, float(kw["hfov"]), fx_norm)
    cc, cch = W / 2.0, H / 2.0

    auto_pivot = _compute_auto_pivot(z[0], fx, W, H, pivot_mask=pivot_mask)
    if pivot_mask is not None:
        pivot = auto_pivot
    elif kw["pivot_override"]:
        pivot = np.array([kw["pivot_x"], kw["pivot_y"], kw["pivot_z"]], dtype=np.float64)
    else:
        pivot = auto_pivot

    keep_source_aim = bool(kw["keep_source_aim"])

    # Keep the source camera's aim fixed while the orbit center is edited.
    # Deriving this from each manual/keyframed pivot couples its XYZ sliders:
    # moving the pivot also moves the aim point, which can cancel or redirect
    # the intended camera motion. The auto pivot provides the source framing
    # depth independently of the selected orbit center.
    source_aim = np.array([0.0, 0.0, max(float(np.linalg.norm(auto_pivot)), 1e-3)])

    def _aim_of(p: np.ndarray) -> np.ndarray | None:
        return source_aim if keep_source_aim else None

    def _pivot_of(sample: dict[str, float]) -> np.ndarray:
        if not kw["pivot_override"] or pivot_mask is not None:
            return pivot
        return np.array([sample["px"], sample["py"], sample["pz"]], dtype=np.float64)

    C_ref = np.eye(4, dtype=np.float64)
    use_keyframes = bool(kw["use_keyframes"])
    kfs = (
        parse_keyframes(kw["keyframes"], B, kw["vertical_shift"], tuple(float(c) for c in pivot))
        if use_keyframes
        else []
    )
    path = prepare_path(kfs) if kfs else None
    keyframing = bool(len(kfs) >= 2 and B > 1)
    interp_motion = str(kw["interp_motion"] or "linear")
    smooth_path = interp_motion == "smooth"

    if keyframing:
        mid = sample_path(path, (B + 1) // 2, interp_motion, smooth_path)
    elif kfs:
        mid = {
            "az": float(kfs[0]["az"]), "el": float(kfs[0]["el"]), "dist": float(kfs[0]["dist"]),
            "vs": float(kfs[0]["vs"]), "px": float(kfs[0]["px"]), "py": float(kfs[0]["py"]), "pz": float(kfs[0]["pz"]),
        }
    else:
        mid = {
            "az": float(kw["azimuth"]), "el": float(kw["elevation"]), "dist": float(kw["distance"]),
            "vs": float(kw["vertical_shift"]), "px": float(pivot[0]), "py": float(pivot[1]), "pz": float(pivot[2]),
        }

    mid_pivot = _pivot_of(mid)
    C_tgt = _orbit_C_tgt(mid["az"], mid["el"], mid["dist"], mid_pivot, _aim_of(mid_pivot))
    cx_eff = cc
    cy_eff = cch + mid["vs"] * H

    warp_frames = []
    last_C_tgt = C_tgt
    last_pivot = mid_pivot
    for i in range(B):
        if abort_check is not None:
            abort_check()
        if keyframing:
            fr = sample_path(path, i + 1, interp_motion, smooth_path)
            fr_pivot = _pivot_of(fr)
            C_tgt_i = _orbit_C_tgt(fr["az"], fr["el"], fr["dist"], fr_pivot, _aim_of(fr_pivot))
            cy_i = cch + fr["vs"] * H
            last_C_tgt = C_tgt_i
            last_pivot = fr_pivot
        else:
            C_tgt_i = C_tgt
            cy_i = cy_eff
        warp_frames.append(_warp_frame(rgb[i], z[i], C_ref, C_tgt_i, fx, 2, cx_eff, cy_i))
        if progress_callback is not None:
            progress_callback(i + 1, B)

    warp = np.stack(warp_frames, axis=0)
    orbit = (
        orbit_view_image(mid["az"], mid["el"], mid["dist"], kfs=kfs if keyframing else None, smooth=smooth_path)
        if render_orbit
        else None
    )

    if capture_meta is not None:
        Ci = np.linalg.inv(last_C_tgt)
        xd = Ci[:3, :3] @ last_pivot + Ci[:3, 3]
        p_info: dict[str, Any] = {
            "auto": not bool(kw["pivot_override"]) or pivot_mask is not None,
            "xyz": [round(float(v), 4) for v in last_pivot],
        }
        if xd[2] > 1e-6:
            p_info["u"] = float(xd[0] / xd[2] * fx + cx_eff)
            p_info["v"] = float(xd[1] / xd[2] * fx + cy_i)
        capture_meta["pivot_info"] = p_info
        capture_meta["z_used"] = z

    meta = {
        "frame_count": B,
        "width": W,
        "height": H,
        "hfov_deg": round(hfov_deg, 2),
        "fx_pix": round(fx, 2),
        "pivot": [round(float(v), 4) for v in pivot],
        "source": "moge2" if is_metric else "depth",
        "keyframed": keyframing,
    }
    return warp, orbit, meta


def _fit_array(arr: np.ndarray, max_side: int, is_mask: bool = False) -> np.ndarray:
    """Downscale [B, H, W, ...] so max(H, W) <= max_side."""
    H, W = arr.shape[1], arr.shape[2]
    scale = max_side / float(max(H, W))
    if scale >= 1.0:
        return arr
    nh, nw = max(8, int(round(H * scale))), max(8, int(round(W * scale)))
    t = torch.from_numpy(arr)
    if t.ndim == 3:
        t = t.unsqueeze(-1)
    t = t.permute(0, 3, 1, 2).float()
    mode = "nearest" if is_mask else "bilinear"
    kw = {} if is_mask else {"align_corners": False}
    out = torch.nn.functional.interpolate(t, size=(nh, nw), mode=mode, **kw)
    out = out.permute(0, 2, 3, 1).contiguous()
    if arr.ndim == 3:
        out = out.squeeze(-1)
    if arr.dtype == np.uint8:
        return np.clip(out.numpy(), 0, 255).astype(np.uint8)
    if arr.dtype == bool:
        return out.numpy() > 0.5
    return out.numpy().astype(arr.dtype)


def _iso_tint(rgb_i: np.ndarray, zi: np.ndarray | None, pivot_z: float) -> np.ndarray:
    img = rgb_i.copy()
    if zi is None or not np.isfinite(pivot_z) or pivot_z <= 0:
        return img
    m = np.abs(zi - pivot_z) <= _PIVOT_BAND * pivot_z
    if m.any():
        img[m] = (0.45 * _ISO_COLOUR + 0.55 * img[m].astype(np.float32)).astype(np.uint8)
    return img


class PreviewCache:
    """Thread-safe cache of downscaled clip data for fast interactive warp previews."""

    def __init__(self, max_entries: int = 2):
        self._entries: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self._render_lock = threading.Lock()
        self._max_entries = max_entries

    def seed(
        self,
        key: str,
        rgb: np.ndarray,
        *,
        metric_z: np.ndarray | None = None,
        metric_mask: np.ndarray | None = None,
        fx_norm: float | None = None,
        depth_rel: np.ndarray | None = None,
        pivot_mask: np.ndarray | None = None,
        preview_size: int = 512,
        fps: float = 24.0,
    ) -> dict[str, Any]:
        size = max(128, min(768, int(preview_size)))
        rgb_small = _fit_array(rgb, size)
        n, h, w = rgb_small.shape[:3]
        entry: dict[str, Any] = {
            "rgb": rgb_small,
            "n": n,
            "w": w,
            "h": h,
            "full_w": int(rgb.shape[2]),
            "full_h": int(rgb.shape[1]),
            "fps": float(fps),
            "moge_z": None,
            "moge_mask": None,
            "fx_norm": fx_norm,
            "depth": None,
            "lohi": {},
            "pivot_mask": None,
        }
        if pivot_mask is not None:
            pm = _fit_array(pivot_mask[None, ...].astype(np.float32), size, is_mask=True)[0] > 0.5
            entry["pivot_mask"] = pm
        if metric_z is not None:
            entry["moge_z"] = _fit_array(metric_z.astype(np.float32), size)
            if metric_mask is not None:
                entry["moge_mask"] = _fit_array(metric_mask.astype(np.float32), size, is_mask=True) > 0.5
        elif depth_rel is not None:
            d32 = _fit_array(depth_rel.astype(np.float32), size)
            entry["depth"] = d32
            for sm in (False, True):
                try:
                    ds = _smooth_depth_inplace(d32.copy(), rgb_small) if sm else d32
                except Exception:
                    continue
                for inv in (False, True):
                    entry["lohi"][(sm, inv)] = _lohi(ds, inv)
        else:
            raise ValueError("PreviewCache.seed requires metric_z or depth_rel.")

        mb = round(
            (
                rgb_small.nbytes
                + (entry["moge_z"].nbytes if entry["moge_z"] is not None else 0)
                + (entry["depth"].nbytes if entry["depth"] is not None else 0)
            ) / 1e6,
            2,
        )
        entry["mb"] = mb
        with self._lock:
            self._entries[key] = entry
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
        return {
            "count": n,
            "w": w,
            "h": h,
            "full_w": entry["full_w"],
            "full_h": entry["full_h"],
            "fps": entry["fps"],
            "mb": mb,
            "source": "moge2" if entry["moge_z"] is not None else "depth",
            "fx_norm": fx_norm,
        }

    def get_info(self, key: str = "default") -> dict[str, Any] | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            return {
                "count": entry["n"],
                "w": entry["w"],
                "h": entry["h"],
                "full_w": entry["full_w"],
                "full_h": entry["full_h"],
                "fps": entry["fps"],
                "mb": entry["mb"],
                "source": "moge2" if entry["moge_z"] is not None else "depth",
                "fx_norm": entry["fx_norm"],
            }

    def render_frame(self, key: str, frame: int, params: dict[str, Any] | None,
                     iso: bool = False) -> tuple[bytes, int, dict[str, Any]]:
        with self._lock:
            entry = self._entries.get(key)
        if entry is None:
            raise KeyError("no_cached_clip")

        kw = coerce_params(params)
        n = entry["n"]
        i = int(np.clip(int(frame) - 1, 0, n - 1))

        kpath = None
        if kw["use_keyframes"]:
            kfs = parse_keyframes(kw["keyframes"], n, kw["vertical_shift"],
                                  (kw["pivot_x"], kw["pivot_y"], kw["pivot_z"]))
            if len(kfs) >= 2:
                path = prepare_path(kfs)
                motion = str(kw["interp_motion"] or "linear")
                smooth_path = motion == "smooth"
                mid = sample_path(path, (n + 1) // 2, motion, smooth_path)
                cur = sample_path(path, i + 1, motion, smooth_path)
                kpath = json.dumps([{"f": 1, **mid}, {"f": 2, **cur}])
                for dst, src in (("azimuth", "az"), ("elevation", "el"), ("distance", "dist"),
                                 ("vertical_shift", "vs"), ("pivot_x", "px"), ("pivot_y", "py"), ("pivot_z", "pz")):
                    kw[dst] = cur[src]
            elif len(kfs) == 1:
                for dst, src in (("azimuth", "az"), ("elevation", "el"), ("distance", "dist"),
                                 ("vertical_shift", "vs"), ("pivot_x", "px"), ("pivot_y", "py"), ("pivot_z", "pz")):
                    kw[dst] = kfs[0][src]

        idx = [0] if (i == 0 and kpath is None) else [0, i]
        rgb_sub = entry["rgb"][idx]
        moge_z_sub = entry["moge_z"][idx] if entry["moge_z"] is not None else None
        moge_mask_sub = entry["moge_mask"][idx] if entry["moge_mask"] is not None else None
        depth_sub = entry["depth"][idx] if entry["depth"] is not None else None
        depth_lohi = entry["lohi"].get((bool(kw["smooth_depth"]), bool(kw["invert_depth"])))

        bkw = dict(kw)
        bkw["scale_smooth"] = 0  # preview renders 1-2 frames
        if kpath is not None:
            bkw.update(use_keyframes=True, keyframes=kpath, interp_motion="linear")
        else:
            bkw["use_keyframes"] = False

        cap: dict[str, Any] = {}
        with self._render_lock:
            if iso:
                cap0: dict[str, Any] = {}
                build_warp(
                    rgb_sub,
                    metric_z=moge_z_sub,
                    metric_mask=moge_mask_sub,
                    fx_norm=entry["fx_norm"],
                    depth_rel=depth_sub,
                    depth_lohi=depth_lohi,
                    pivot_mask=entry["pivot_mask"],
                    params=bkw,
                    render_orbit=False,
                    capture_meta=cap0,
                )
                z_used = cap0.get("z_used")
                pz = float(cap0.get("pivot_info", {}).get("xyz", [0, 0, kw["pivot_z"]])[2])
                if z_used is not None:
                    tinted = rgb_sub.copy()
                    for k in range(tinted.shape[0]):
                        tinted[k] = _iso_tint(tinted[k], z_used[k], pz)
                    rgb_sub = tinted
                # On metric/z_used path, pass z_used directly to avoid re-smoothing tinted rgb
                if z_used is not None and moge_z_sub is None:
                    moge_z_sub = z_used
                    depth_sub = None
            warp_sub, _, meta = build_warp(
                rgb_sub,
                metric_z=moge_z_sub,
                metric_mask=moge_mask_sub,
                fx_norm=entry["fx_norm"],
                depth_rel=depth_sub,
                depth_lohi=depth_lohi,
                pivot_mask=entry["pivot_mask"],
                params=bkw,
                render_orbit=False,
                capture_meta=cap,
            )

        arr = warp_sub[-1]
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=88)
        info = cap.get("pivot_info", {})
        info["pose"] = {
            "az": kw["azimuth"],
            "el": kw["elevation"],
            "dist": kw["distance"],
            "vs": kw["vertical_shift"],
            "px": kw["pivot_x"],
            "py": kw["pivot_y"],
            "pz": kw["pivot_z"],
        }
        info["iso"] = bool(iso)
        info["hfov_deg"] = meta["hfov_deg"]
        info["w"] = entry["w"]
        info["h"] = entry["h"]
        return buf.getvalue(), i + 1, info
