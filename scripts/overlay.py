from __future__ import annotations

import math
from typing import Iterable

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def world_to_pixel(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    point_world: np.ndarray,
    width: int,
    height: int,
) -> tuple[float, float] | None:
    """Project world point to pixel (u, v). None if behind camera or invalid."""
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cid < 0:
        raise KeyError(cam_name)
    p = np.asarray(point_world, dtype=np.float64).reshape(3)
    cam_pos = np.array(data.cam_xpos[cid], dtype=np.float64)
    R = np.array(data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
    p_cam = R.T @ (p - cam_pos)
    # MuJoCo / OpenGL：相机沿自身 -Z 看向场景，前方点 p_cam[2] < 0。
    depth = -float(p_cam[2])
    if depth <= 1e-6:
        return None
    fovy_deg = float(model.cam_fovy[cid])
    f = (0.5 * height) / math.tan(math.radians(fovy_deg) * 0.5)
    u = width * 0.5 + f * (float(p_cam[0]) / depth)
    v = height * 0.5 - f * (float(p_cam[1]) / depth)
    if not (0 <= u < width and 0 <= v < height):
        return None
    return u, v


def draw_target_overlay(
    rgb: np.ndarray,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    targets: Iterable[tuple[str, np.ndarray]],
    *,
    active_index: int | None = None,
    radius: int = 16,
) -> np.ndarray:
    """Copy rgb uint8 HWC and draw circles + P1/P2/P3 labels at projected targets."""
    h, w = rgb.shape[:2]
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8).copy(), "RGB")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    for i, (label, xyz) in enumerate(targets):
        uv = world_to_pixel(model, data, cam_name, xyz, w, h)
        if uv is None:
            continue
        u, v = uv
        is_active = active_index is not None and i == active_index
        color = (255, 220, 0) if is_active else (255, 255, 255)
        r = radius + (4 if is_active else 0)
        draw.ellipse((u - r, v - r, u + r, v + r), outline=color, width=4 if is_active else 2)
        draw.text((u + r + 2, v - r), label, fill=color, font=font, stroke_width=2, stroke_fill=(0, 0, 0))

    return np.asarray(img, dtype=np.uint8)