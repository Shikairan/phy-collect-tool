from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from collect.body_pose import body_pose


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reason: str


def lifted(
    sim,
    body: str,
    finger_body: str,
    z0: float,
    min_dz: float,
    max_xy: float,
) -> Verdict:
    T_b = body_pose(sim, body)
    T_f = body_pose(sim, finger_body)
    z = float(T_b[2, 3])
    dx = float(T_b[0, 3] - T_f[0, 3])
    dy = float(T_b[1, 3] - T_f[1, 3])
    xy = math.hypot(dx, dy)
    need_z = float(z0) + float(min_dz)
    ok = (z >= need_z) and (xy <= float(max_xy))
    if ok:
        return Verdict(True, "ok")
    return Verdict(
        False,
        f"z={z:.4f} need>={need_z:.4f} xy={xy:.4f} max_xy={max_xy:.4f}",
    )


def inside_opening(
    sim,
    body: str,
    container: str,
    half_extents,
    local_offset,
) -> Verdict:
    half_extents = np.asarray(half_extents, dtype=np.float64).reshape(3)
    local_offset = np.asarray(local_offset, dtype=np.float64).reshape(3)
    T_obj = body_pose(sim, body)
    T_box = body_pose(sim, container)
    p_w = T_obj[:3, 3]
    R = T_box[:3, :3]
    p_box = T_box[:3, 3]
    p_local = R.T @ (p_w - p_box) - local_offset
    ok = bool(np.all(np.abs(p_local) <= half_extents + 1e-12))
    if ok:
        return Verdict(True, "ok")
    return Verdict(
        False,
        f"p_local={p_local.tolist()} half_extents={half_extents.tolist()}",
    )