from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from collect.arm_ik import IkFailed
import mujoco

from collect.body_pose import body_id, body_pose
from collect.execute import Executor
from collect.judge import lifted
from collect.pose_path import LinearPosePath
from collect.record import EpisodeBuffer
from collect.round_env import RoundEnv
from collect.trajectory import Keypoint, compute

CHAIN_ARM = {
    "left_arm_dex1": "left",
    "right_arm_dex1": "right",
}

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent


def load_cfg(path: Path | None = None) -> dict:
    path = Path(path) if path is not None else HERE / "pack_spot.yaml"
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"expected mapping in {path}")
    return data


def unit(v: np.ndarray) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        raise ValueError("zero vector")
    return a / n


def make_T(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(p, dtype=np.float64).reshape(3)
    return T


def invert_T(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    R = T[:3, :3]
    p = T[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -R.T @ p
    return inv


def rot2(v: np.ndarray, rad: float) -> np.ndarray:
    c = float(np.cos(rad))
    s = float(np.sin(rad))
    x, y = float(v[0]), float(v[1])
    return np.array([c * x - s * y, s * x + c * y], dtype=np.float64)


def signed_angle_xy(a: np.ndarray, b: np.ndarray) -> float:
    a = unit(np.asarray(a, dtype=np.float64)[:2])
    b = unit(np.asarray(b, dtype=np.float64)[:2])
    return float(np.arctan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]))


def xy_unit(v: np.ndarray) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64).reshape(-1)[:2]
    n = float(np.linalg.norm(a))
    if n < 1e-9:
        raise ValueError("xy near zero")
    return a / n


def mug_tilt_deg(R: np.ndarray, up_local: np.ndarray) -> float:
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    up_w = R @ np.asarray(up_local, dtype=np.float64).reshape(3)
    c = float(np.clip(np.dot(up_w, np.array([0.0, 0.0, 1.0])), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def snap_out_of_sector(
    approach_xy: np.ndarray,
    handle_xy: np.ndarray,
    sector_rad: float,
) -> np.ndarray:
    a = xy_unit(approach_xy)
    h = xy_unit(handle_xy)
    ang = signed_angle_xy(h, a)
    if abs(ang) + 1e-12 < sector_rad:
        return unit(rot2(h, sector_rad if ang >= 0.0 else -sector_rad))
    return a


def sector_boundaries(handle_xy: np.ndarray, sector_rad: float) -> tuple[np.ndarray, np.ndarray]:
    h = xy_unit(handle_xy)
    return unit(rot2(h, sector_rad)), unit(rot2(h, -sector_rad))


def farther_boundary(direction: np.ndarray, b_plus: np.ndarray, b_minus: np.ndarray) -> np.ndarray:
    d = xy_unit(direction)
    a_plus = abs(signed_angle_xy(d, b_plus))
    a_minus = abs(signed_angle_xy(d, b_minus))
    return b_minus.copy() if a_minus >= a_plus else b_plus.copy()


def opposite_handle_direction(handle_world: np.ndarray) -> np.ndarray:
    h = np.asarray(handle_world, dtype=np.float64).reshape(-1)
    try:
        return -xy_unit(h[:2])
    except ValueError:
        return np.array([0.0, 1.0], dtype=np.float64)


def near_rim_direction(
    mug_xy: np.ndarray,
    pelvis_xy: np.ndarray,
    handle_world: np.ndarray,
    sector_deg: float,
) -> np.ndarray:
    toward = xy_unit(np.asarray(pelvis_xy, dtype=np.float64) - np.asarray(mug_xy, dtype=np.float64))
    try:
        handle_xy = xy_unit(np.asarray(handle_world, dtype=np.float64)[:2])
    except ValueError:
        handle_xy = np.array([0.0, -1.0], dtype=np.float64)
    return snap_out_of_sector(toward, handle_xy, float(np.radians(sector_deg)))


def approach_candidates(
    mug_xy: np.ndarray,
    pelvis_xy: np.ndarray,
    handle_world: np.ndarray,
    sector_deg: float,
) -> list[np.ndarray]:
    sector_rad = float(np.radians(sector_deg))
    toward = xy_unit(np.asarray(pelvis_xy, dtype=np.float64) - np.asarray(mug_xy, dtype=np.float64))
    try:
        handle_xy = xy_unit(np.asarray(handle_world, dtype=np.float64)[:2])
    except ValueError:
        handle_xy = np.array([0.0, -1.0], dtype=np.float64)
    dir1 = snap_out_of_sector(toward, handle_xy, sector_rad)
    b_plus, b_minus = sector_boundaries(handle_xy, sector_rad)
    dir2 = farther_boundary(dir1, b_plus, b_minus)
    dir3 = snap_out_of_sector(-dir1, handle_xy, sector_rad)
    out: list[np.ndarray] = []
    for d in (dir1, dir2, dir3):
        d = unit(d)
        if any(float(np.linalg.norm(d - p)) < 1e-6 for p in out):
            continue
        out.append(d)
    return out


def topdown_rotation(radial_xy: np.ndarray) -> np.ndarray:
    radial = xy_unit(radial_xy)
    tool_x = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    tool_y = np.array([radial[0], radial[1], 0.0], dtype=np.float64)
    tool_z = unit(np.cross(tool_x, tool_y))
    tool_y = unit(np.cross(tool_z, tool_x))
    return np.column_stack([tool_x, tool_y, tool_z])


def side_grasp_rotation(
    arm: str,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
) -> np.ndarray:
    pitch = float(np.radians(pitch_deg))
    yaw = float(np.radians(yaw_deg))
    if arm == "right":
        xy = np.array([-np.cos(yaw), -np.sin(yaw), 0.0], dtype=np.float64)
    elif arm == "left":
        xy = np.array([np.cos(yaw), -np.sin(yaw), 0.0], dtype=np.float64)
    else:
        raise ValueError(arm)
    tool_x = unit(
        np.array(
            [xy[0] * np.cos(pitch), xy[1] * np.cos(pitch), -np.sin(pitch)],
            dtype=np.float64,
        )
    )
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    tool_y = np.cross(world_up, tool_x)
    if float(np.linalg.norm(tool_y)) < 1e-8:
        tool_y = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float64), tool_x)
    tool_y = unit(tool_y)
    tool_z = unit(np.cross(tool_x, tool_y))
    tool_x = unit(np.cross(tool_y, tool_z))
    return np.column_stack([tool_x, tool_y, tool_z])


def tool_rotation(approach_xy: np.ndarray, tilt_deg: float) -> np.ndarray:
    a = xy_unit(approach_xy)
    tilt = float(np.radians(tilt_deg))
    c = float(np.cos(tilt))
    s = float(np.sin(tilt))
    tool_x = unit(np.array([-a[0] * c, -a[1] * c, -s], dtype=np.float64))
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    tool_y = np.cross(world_up, tool_x)
    if float(np.linalg.norm(tool_y)) < 1e-8:
        tool_y = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float64), tool_x)
    tool_y = unit(tool_y)
    tool_z = unit(np.cross(tool_x, tool_y))
    tool_x = unit(np.cross(tool_y, tool_z))
    return np.column_stack([tool_x, tool_y, tool_z])


def pinch_locals(
    R_mug: np.ndarray,
    approach_xy: np.ndarray,
    radius: float,
    height: float,
    standoff: float,
) -> tuple[np.ndarray, np.ndarray]:
    R = np.asarray(R_mug, dtype=np.float64).reshape(3, 3)
    a_w = np.array([approach_xy[0], approach_xy[1], 0.0], dtype=np.float64)
    a_local = R.T @ a_w
    xy = a_local[:2]
    n = float(np.linalg.norm(xy))
    if n < 1e-8:
        xy = np.array([0.0, 1.0], dtype=np.float64)
    else:
        xy = xy / n
    pinch = np.array([radius * xy[0], radius * xy[1], height], dtype=np.float64)
    outside = np.array(
        [(radius + standoff) * xy[0], (radius + standoff) * xy[1], height],
        dtype=np.float64,
    )
    return pinch, outside


def collision_aabb_center(sim, body: str) -> np.ndarray:
    model = sim.model
    data = sim.data
    root = body_id(model, body)
    bodies = {root}
    for i in range(model.nbody):
        b = i
        while b > 0:
            if b == root:
                bodies.add(i)
                break
            b = int(model.body_parentid[b])
    pts: list[np.ndarray] = []
    box = int(mujoco.mjtGeom.mjGEOM_BOX)
    for i in range(model.ngeom):
        if int(model.geom_bodyid[i]) not in bodies:
            continue
        if int(model.geom_group[i]) == 1:
            continue
        pos = np.array(data.geom_xpos[i], dtype=np.float64)
        if int(model.geom_type[i]) != box:
            pts.append(pos)
            continue
        R = np.array(data.geom_xmat[i], dtype=np.float64).reshape(3, 3)
        s = np.array(model.geom_size[i], dtype=np.float64)
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    pts.append(pos + R @ (s * np.array([sx, sy, sz])))
    if not pts:
        raise RuntimeError(f"no collision geoms on {body}")
    arr = np.stack(pts, axis=0)
    return 0.5 * (arr.min(axis=0) + arr.max(axis=0))


def mug_center_local(sim, T_mug: np.ndarray) -> np.ndarray:
    c_w = collision_aabb_center(sim, "mug")
    T = np.asarray(T_mug, dtype=np.float64).reshape(4, 4)
    return (np.linalg.inv(T) @ np.array([c_w[0], c_w[1], c_w[2], 1.0]))[:3]


# dex1_col 内侧面：q=0 时两指内侧面相距 0.0458 m；q 为每指滑动量。
_PAD_GAP_AT_Q0 = 0.0458
_GRIPPER_Q_SCALE = 0.0087155963
_GRIPPER_Q_BIAS = -0.023


def gripper_motor_for_gap(gap_m: float, g_min: float, g_max: float) -> float:
    q = (float(gap_m) - _PAD_GAP_AT_Q0) / 2.0
    motor = (q - _GRIPPER_Q_BIAS) / _GRIPPER_Q_SCALE
    return float(np.clip(motor, float(g_min), float(g_max)))


def handle_world_dir(R_mug: np.ndarray, handle_local: np.ndarray) -> np.ndarray:
    R = np.asarray(R_mug, dtype=np.float64).reshape(3, 3)
    return R @ np.asarray(handle_local, dtype=np.float64).reshape(3)


def upright_rotation(
    R_mug: np.ndarray,
    handle_local: np.ndarray,
    up_local: np.ndarray,
) -> np.ndarray:
    R = np.asarray(R_mug, dtype=np.float64).reshape(3, 3)
    handle_w = R @ np.asarray(handle_local, dtype=np.float64).reshape(3)
    try:
        handle_xy = xy_unit(handle_w[:2])
    except ValueError:
        x_w = R @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        handle_xy = xy_unit(x_w[:2])
    col2 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    minus_y = np.array([handle_xy[0], handle_xy[1], 0.0], dtype=np.float64)
    col1 = -minus_y
    col0 = np.cross(col1, col2)
    col0 = unit(col0)
    col1 = unit(np.cross(col2, col0))
    del up_local
    return np.column_stack([col0, col1, col2])


def sample_height(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.uniform(float(lo), float(hi)))


def success_ok(
    mug_p: np.ndarray,
    mug_R: np.ndarray,
    spot_xy: np.ndarray,
    *,
    table_z: float,
    xy_tol: float,
    tilt_max_deg: float,
    z_tol: float,
    up_local: np.ndarray,
) -> bool:
    p = np.asarray(mug_p, dtype=np.float64).reshape(3)
    spot = np.asarray(spot_xy, dtype=np.float64).reshape(2)
    if float(np.linalg.norm(p[:2] - spot)) > float(xy_tol):
        return False
    if mug_tilt_deg(mug_R, up_local) > float(tilt_max_deg):
        return False
    if abs(float(p[2]) - float(table_z)) > float(z_tol):
        return False
    return True


def arm_indices(arm: str) -> np.ndarray:
    if arm == "left":
        return np.array([0, 1, 2, 3, 4, 5, 6, 14], dtype=int)
    if arm == "right":
        return np.array([7, 8, 9, 10, 11, 12, 13, 15], dtype=int)
    raise ValueError(arm)


def home_rows(
    q_from: np.ndarray,
    q_stand: np.ndarray,
    arm: str,
    joint_step: float,
) -> np.ndarray:
    q_from = np.asarray(q_from, dtype=np.float64).reshape(16).copy()
    q_stand = np.asarray(q_stand, dtype=np.float64).reshape(16).copy()
    idx = arm_indices(arm)
    mag = float(np.max(np.abs(q_stand[idx] - q_from[idx])))
    n = 1 if mag < 1e-9 else max(1, int(np.ceil(mag / float(joint_step))))
    rows = []
    for k in range(1, n + 1):
        a = k / float(n)
        q = q_from.copy()
        q[idx] = (1.0 - a) * q_from[idx] + a * q_stand[idx]
        rows.append(q)
    return np.stack(rows, axis=0)


def gripper_close_rows(
    q16: np.ndarray,
    arm: str,
    g_end: float,
    n: int,
) -> np.ndarray:
    q16 = np.asarray(q16, dtype=np.float64).reshape(16)
    n = max(1, int(n))
    closed = q16.copy()
    closed[_gripper_index(arm)] = float(g_end)
    return np.repeat(closed.reshape(1, 16), n, axis=0)


def stamp_gripper(rows: np.ndarray, arm: str, g: float) -> np.ndarray:
    out = np.asarray(rows, dtype=np.float64).reshape(-1, 16).copy()
    out[:, _gripper_index(arm)] = float(g)
    return out


def _subtree_body_ids(model, root: str) -> set[int]:
    rid = body_id(model, root)
    out = {rid}
    for i in range(model.nbody):
        b = i
        while b > 0:
            if b == rid:
                out.add(i)
                break
            b = int(model.body_parentid[b])
    return out


_FINGER_BODIES = (
    "left_dex1_finger_link_1",
    "left_dex1_finger_link_2",
    "right_dex1_finger_link_1",
    "right_dex1_finger_link_2",
)

# 滑动摩擦 4（圆柱侧见 scene `<pair>`，垫面此处同步）；不修改 wm-dex1 机器人 xml。
_GRIP_PAD_FRICTION = (4.0, 4.0, 0.1)


def disable_visual_finger_collision(sim) -> int:
    """指尖 visual（group=1）关掉碰撞；碰撞垫 group=3 不动。"""
    model = sim.model
    ids = {body_id(model, name) for name in _FINGER_BODIES}
    n = 0
    for i in range(model.ngeom):
        if int(model.geom_bodyid[i]) not in ids:
            continue
        if int(model.geom_group[i]) != 1:
            continue
        model.geom_contype[i] = 0
        model.geom_conaffinity[i] = 0
        n += 1
    return n


def set_finger_pad_friction(sim, friction: tuple[float, float, float] = _GRIP_PAD_FRICTION) -> int:
    """碰撞垫 group=3 摩擦；与圆柱接触主要靠 scene pair，此处同步垫面 geom 系数。"""
    model = sim.model
    mu = np.asarray(friction, dtype=np.float64).reshape(3)
    ids = {body_id(model, name) for name in _FINGER_BODIES}
    n = 0
    for i in range(model.ngeom):
        if int(model.geom_bodyid[i]) not in ids:
            continue
        if int(model.geom_group[i]) != 3:
            continue
        model.geom_friction[i, :] = mu
        n += 1
    return n


def configure_grip_mug_friction(sim) -> None:
    """垫面 geom→4；圆柱侧由 scene `<pair>` 滑动摩擦 4（勿改 mug geom，会干扰 IK）。"""
    set_finger_pad_friction(sim)


def fingers_pinch_mug(sim, arm: str) -> tuple[bool, bool]:
    model = sim.model
    data = sim.data
    mug_bodies = _subtree_body_ids(model, "mug")
    f1 = body_id(model, f"{arm}_dex1_finger_link_1")
    f2 = body_id(model, f"{arm}_dex1_finger_link_2")
    hit1 = False
    hit2 = False
    for i in range(int(data.ncon)):
        c = data.contact[i]
        b1 = int(model.geom_bodyid[int(c.geom1)])
        b2 = int(model.geom_bodyid[int(c.geom2)])
        pair = {b1, b2}
        if f1 in pair and pair & mug_bodies:
            hit1 = True
        if f2 in pair and pair & mug_bodies:
            hit2 = True
    return hit1, hit2


_PAD_MARGIN_M = 0.002
_PAD_AABB_CACHE: dict[tuple[int, str], dict] = {}


def contact_normal_from_frame(
    b1: int,
    mug_bodies: set[int],
    frame,
) -> np.ndarray:
    """MuJoCo contact.frame 列主序存 [n, t1, t2]；法向取前 3 个分量。"""
    nrm = np.asarray(frame[:3], dtype=np.float64).reshape(3)
    if int(b1) not in mug_bodies:
        nrm = -nrm
    return nrm


def _mesh_verts_in_body_frame(model, geom_name: str) -> np.ndarray:
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    mid = int(model.geom_dataid[gid])
    adr = int(model.mesh_vertadr[mid])
    n = int(model.mesh_vertnum[mid])
    v = np.array(model.mesh_vert[adr : adr + 3 * n], dtype=np.float64).reshape(-1, 3)
    pos = np.array(model.geom_pos[gid], dtype=np.float64).reshape(3)
    quat = np.array(model.geom_quat[gid], dtype=np.float64).reshape(4)
    R = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(R, quat)
    R = R.reshape(3, 3)
    return (v @ R.T) + pos.reshape(1, 3)


def pad_aabb_in_finger_link(sim, arm: str) -> dict:
    """各指 collision mesh 在对应 finger_link 体下的 AABB（geom 在 link 上 pos=0）。"""
    model = sim.model
    key = (id(model), arm)
    if key in _PAD_AABB_CACHE:
        return _PAD_AABB_CACHE[key]
    out: dict = {}
    for finger in ("1", "2"):
        gname = f"{arm}_dex1_finger_{finger}_collision"
        verts = _mesh_verts_in_body_frame(model, gname)
        lo = verts.min(axis=0)
        hi = verts.max(axis=0)
        out[f"f{finger}"] = {
            "min": [float(lo[0]), float(lo[1]), float(lo[2])],
            "max": [float(hi[0]), float(hi[1]), float(hi[2])],
        }
    _PAD_AABB_CACHE[key] = out
    return out


def _contact_edge_meta(
    local: np.ndarray,
    aabb: dict,
) -> tuple[bool, str, float]:
    lo = np.array(aabb["min"], dtype=np.float64)
    hi = np.array(aabb["max"], dtype=np.float64)
    margin = float(_PAD_MARGIN_M)
    inside = bool(
        np.all(local >= lo - margin) and np.all(local <= hi + margin)
    )
    margins = {
        "tip": float(hi[0] - local[0]),
        "root": float(local[0] - lo[0]),
        "y_lo": float(local[1] - lo[1]),
        "y_hi": float(hi[1] - local[1]),
        "z_lo": float(local[2] - lo[2]),
        "z_hi": float(hi[2] - local[2]),
    }
    nearest = min(margins, key=margins.get)
    return inside, nearest, float(margins["tip"])


def _mug_in_grip_frame(sim, arm: str, up_local: np.ndarray) -> tuple[list[float], list[float]]:
    T_base = body_pose(sim, f"{arm}_dex1_base_link")
    Rb = T_base[:3, :3]
    pb = T_base[:3, 3]
    c_w = collision_aabb_center(sim, "mug")
    p_grip = Rb.T @ (c_w - pb)
    T_mug = body_pose(sim, "mug")
    up_w = T_mug[:3, :3] @ np.asarray(up_local, dtype=np.float64).reshape(3)
    up_grip = Rb.T @ up_w
    n = float(np.linalg.norm(up_grip))
    if n > 1e-9:
        up_grip = up_grip / n
    return (
        [float(p_grip[0]), float(p_grip[1]), float(p_grip[2])],
        [float(up_grip[0]), float(up_grip[1]), float(up_grip[2])],
    )


def evaluate_grasp_suspect(
    snapshots: dict,
    lift_trace: list,
    pad_aabb: dict,
    *,
    diam_m: float = 0.05,
    y_radius_m: float = 0.03,
) -> str | None:
    snap = None
    for row in lift_trace:
        if not (row.get("pad1") and row.get("pad2")):
            snap = row
            break
    if snap is None and lift_trace:
        snap = lift_trace[-1]
    if snap is None:
        snap = snapshots.get("close_end")
    if snap is None:
        return None
    gap_m = float(snap.get("gap_m", 1.0))
    if gap_m >= diam_m - 1e-9:
        return None
    mug_grip = snap.get("mug_grip")
    if not isinstance(mug_grip, list) or len(mug_grip) < 3:
        return None
    x, y = float(mug_grip[0]), float(mug_grip[1])
    f1 = pad_aabb.get("f1", {})
    f2 = pad_aabb.get("f2", {})
    if not f1 or not f2:
        return None
    x_min = min(float(f1["min"][0]), float(f2["min"][0]))
    x_max = max(float(f1["max"][0]), float(f2["max"][0]))
    if not (x_min <= x <= x_max):
        return None
    if abs(y) > y_radius_m:
        return None
    if snap.get("pad1") and snap.get("pad2"):
        return None
    return "in_coverage_gap_lt_diam_no_bilateral"


def mug_mass_info(sim) -> dict:
    bid = body_id(sim.model, "mug")
    mass = float(sim.model.body_mass[bid])
    g = abs(float(sim.model.opt.gravity[2]))
    weight = float(mass * g)
    return {"mug_mass_kg": mass, "mug_weight_n": weight}


def _finalize_contact_patch(
    acc_pos: np.ndarray,
    acc_nrm: np.ndarray,
    w_sum: float,
    sim,
    finger_link: str,
    *,
    pad_aabb: dict | None = None,
) -> dict | None:
    if float(w_sum) < 1e-12:
        return None
    pos = acc_pos / float(w_sum)
    nrm = acc_nrm / float(w_sum)
    n = float(np.linalg.norm(nrm))
    if n > 1e-9:
        nrm = nrm / n
    T_f = body_pose(sim, finger_link)
    R = T_f[:3, :3]
    p = T_f[:3, 3]
    local = R.T @ (pos - p)
    out: dict = {
        "pos": [float(pos[0]), float(pos[1]), float(pos[2])],
        "nrm": [float(nrm[0]), float(nrm[1]), float(nrm[2])],
        "local": [float(local[0]), float(local[1]), float(local[2])],
    }
    if pad_aabb is not None:
        inside, nearest, margin_tip = _contact_edge_meta(local, pad_aabb)
        out["inside"] = inside
        out["nearest"] = nearest
        out["margin_tip"] = margin_tip
    return out


def _finger_joint_qpos(sim, arm: str) -> tuple[float, float]:
    model = sim.model
    data = sim.data
    j1 = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, f"{arm}_dex1_finger_joint_1"
    )
    j2 = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, f"{arm}_dex1_finger_joint_2"
    )
    a1 = int(model.jnt_qposadr[j1])
    a2 = int(model.jnt_qposadr[j2])
    return float(data.qpos[a1]), float(data.qpos[a2])


def grasp_snapshot(sim, arm: str, up_local: np.ndarray) -> dict:
    """回合级抓取诊断；值均为 JSON 可序列化类型。"""
    model = sim.model
    data = sim.data
    mug_bodies = _subtree_body_ids(model, "mug")
    f1 = body_id(model, f"{arm}_dex1_finger_link_1")
    f2 = body_id(model, f"{arm}_dex1_finger_link_2")
    pad1 = False
    pad2 = False
    n1 = 0.0
    n2 = 0.0
    acc_p1 = np.zeros(3, dtype=np.float64)
    acc_n1 = np.zeros(3, dtype=np.float64)
    w1 = 0.0
    acc_p2 = np.zeros(3, dtype=np.float64)
    acc_n2 = np.zeros(3, dtype=np.float64)
    w2 = 0.0
    cforce = np.zeros(6, dtype=np.float64)
    link1 = f"{arm}_dex1_finger_link_1"
    link2 = f"{arm}_dex1_finger_link_2"
    for i in range(int(data.ncon)):
        c = data.contact[i]
        b1 = int(model.geom_bodyid[int(c.geom1)])
        b2 = int(model.geom_bodyid[int(c.geom2)])
        pair = {b1, b2}
        if not (pair & mug_bodies):
            continue
        hit_f1 = f1 in pair
        hit_f2 = f2 in pair
        if not hit_f1 and not hit_f2:
            continue
        mujoco.mj_contactForce(model, data, i, cforce)
        fn = abs(float(cforce[0]))
        nrm = contact_normal_from_frame(b1, mug_bodies, c.frame)
        pos = np.asarray(c.pos, dtype=np.float64).reshape(3)
        if hit_f1:
            pad1 = True
            n1 += fn
            acc_p1 += fn * pos
            acc_n1 += fn * nrm
            w1 += fn
        if hit_f2:
            pad2 = True
            n2 += fn
            acc_p2 += fn * pos
            acc_n2 += fn * nrm
            w2 += fn
    q1, q2 = _finger_joint_qpos(sim, arm)
    gap_m = float(_PAD_GAP_AT_Q0 + q1 + q2)
    T_mug = body_pose(sim, "mug")
    T_f = body_pose(sim, f"{arm}_dex1_finger_link_1")
    mug_z = float(T_mug[2, 3])
    dx = float(T_mug[0, 3] - T_f[0, 3])
    dy = float(T_mug[1, 3] - T_f[1, 3])
    mug_xy = float(math.hypot(dx, dy))
    tilt_deg = float(mug_tilt_deg(T_mug[:3, :3], up_local))
    mug_grip, mug_up_grip = _mug_in_grip_frame(sim, arm, up_local)
    pad_aabb = pad_aabb_in_finger_link(sim, arm)
    c1 = _finalize_contact_patch(
        acc_p1, acc_n1, w1, sim, link1, pad_aabb=pad_aabb.get("f1")
    )
    c2 = _finalize_contact_patch(
        acc_p2, acc_n2, w2, sim, link2, pad_aabb=pad_aabb.get("f2")
    )
    return {
        "pad1": bool(pad1),
        "pad2": bool(pad2),
        "n1": float(n1),
        "n2": float(n2),
        "gap_m": gap_m,
        "mug_z": mug_z,
        "mug_xy": mug_xy,
        "tilt_deg": tilt_deg,
        "mug_grip": mug_grip,
        "mug_up_grip": mug_up_grip,
        "c1": c1,
        "c2": c2,
    }


def _q16_now(session) -> np.ndarray:
    st = session.sim.read_state()
    return session.joints.read_wm_state(st.qpos).copy()


def _frame_pose(sim):
    def fp(name: str) -> np.ndarray:
        if name == "world":
            return np.eye(4, dtype=np.float64)
        return body_pose(sim, name)

    return fp


def open_env(
    cfg: dict,
    *,
    seed: int | None = None,
    repo_root: Path | None = None,
) -> RoundEnv:
    repo_root = repo_root or REPO_ROOT
    use_seed = int(cfg["seed"] if seed is None else seed)
    round_yaml = Path(cfg["round_yaml"])
    if not round_yaml.is_absolute():
        round_yaml = repo_root / round_yaml
    return RoundEnv(
        round_yaml,
        seed=use_seed,
        wm_root=Path(cfg["wm_root"]),
        repo_root=repo_root,
    )


def _ik_kw(cfg: dict) -> dict:
    raw = dict(cfg["ik"])
    return {k: (int(v) if k == "ipopt_max_iter" else float(v)) for k, v in raw.items()}


def _ik_grasp_kw(cfg: dict) -> dict:
    raw = dict(cfg["ik"])
    raw.update(dict(cfg.get("ik_grasp") or {}))
    return {k: (int(v) if k == "ipopt_max_iter" else float(v)) for k, v in raw.items()}


def _play(
    executor: Executor,
    buf: EpisodeBuffer,
    session,
    rows: np.ndarray,
    action_dt: float,
    *,
    on_frame=None,
) -> np.ndarray:
    last = None
    for row in np.asarray(rows, dtype=np.float64).reshape(-1, 16):
        executor.step_action(row, action_dt)
        buf.capture(session.sim, session.joints, action=row)
        if on_frame is not None:
            on_frame()
        last = row.copy()
    if last is None:
        raise RuntimeError("empty trajectory")
    return last


def _gripper_index(arm: str) -> int:
    if arm == "left":
        return 14
    if arm == "right":
        return 15
    raise ValueError(arm)


def opening_from_ee(T_ee: np.ndarray, ahead_m: float) -> np.ndarray:
    T = np.asarray(T_ee, dtype=np.float64).reshape(4, 4)
    return T[:3, 3] + float(ahead_m) * T[:3, 0]


def _rot_err(ik, data, q16: np.ndarray, T: np.ndarray) -> float:
    q7 = np.asarray(q16, dtype=np.float64).reshape(16)[ik._q16_idx]
    T_p = np.linalg.inv(ik._T_world_pelvis(data)) @ np.asarray(T, dtype=np.float64).reshape(4, 4)
    _pos, rot = ik._errors_against(q7, T_p)
    del _pos
    return float(rot)


def _solve_row(ik, data, q16_seed: np.ndarray, T: np.ndarray, arm: str, gripper_value: float) -> np.ndarray:
    q16_seed = np.asarray(q16_seed, dtype=np.float64).reshape(16)
    q7 = ik.solve(data, np.asarray(T, dtype=np.float64).reshape(4, 4), q16_seed[ik._q16_idx])
    row = q16_seed.copy()
    row[ik._q16_idx] = q7
    row[_gripper_index(arm)] = float(gripper_value)
    return row


def _fk_world(ik, data, q16: np.ndarray) -> np.ndarray:
    q16 = np.asarray(q16, dtype=np.float64).reshape(16)
    return ik._T_world_pelvis(data) @ ik._fk_pelvis(q16[ik._q16_idx])


def vertical_descent_targets(
    ee_xy: np.ndarray,
    z_top: float,
    z_bottom: float,
    rotation: np.ndarray,
    z_step: float,
) -> list[np.ndarray]:
    """同一水平位置、同一姿态，只沿 Z 取样。"""
    xy = np.asarray(ee_xy, dtype=np.float64).reshape(2)
    step = float(z_step)
    if step <= 0.0:
        raise ValueError("z_step must be positive")
    n = max(2, int(np.ceil(abs(float(z_top) - float(z_bottom)) / step)))
    R = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    return [
        make_T(R, np.array([xy[0], xy[1], float(z)], dtype=np.float64))
        for z in np.linspace(float(z_top), float(z_bottom), n)
    ]


def vertical_deviation(
    ik,
    data,
    q16: np.ndarray,
    ee_xy: np.ndarray,
    rotation: np.ndarray,
    opening_xy: np.ndarray,
    ahead_m: float,
) -> tuple[float, float, float, float]:
    """返回末端水平误差、姿态误差、夹持中心水平误差、末端高度。"""
    T = _fk_world(ik, data, q16)
    xy = np.asarray(ee_xy, dtype=np.float64).reshape(2)
    opening = np.asarray(opening_xy, dtype=np.float64).reshape(2)
    xy_err = float(np.linalg.norm(T[:2, 3] - xy))
    rot = _rot_err(ik, data, q16, make_T(rotation, T[:3, 3]))
    open_err = float(np.linalg.norm(opening_from_ee(T, ahead_m)[:2] - opening))
    return xy_err, rot, open_err, float(T[2, 3])


def solve_vertical_descent(
    ik,
    data,
    q16_seed: np.ndarray,
    *,
    arm: str,
    ee_xy: np.ndarray,
    z_top: float,
    z_bottom: float,
    rotation: np.ndarray,
    gripper_value: float,
    xy_tol: float,
    rot_tol: float,
    z_tol: float,
    pos_fail: float,
    opening_xy: np.ndarray,
    ahead_m: float,
    z_step: float,
) -> list[np.ndarray]:
    """下降各层锁住末端 XY 和姿态。相邻解的关节直线也必须留在这条垂线上。"""
    ee_xy = np.asarray(ee_xy, dtype=np.float64).reshape(2).copy()
    opening_xy = np.asarray(opening_xy, dtype=np.float64).reshape(2).copy()
    rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3).copy()
    saved = float(ik.pos_fail)
    ik.pos_fail = float(pos_fail)

    def deviation(q16: np.ndarray) -> tuple[float, float, float, float]:
        return vertical_deviation(
            ik, data, q16, ee_xy, rotation, opening_xy, ahead_m
        )

    def solve_at(z: float, seed_q: np.ndarray) -> np.ndarray:
        T = make_T(rotation, np.array([ee_xy[0], ee_xy[1], float(z)], dtype=np.float64))
        row = _solve_row(ik, data, seed_q, T, arm, gripper_value)
        xy_err, rot, open_err, z_ee = deviation(row)
        if (
            xy_err > float(xy_tol)
            or open_err > float(xy_tol)
            or rot > float(rot_tol)
            or abs(z_ee - float(z)) > float(z_tol)
        ):
            raise IkFailed(max(xy_err, open_err, abs(z_ee - float(z))), rot, arm)
        return row

    def chord_ok(q_a: np.ndarray, q_b: np.ndarray) -> bool:
        qa = np.asarray(q_a, dtype=np.float64).reshape(16)
        qb = np.asarray(q_b, dtype=np.float64).reshape(16)
        for alpha in (0.25, 0.5, 0.75):
            xy_err, rot, open_err, _z_ee = deviation((1.0 - alpha) * qa + alpha * qb)
            if xy_err > float(xy_tol) or open_err > float(xy_tol) or rot > float(rot_tol):
                return False
        return True

    def bridge(z_a: float, q_a: np.ndarray, z_b: float, q_b: np.ndarray, depth: int) -> list[np.ndarray]:
        if chord_ok(q_a, q_b):
            return [q_b]
        if depth >= 6 or abs(float(z_b) - float(z_a)) <= 0.002:
            q_mid = 0.5 * (
                np.asarray(q_a, dtype=np.float64).reshape(16)
                + np.asarray(q_b, dtype=np.float64).reshape(16)
            )
            xy_err, rot, open_err, _z_ee = deviation(q_mid)
            raise IkFailed(max(xy_err, open_err), rot, arm)
        z_m = 0.5 * (float(z_a) + float(z_b))
        q_m = solve_at(z_m, q_a)
        return bridge(z_a, q_a, z_m, q_m, depth + 1) + bridge(z_m, q_m, z_b, q_b, depth + 1)

    try:
        targets = vertical_descent_targets(ee_xy, z_top, z_bottom, rotation, z_step)
        solved: list[tuple[float, np.ndarray]] = []
        seed = np.asarray(q16_seed, dtype=np.float64).reshape(16).copy()
        for T in targets:
            z = float(T[2, 3])
            row = solve_at(z, seed)
            solved.append((z, row))
            seed = row
        out = [solved[0][1]]
        for (z_a, q_a), (z_b, q_b) in zip(solved, solved[1:]):
            out.extend(bridge(z_a, q_a, z_b, q_b, 0))
        return out
    finally:
        ik.pos_fail = saved


def _compute_or_fail(
    keypoints: list[Keypoint],
    *,
    session,
    ik,
    q16_seed: np.ndarray,
    cfg: dict,
) -> np.ndarray:
    g_lim = session.config["limits"]["gripper_motor"]
    return compute(
        keypoints,
        data=session.sim.data,
        ik_active=ik,
        q16_seed=q16_seed,
        frame_pose=_frame_pose(session.sim),
        path=LinearPosePath(),
        step_m=float(cfg["step_m"]),
        gripper_open=float(g_lim["max"]),
        gripper_closed=float(g_lim["min"]),
    )


def _world_kp(arm: str, T: np.ndarray, gripper: str) -> Keypoint:
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    return Keypoint(
        arm,
        "world",
        T[:3, 3].copy(),
        gripper,
        orientation=T[:3, :3].copy(),
    )


def approach_keypoints(
    arm: str,
    T_ee: np.ndarray,
    T_mug: np.ndarray,
    pinch_local: np.ndarray,
    clear_z: float,
    approach_xy: np.ndarray,
    tilt_deg: float,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    grasp_ahead_m: float = 0.0,
    above_m: float = 0.0,
) -> list[Keypoint]:
    T_ee = np.asarray(T_ee, dtype=np.float64).reshape(4, 4)
    T_mug = np.asarray(T_mug, dtype=np.float64).reshape(4, 4)
    pinch_local = np.asarray(pinch_local, dtype=np.float64).reshape(3)
    p_ee = T_ee[:3, 3].copy()
    R_ee = T_ee[:3, :3].copy()
    p_pinch = (T_mug @ np.array([pinch_local[0], pinch_local[1], pinch_local[2], 1.0]))[:3]
    delta = p_pinch[:2] - p_ee[:2]
    n = float(np.linalg.norm(delta))
    if n < 1e-6:
        fwd = np.array([0.0, 1.0], dtype=np.float64)
    else:
        fwd = delta / n
    p_via = np.array(
        [p_ee[0] + 0.14 * fwd[0], p_ee[1] + 0.14 * fwd[1], float(clear_z)],
        dtype=np.float64,
    )
    del approach_xy, tilt_deg
    R_grasp = side_grasp_rotation(arm, pitch_deg, yaw_deg)
    tool_x = R_grasp[:, 0]
    p_open = p_pinch + np.array([0.0, 0.0, float(above_m)], dtype=np.float64)
    p_ee_tgt = p_open - float(grasp_ahead_m) * tool_x
    p_hover = np.array([p_ee_tgt[0], p_ee_tgt[1], float(clear_z)], dtype=np.float64)
    R_via = tool_rotation(-fwd, 20.0)
    return [
        _world_kp(arm, make_T(R_ee, p_ee), "open"),
        _world_kp(arm, make_T(R_via, p_via), "open"),
        _world_kp(arm, make_T(R_grasp, p_hover), "open"),
        _world_kp(arm, make_T(R_grasp, p_ee_tgt), "open"),
        _world_kp(arm, make_T(R_grasp, p_ee_tgt), "close"),
    ]


def _still_capture(buf: EpisodeBuffer, session, q16: np.ndarray, n: int = 8) -> None:
    for _ in range(n):
        buf.capture(session.sim, session.joints, action=q16)


def run_episode(
    env: RoundEnv,
    cfg: dict,
    rng: np.random.Generator,
    out_dir: Path | None,
    *,
    keep: bool = False,
    dual_view: bool = False,
) -> tuple[str, dict]:
    session = env.reset()
    disable_visual_finger_collision(session.sim)
    configure_grip_mug_friction(session.sim)
    q16_stand = _q16_now(session)
    chain = session.chains_active[0]
    arm = CHAIN_ARM[chain]
    ik = session.ik(chain, **_ik_kw(cfg))
    action_dt = float(session.config["wm"]["action_dt"])
    up_local = np.asarray(cfg["mug_up_local"], dtype=np.float64)
    handle_local = np.asarray(cfg["handle_axis_local"], dtype=np.float64)

    T_mug = body_pose(session.sim, "mug")
    tilt = mug_tilt_deg(T_mug[:3, :3], up_local)
    buf: EpisodeBuffer | None = None
    second_cam = f"{arm}_wrist_cam" if dual_view else None

    def _new_buf() -> EpisodeBuffer:
        return EpisodeBuffer(
            str(cfg["instruction"]),
            action_dt,
            second_camera=second_cam,
        )

    def finish(outcome: str, extra: dict | None = None) -> tuple[str, dict]:
        nonlocal buf
        info: dict = {
            "outcome": outcome,
            "chain": chain,
            "arm": arm,
            "tilt_deg": float(tilt),
            "n_frames": 0,
        }
        info.update(mug_mass_info(session.sim))
        if extra:
            info.update(extra)
        if second_cam:
            info["cameras"] = [
                str(session.config["camera"]["mjcf_name"]),
                second_cam,
            ]
            info["video_layout"] = "hstack"
        if keep and buf is None:
            buf = _new_buf()
        if keep and buf is not None and len(buf._t) == 0:
            _still_capture(buf, session, q16_stand)
        n = 0 if buf is None else len(buf._t)
        info["n_frames"] = n
        if buf is not None and out_dir is not None and n > 0 and (keep or outcome == "success"):
            buf.save(Path(out_dir), info)
        elif buf is not None:
            buf.discard()
        return outcome, info

    if tilt > float(cfg["tilt_skip_deg"]):
        return finish("skip")

    executor = Executor(session)
    executor.reset_interp()
    buf = _new_buf()
    last = q16_stand.copy()
    snapshots: dict = {}
    lift_trace: list = []

    pad_aabb_ref = pad_aabb_in_finger_link(session.sim, arm)

    def finish_grasp(outcome: str, extra: dict | None = None) -> tuple[str, dict]:
        ex = dict(extra) if extra else {}
        ex["pad_aabb"] = pad_aabb_ref
        if snapshots:
            ex["grasp"] = dict(snapshots)
        if lift_trace:
            ex["lift_trace"] = list(lift_trace)
        suspect = evaluate_grasp_suspect(snapshots, lift_trace, pad_aabb_ref)
        if suspect is not None:
            ex["grasp_suspect"] = suspect
        return finish(outcome, ex if ex else None)

    try:
        T_pelvis = body_pose(session.sim, "pelvis")
        handle_w = handle_world_dir(T_mug[:3, :3], handle_local)
        d = near_rim_direction(
            T_mug[:3, 3][:2],
            T_pelvis[:3, 3][:2],
            handle_w,
            float(cfg["handle_sector_deg"]),
        )
        T_ee0 = ik.fk(session.sim.data)
        clear_z = float(cfg["approach_clearance_z"])
        pinch = mug_center_local(session.sim, T_mug)
        above = float(cfg.get("grasp_above_center_m", 0.0))
        kps = approach_keypoints(
            arm,
            T_ee0,
            T_mug,
            pinch,
            clear_z,
            d,
            float(cfg["wrist_tilt_deg"]),
            float(cfg.get("grasp_pitch_deg", 0.0)),
            float(cfg.get("grasp_yaw_deg", 0.0)),
            float(cfg.get("ik_to_opening_m", 0.0)),
            above,
        )
        try:
            head = _compute_or_fail(kps[:2], session=session, ik=ik, q16_seed=last, cfg=cfg)
        except IkFailed:
            return finish("ik_fail")
        last = _play(executor, buf, session, head, action_dt)

        g_lim = session.config["limits"]["gripper_motor"]
        g_straddle = float(g_lim["max"])
        T_hover = make_T(kps[2].orientation, kps[2].position)
        T_pinch = make_T(kps[3].orientation, kps[3].position)
        ik_grasp = session.ik(chain, **_ik_grasp_kw(cfg))
        saved_tol = float(ik_grasp.pos_fail)
        step = float(cfg["home_joint_step"])
        try:
            ik_grasp.pos_fail = float(cfg["hover_pos_fail"])
            hover_seed = _solve_row(ik_grasp, session.sim.data, last, T_hover, arm, g_straddle)
            p_h = T_hover[:3, 3]
            p_p = T_pinch[:3, 3]
            R_g = T_pinch[:3, :3]
            c_axis = collision_aabb_center(session.sim, "mug")
            via = solve_vertical_descent(
                ik_grasp,
                session.sim.data,
                hover_seed,
                arm=arm,
                ee_xy=p_p[:2],
                z_top=float(p_h[2]),
                z_bottom=float(p_p[2]),
                rotation=R_g,
                gripper_value=g_straddle,
                xy_tol=float(cfg["approach_xy_fail"]),
                rot_tol=float(cfg["descent_rot_fail"]),
                z_tol=float(cfg["descent_z_tol"]),
                pos_fail=float(cfg["ik_grasp"]["pos_fail"]),
                opening_xy=c_axis[:2],
                ahead_m=float(cfg.get("ik_to_opening_m", 0.0)),
                z_step=float(cfg["step_m"]),
            )
            pinch_row = via[-1]
            T_ee_sol = ik_grasp._T_world_pelvis(session.sim.data) @ ik_grasp._fk_pelvis(
                pinch_row[ik_grasp._q16_idx]
            )
            p_open_sol = opening_from_ee(T_ee_sol, float(cfg.get("ik_to_opening_m", 0.0)))
            c_tgt = collision_aabb_center(session.sim, "mug")
            p_aim = c_tgt + np.array([0.0, 0.0, above], dtype=np.float64)
            if float(np.linalg.norm(p_open_sol[:2] - c_tgt[:2])) > float(cfg.get("approach_xy_fail", cfg["approach_pos_fail"])):
                raise IkFailed(
                    float(np.linalg.norm(p_open_sol[:2] - c_tgt[:2])),
                    _rot_err(ik_grasp, session.sim.data, pinch_row, T_pinch),
                    arm,
                )
            if float(p_open_sol[2]) + 0.01 < float(c_tgt[2]):
                raise IkFailed(
                    float(c_tgt[2] - p_open_sol[2]),
                    _rot_err(ik_grasp, session.sim.data, pinch_row, T_pinch),
                    arm,
                )
            if float(np.linalg.norm(p_open_sol - p_aim)) > float(cfg["approach_pos_fail"]):
                raise IkFailed(
                    float(np.linalg.norm(p_open_sol - p_aim)),
                    _rot_err(ik_grasp, session.sim.data, pinch_row, T_pinch),
                    arm,
                )
            tool_x = T_ee_sol[:3, 0]
            faces = float(tool_x[0]) < -0.3 if arm == "right" else float(tool_x[0]) > 0.3
            level = abs(float(tool_x[2])) <= 0.45
            if not faces or not level:
                raise IkFailed(
                    float(np.linalg.norm(p_open_sol - c_tgt)),
                    _rot_err(ik_grasp, session.sim.data, pinch_row, T_pinch),
                    arm,
                )
        except IkFailed:
            return finish("ik_fail")
        finally:
            ik_grasp.pos_fail = saved_tol
        segs = [home_rows(last, via[0], arm, step)]
        if len(via) > 1:
            segs.append(np.stack(via[1:], axis=0))
        n_settle = max(2, int(np.ceil(0.20 / action_dt)))
        segs.append(np.repeat(pinch_row.reshape(1, 16), n_settle, axis=0))
        last = _play(executor, buf, session, np.vstack(segs), action_dt)
        T_ee = ik_grasp.fk(session.sim.data)
        c_now = collision_aabb_center(session.sim, "mug")
        p_open = opening_from_ee(T_ee, float(cfg.get("ik_to_opening_m", 0.0)))
        p_aim = c_now + np.array([0.0, 0.0, above], dtype=np.float64)
        if float(np.linalg.norm(p_open[:2] - c_now[:2])) > float(cfg.get("approach_xy_fail", cfg["approach_pos_fail"])):
            return finish("ik_fail")
        if float(p_open[2]) + 0.01 < float(c_now[2]):
            return finish("ik_fail")
        if float(np.linalg.norm(p_open - p_aim)) > float(cfg["approach_pos_fail"]):
            return finish("ik_fail")
        g_close = gripper_motor_for_gap(
            float(cfg.get("pinch_gap", 0.02)),
            float(g_lim["min"]),
            float(g_lim["max"]),
        )
        n_close = max(1, int(np.ceil(float(cfg["pinch_hold_s"]) / action_dt)))
        n_squeeze = max(1, int(np.ceil(float(cfg.get("pinch_settle_s", 0.30)) / action_dt)))
        last = _play(
            executor,
            buf,
            session,
            gripper_close_rows(last, arm, g_close, n_close + n_squeeze),
            action_dt,
        )
        snapshots["close_end"] = grasp_snapshot(session.sim, arm, up_local)
        T_mug_grasp = body_pose(session.sim, "mug")
        z0 = float(T_mug_grasp[2, 3])
        lift_h = sample_height(rng, cfg["lift_z_min"], cfg["lift_z_max"])
        T_ee = ik_grasp.fk(session.sim.data)
        T_up = make_T(
            T_ee[:3, :3],
            T_ee[:3, 3] + np.array([0.0, 0.0, lift_h], dtype=np.float64),
        )
        saved_tol = float(ik_grasp.pos_fail)
        try:
            ik_grasp.pos_fail = float(cfg["ik_grasp"]["pos_fail"])
            lift_row = _solve_row(ik_grasp, session.sim.data, last, T_up, arm, g_close)
        except IkFailed:
            return finish_grasp("ik_fail")
        finally:
            ik_grasp.pos_fail = saved_tol
        snapshots["lift_start"] = grasp_snapshot(session.sim, arm, up_local)

        def _on_lift_frame() -> None:
            lift_trace.append(grasp_snapshot(session.sim, arm, up_local))

        last = _play(
            executor,
            buf,
            session,
            stamp_gripper(
                np.vstack([
                    home_rows(last, lift_row, arm, step),
                    np.repeat(lift_row.reshape(1, 16), n_squeeze, axis=0),
                ]),
                arm,
                g_close,
            ),
            action_dt,
            on_frame=_on_lift_frame,
        )
        snapshots["lift_end"] = grasp_snapshot(session.sim, arm, up_local)

        finger = f"{arm}_dex1_finger_link_1"
        v = lifted(
            session.sim,
            "mug",
            finger,
            z0,
            float(cfg["lifted_min_dz"]),
            float(cfg["lifted_max_xy"]),
        )
        if not v.ok:
            return finish_grasp("not_grasped", {"lifted_reason": v.reason})

        T_mug_now = body_pose(session.sim, "mug")
        T_ee_now = ik.fk(session.sim.data)
        T_rel = invert_T(T_mug_now) @ T_ee_now
        R_up = upright_rotation(
            T_mug_grasp[:3, :3],
            handle_local,
            up_local,
        )
        hover_h = sample_height(rng, cfg["hover_z_min"], cfg["hover_z_max"])
        table_z = float(cfg["table_z"])
        T_spot = body_pose(session.sim, "place_spot")
        spot_xy = T_spot[:3, 3][:2].copy()

        p_now = T_mug_now[:3, 3].copy()
        T_mug_up = make_T(R_up, p_now)
        T_mug_hover = make_T(
            R_up,
            np.array([spot_xy[0], spot_xy[1], table_z + hover_h], dtype=np.float64),
        )
        T_mug_down = make_T(
            R_up,
            np.array([spot_xy[0], spot_xy[1], table_z], dtype=np.float64),
        )
        T_ee_up = T_mug_up @ T_rel
        T_ee_hover = T_mug_hover @ T_rel
        T_ee_down = T_mug_down @ T_rel
        T_ee_cur = ik.fk(session.sim.data)

        place_segments = [
            [_world_kp(arm, T_ee_cur, "close"), _world_kp(arm, T_ee_up, "close")],
            [_world_kp(arm, T_ee_up, "close"), _world_kp(arm, T_ee_hover, "close")],
            [_world_kp(arm, T_ee_hover, "close"), _world_kp(arm, T_ee_down, "close")],
        ]
        for kps in place_segments:
            try:
                traj = _compute_or_fail(
                    kps, session=session, ik=ik, q16_seed=last, cfg=cfg
                )
            except IkFailed:
                return finish_grasp("ik_fail")
            last = _play(executor, buf, session, traj, action_dt)

        T_mug_put = body_pose(session.sim, "mug")
        T_ee_put = ik.fk(session.sim.data)
        away = T_ee_put[:3, 3][:2] - T_mug_put[:3, 3][:2]
        try:
            away_xy = xy_unit(away)
        except ValueError:
            away_xy = np.array([0.0, -1.0], dtype=np.float64)
        retreat = float(cfg["retreat_standoff"])
        p_ret = T_ee_put[:3, 3].copy()
        p_ret[0] += retreat * away_xy[0]
        p_ret[1] += retreat * away_xy[1]
        open_kps = [
            _world_kp(arm, T_ee_put, "open"),
            _world_kp(arm, make_T(T_ee_put[:3, :3], p_ret), "open"),
        ]
        try:
            open_traj = _compute_or_fail(
                open_kps, session=session, ik=ik, q16_seed=last, cfg=cfg
            )
        except IkFailed:
            return finish_grasp("ik_fail")
        last = _play(executor, buf, session, open_traj, action_dt)

        home = home_rows(last, q16_stand, arm, float(cfg["home_joint_step"]))
        last = _play(executor, buf, session, home, action_dt)

        n_settle = max(1, int(np.ceil(float(cfg["settle_s"]) / action_dt)))
        hold = np.repeat(last.reshape(1, 16), n_settle, axis=0)
        last = _play(executor, buf, session, hold, action_dt)

        T_mug_end = body_pose(session.sim, "mug")
        T_spot_end = body_pose(session.sim, "place_spot")
        ok = success_ok(
            T_mug_end[:3, 3],
            T_mug_end[:3, :3],
            T_spot_end[:3, 3][:2],
            table_z=table_z,
            xy_tol=float(cfg["success_xy"]),
            tilt_max_deg=float(cfg["success_tilt_deg"]),
            z_tol=float(cfg["success_z_tol"]),
            up_local=up_local,
        )
        extra = {"lift_h": lift_h, "hover_h": hover_h}
        return finish_grasp("success" if ok else "fail", extra)
    except Exception:
        if keep and buf is not None and out_dir is not None and len(buf._t) > 0:
            buf.save(
                Path(out_dir),
                {
                    "outcome": "error",
                    "chain": chain,
                    "arm": arm,
                    "tilt_deg": float(tilt),
                    "n_frames": len(buf._t),
                },
            )
        elif buf is not None:
            buf.discard()
        raise
