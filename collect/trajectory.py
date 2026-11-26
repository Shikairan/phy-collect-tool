from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from collect.arm_ik import ArmIK, IkFailed
from collect.pose_path import PosePath


@dataclass(frozen=True)
class Keypoint:
    arm: str
    frame: str
    position: np.ndarray
    gripper: str
    orientation: np.ndarray | None = None


def _make_T(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(p, dtype=np.float64).reshape(3)
    return T


def _gripper_value(flag: str, gripper_open: float, gripper_closed: float) -> float:
    if flag == "open":
        return float(gripper_open)
    if flag == "close":
        return float(gripper_closed)
    raise ValueError(f"unknown gripper flag {flag!r}")


def _stitch(
    q_left: np.ndarray,
    q_right: np.ndarray,
    g_left: float,
    g_right: float,
) -> np.ndarray:
    out = np.zeros(16, dtype=np.float64)
    out[0:7] = np.asarray(q_left, dtype=np.float64).reshape(7)
    out[7:14] = np.asarray(q_right, dtype=np.float64).reshape(7)
    out[14] = float(g_left)
    out[15] = float(g_right)
    return out


def _dense_poses_and_grips(
    keypoints: Sequence[Keypoint],
    keypoints_T: list[np.ndarray],
    path: PosePath,
    step_m: float,
) -> tuple[list[np.ndarray], list[str]]:
    dense_T = [keypoints_T[0]]
    grips = [keypoints[0].gripper]
    for i in range(len(keypoints) - 1):
        seg = path.sample([keypoints_T[i], keypoints_T[i + 1]], step_m)
        for T_k in seg[1:-1]:
            dense_T.append(T_k)
            grips.append(keypoints[i].gripper)
        dense_T.append(seg[-1])
        grips.append(keypoints[i + 1].gripper)
    return dense_T, grips


def compute(
    keypoints: Sequence[Keypoint],
    *,
    data: mujoco.MjData,
    ik_active: ArmIK,
    ik_idle: ArmIK,
    q16_seed: np.ndarray,
    frame_pose: Callable[[str], np.ndarray],
    path: PosePath,
    step_m: float,
    gripper_open: float,
    gripper_closed: float,
    orientation: np.ndarray | None = None,
) -> np.ndarray:
    if len(keypoints) < 1:
        raise ValueError("need at least one keypoint")
    arms = {kp.arm for kp in keypoints}
    if len(arms) != 1:
        raise ValueError("all keypoints must share the same arm")
    arm = keypoints[0].arm
    if arm not in ("left", "right"):
        raise ValueError("arm must be left or right")
    if ik_active.arm != arm:
        raise ValueError("ik_active.arm must match keypoints")
    q16_seed = np.asarray(q16_seed, dtype=np.float64).reshape(16)

    R_default = (
        np.asarray(orientation, dtype=np.float64).reshape(3, 3).copy()
        if orientation is not None
        else ik_active.fk(data)[:3, :3].copy()
    )
    T_idle = ik_idle.fk(data).copy()

    keypoints_T: list[np.ndarray] = []
    for kp in keypoints:
        R_kp = (
            np.asarray(kp.orientation, dtype=np.float64).reshape(3, 3).copy()
            if kp.orientation is not None
            else R_default
        )
        T_frame = np.asarray(frame_pose(kp.frame), dtype=np.float64).reshape(4, 4)
        pos = np.asarray(kp.position, dtype=np.float64).reshape(3)
        p_h = T_frame @ np.array([pos[0], pos[1], pos[2], 1.0], dtype=np.float64)
        keypoints_T.append(_make_T(R_kp, p_h[:3]))

    dense_T, grips = _dense_poses_and_grips(keypoints, keypoints_T, path, step_m)

    if arm == "left":
        seed_a = q16_seed[0:7].copy()
        seed_i = q16_seed[7:14].copy()
        idle_grip = float(q16_seed[15])
    else:
        seed_a = q16_seed[7:14].copy()
        seed_i = q16_seed[0:7].copy()
        idle_grip = float(q16_seed[14])

    rows: list[np.ndarray] = []
    for k, T_k in enumerate(dense_T):
        try:
            q_a = ik_active.solve(data, T_k, seed_a)
            seed_a = q_a
            q_i = ik_idle.solve(data, T_idle, seed_i)
            seed_i = q_i
        except IkFailed:
            raise
        g_act = _gripper_value(grips[k], gripper_open, gripper_closed)
        if arm == "left":
            rows.append(_stitch(q_a, q_i, g_act, idle_grip))
        else:
            rows.append(_stitch(q_i, q_a, idle_grip, g_act))

    return np.stack(rows, axis=0)


def compute_dense(
    poses: Sequence[np.ndarray],
    *,
    data: mujoco.MjData,
    ik_active: ArmIK,
    ik_idle: ArmIK,
    q16_seed: np.ndarray,
    arm: str,
    gripper_flag: str,
    gripper_open: float,
    gripper_closed: float,
) -> np.ndarray:
    """沿已定密集位姿列解 IK，用于连续弧线（无 Keypoint 段）。"""
    if arm not in ("left", "right"):
        raise ValueError("arm must be left or right")
    if ik_active.arm != arm:
        raise ValueError("ik_active.arm must match arm")
    if len(poses) < 1:
        raise ValueError("need at least one pose")
    q16_seed = np.asarray(q16_seed, dtype=np.float64).reshape(16)
    T_idle = ik_idle.fk(data).copy()

    if arm == "left":
        seed_a = q16_seed[0:7].copy()
        seed_i = q16_seed[7:14].copy()
        idle_grip = float(q16_seed[15])
    else:
        seed_a = q16_seed[7:14].copy()
        seed_i = q16_seed[0:7].copy()
        idle_grip = float(q16_seed[14])

    g_act = _gripper_value(gripper_flag, gripper_open, gripper_closed)
    rows: list[np.ndarray] = []
    for T_k in poses:
        T_k = np.asarray(T_k, dtype=np.float64).reshape(4, 4)
        try:
            q_a = ik_active.solve(data, T_k, seed_a)
            seed_a = q_a
            q_i = ik_idle.solve(data, T_idle, seed_i)
            seed_i = q_i
        except IkFailed:
            raise
        if arm == "left":
            rows.append(_stitch(q_a, q_i, g_act, idle_grip))
        else:
            rows.append(_stitch(q_i, q_a, idle_grip, g_act))

    return np.stack(rows, axis=0)