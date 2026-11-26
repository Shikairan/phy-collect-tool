from __future__ import annotations

import mujoco
import numpy as np


def body_id(model: mujoco.MjModel, name: str) -> int:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid < 0:
        raise KeyError(name)
    return bid


def body_pose(sim, name: str) -> np.ndarray:
    if sim.data is None or sim.model is None:
        raise RuntimeError("call open() first")
    bid = body_id(sim.model, name)
    data = sim.data
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = np.array(data.xpos[bid], dtype=np.float64, copy=True)
    T[:3, :3] = np.array(data.xmat[bid], dtype=np.float64, copy=True).reshape(3, 3)
    return T


def gripper_center(sim, arm: str) -> np.ndarray:
    """Dex1 夹持中心：base_link 局部 +X 指垫方向偏移（与 Pinocchio L_ee 一致）。"""
    if arm not in ("left", "right"):
        raise ValueError("arm must be 'left' or 'right'")
    from collect.arm_ik import DEX1_GRASP_OFFSET

    T = body_pose(sim, f"{arm}_dex1_base_link")
    p_local = np.array(
        [float(DEX1_GRASP_OFFSET[0]), float(DEX1_GRASP_OFFSET[1]), float(DEX1_GRASP_OFFSET[2]), 1.0],
        dtype=np.float64,
    )
    return (T @ p_local)[:3]


def set_body_pos(sim, name: str, xyz: np.ndarray) -> None:
    if sim.data is None or sim.model is None:
        raise RuntimeError("call open() first")
    bid = body_id(sim.model, name)
    sim.model.body_pos[bid] = np.asarray(xyz, dtype=np.float64).reshape(3)
    mujoco.mj_forward(sim.model, sim.data)