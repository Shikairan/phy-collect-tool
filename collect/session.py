from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import yaml


@dataclass
class Session:
    sim: object
    joints: object
    control: object
    stand: object
    config: dict
    package_root: Path


def _ensure_wm_mujoco(package_root: Path) -> None:
    try:
        import wm_mujoco  # noqa: F401
    except ImportError:
        root = str(package_root.resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
        import wm_mujoco  # noqa: F401


def _apply_spawn_from_yaml(session: Session) -> None:
    kitchen = session.config.get("kitchen") or {}
    xyz = kitchen.get("spawn_xyz")
    quat = kitchen.get("spawn_quat_wxyz")
    if xyz is None or quat is None:
        return
    xyz = np.asarray(xyz, dtype=np.float64).reshape(3)
    quat = np.asarray(quat, dtype=np.float64).reshape(4)
    if xyz.size != 3 or quat.size != 4:
        return
    sim = session.sim
    assert sim.data is not None and sim.model is not None
    sim.data.qpos[0:3] = xyz
    sim.data.qpos[3:7] = quat
    sim.data.qvel[:] = 0.0
    mujoco.mj_forward(sim.model, sim.data)


def open_session(config_path: Path, package_root: Path) -> Session:
    _ensure_wm_mujoco(package_root)
    from wm_mujoco.controller import Controller, HoldQStandPolicy
    from wm_mujoco.joint_map import JointMap
    from wm_mujoco.sim_env import SimEnv

    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sim = SimEnv(cfg, root=package_root)
    sim.open()
    joints = JointMap(sim.model, cfg["joint_map"])
    stand = HoldQStandPolicy(sim.model, cfg["stand"])
    control = Controller(cfg, joints, stand, sim.model)
    return Session(sim, joints, control, stand, cfg, package_root)


def reset(session: Session, *, pin_base: bool = True) -> np.ndarray:
    session.sim.reset()
    _apply_spawn_from_yaml(session)
    if pin_base:
        session.sim.pin_floating_base(True)
    state = session.sim.read_state()
    session.stand.capture_stand(state)
    q16 = session.joints.read_wm_state(state.qpos)
    session.control.hold_q16(q16)
    return q16.copy()