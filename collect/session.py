from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from collect import catalog as catalog_mod
from collect import compose, freeze
from collect.arm_ik import ArmIK

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WM_ROOT = Path("/home/data/wm-dex1/wm-dex1-mujoco")


class NullStand:
    def q_des_for_actuator(self, aid: int):
        del aid
        return None

    def capture_stand(self, state) -> None:
        del state


@dataclass
class ChainSpec:
    name: str
    joints: list[str]
    ee_body: str
    ee_offset: np.ndarray
    gripper: str


@dataclass
class SceneAsset:
    xml_path: Path
    physics_dt: float
    mount_xyz: np.ndarray
    mount_quat_wxyz: np.ndarray
    catalog: list[str]
    catalog_pos: dict[str, np.ndarray]
    catalog_quat: dict[str, np.ndarray]
    cameras: list[str]
    raw: dict


@dataclass
class RobotMode:
    xml_path: Path
    mesh_dir: Path
    urdf_path: Path
    keyframe: str
    root_body: str
    floating_joint: str
    locks: list[str]
    chains: dict[str, ChainSpec]
    record_cfg: dict
    pd: dict
    limits: dict
    follow_actuators: dict
    action_dt: float
    raw: dict


@dataclass
class Session:
    sim: object
    joints: object
    control: object
    scene: SceneAsset
    robot: RobotMode
    chains_active: tuple[str, ...] = ()
    config: dict = field(default_factory=dict)
    package_root: Path = DEFAULT_WM_ROOT
    _tmp_dir: Path | None = None
    stand: object | None = None

    def close(self) -> None:
        if self.sim is not None:
            self.sim.close()
        if self._tmp_dir is not None:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None

    def ik(self, chain_name: str, **ik_kw: Any) -> ArmIK:
        if chain_name not in self.robot.chains:
            raise KeyError(chain_name)
        if not self.chains_active:
            raise RuntimeError("call reset(chains=...) before ik")
        spec = self.robot.chains[chain_name]
        return ArmIK(
            self.robot.urdf_path,
            self.robot.mesh_dir,
            self.joints,
            joint_names=spec.joints,
            name=spec.name,
            **ik_kw,
        )


def _ensure_wm_mujoco(package_root: Path) -> None:
    try:
        import wm_mujoco  # noqa: F401
    except ImportError:
        root = str(package_root.resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
        import wm_mujoco  # noqa: F401


def _resolve_repo_path(p: str | Path, repo_root: Path) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    return (repo_root / path).resolve()


def _load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"expected mapping in {path}")
    return data


def _load_scene(path: Path, repo_root: Path) -> SceneAsset:
    raw = _load_yaml(path)
    mount = raw.get("robot_mount") or {}
    xyz = np.asarray(mount.get("xyz", [0.0, 0.0, 0.793]), dtype=np.float64).reshape(3)
    quat = np.asarray(mount.get("quat_wxyz", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64).reshape(4)
    cat = raw.get("catalog") or []
    return SceneAsset(
        xml_path=_resolve_repo_path(raw["xml_path"], repo_root),
        physics_dt=float(raw.get("physics_dt", 0.002)),
        mount_xyz=xyz,
        mount_quat_wxyz=quat,
        catalog=catalog_mod.catalog_names(cat),
        catalog_pos=catalog_mod.catalog_positions(cat),
        catalog_quat=catalog_mod.catalog_quats(cat),
        cameras=list(raw.get("cameras") or []),
        raw=raw,
    )


def _load_robot(path: Path, repo_root: Path) -> RobotMode:
    raw = _load_yaml(path)
    chains: dict[str, ChainSpec] = {}
    for name, spec in (raw.get("chains") or {}).items():
        chains[name] = ChainSpec(
            name=name,
            joints=list(spec["joints"]),
            ee_body=str(spec["ee_body"]),
            ee_offset=np.asarray(spec.get("ee_offset", [0.073, 0.0, 0.0]), dtype=np.float64),
            gripper=str(spec["gripper"]),
        )
    follow = raw.get("follow_actuators") or (raw.get("pd") or {}).get("follow_actuators") or {}
    return RobotMode(
        xml_path=_resolve_repo_path(raw["xml_path"], repo_root),
        mesh_dir=_resolve_repo_path(raw["mesh_dir"], repo_root),
        urdf_path=_resolve_repo_path(raw["urdf_path"], repo_root),
        keyframe=str(raw.get("keyframe", "stand")),
        root_body=str(raw.get("root_body", "pelvis")),
        floating_joint=str(raw.get("floating_joint", "floating_base_joint")),
        locks=list(raw.get("locks") or []),
        chains=chains,
        record_cfg=dict(raw["record"]),
        pd=dict(raw["pd"]),
        limits=dict(raw.get("limits") or {}),
        follow_actuators=dict(follow),
        action_dt=float(raw.get("action_dt", 0.0666667)),
        raw=raw,
    )


def _validate_mode(model: mujoco.MjModel, robot: RobotMode) -> None:
    record_joints = set()
    for logical in robot.record_cfg["order"]:
        entry = robot.record_cfg["entries"][logical]
        record_joints.add(entry["joint_name"])
    for lock in robot.locks:
        if lock == "floating_base":
            continue
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, lock)
        if jid < 0:
            raise RuntimeError(f"lock joint missing: {lock}")
        if lock in record_joints:
            raise ValueError(f"lock {lock} collides with record layout")
    seen: set[str] = set()
    for spec in robot.chains.values():
        overlap = seen.intersection(spec.joints)
        if overlap:
            raise ValueError(f"chain joints overlap: {overlap}")
        seen.update(spec.joints)
        if spec.gripper not in robot.record_cfg["order"]:
            raise ValueError(f"gripper {spec.gripper} not in record.order")
    if len(robot.record_cfg["order"]) != 16:
        raise ValueError("record.order must have length 16")


def _wm_root(wm_root: Path | None, package_root: Path | None) -> Path:
    if wm_root is not None:
        return Path(wm_root)
    if package_root is not None:
        return Path(package_root)
    env = os.environ.get("WM_MUJOCO_ROOT")
    if env:
        return Path(env)
    return DEFAULT_WM_ROOT


def open_session(
    session_yaml: Path,
    wm_root: Path | None = None,
    *,
    package_root: Path | None = None,
    repo_root: Path | None = None,
) -> Session:
    repo_root = repo_root or REPO_ROOT
    session_yaml = Path(session_yaml)
    if not session_yaml.is_absolute():
        session_yaml = (repo_root / session_yaml).resolve()
    sess_cfg = _load_yaml(session_yaml)
    scene = _load_scene(_resolve_repo_path(sess_cfg["scene"], repo_root), repo_root)
    robot = _load_robot(_resolve_repo_path(sess_cfg["robot"], repo_root), repo_root)
    root = _wm_root(wm_root, package_root)
    _ensure_wm_mujoco(root)
    from wm_mujoco.controller import Controller
    from wm_mujoco.joint_map import JointMap
    from wm_mujoco.sim_env import SimEnv

    extra_q = catalog_mod.extra_key_qpos(scene.raw.get("catalog") or [])
    wrapper, tmp_dir = compose.compose_xml(
        scene.xml_path,
        robot.xml_path,
        robot.mesh_dir,
        extra_key_qpos=extra_q or None,
    )
    camera_name = str(sess_cfg.get("camera") or (scene.cameras[0] if scene.cameras else "debug_left"))
    keyframe = str(sess_cfg.get("keyframe") or robot.keyframe)
    cfg = {
        "sim": {
            "xml_path": str(wrapper),
            "physics_dt": scene.physics_dt,
            "fixed_base": False,
            "keyframe": keyframe,
        },
        "camera": {
            "mjcf_name": camera_name,
            "width": 640,
            "height": 480,
            "wire_color_order": "rgb",
        },
        "joint_map": robot.record_cfg,
        "pd": robot.pd,
        "limits": robot.limits,
        "stand": {"leg_waist_actuators": []},
        "wm": {"action_dt": robot.action_dt},
    }
    sim = SimEnv(cfg, root=root)
    sim.open()
    freeze.wrap(sim)
    joints = JointMap(sim.model, robot.record_cfg)
    stand = NullStand()
    control = Controller(cfg, joints, stand, sim.model)
    catalog_mod.validate_catalog(sim, scene.catalog)
    _validate_mode(sim.model, robot)
    orig_close = sim.close

    def _close() -> None:
        orig_close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    sim.close = _close  # type: ignore[method-assign]
    return Session(
        sim=sim,
        joints=joints,
        control=control,
        scene=scene,
        robot=robot,
        config=cfg,
        package_root=root,
        _tmp_dir=tmp_dir,
        stand=stand,
    )


def _apply_mount(session: Session) -> None:
    sim = session.sim
    assert sim.data is not None
    sim.data.qpos[0:3] = session.scene.mount_xyz
    sim.data.qpos[3:7] = session.scene.mount_quat_wxyz
    sim.data.qvel[:] = 0.0
    mujoco.mj_forward(sim.model, sim.data)


def _parse_chains(session: Session, chains: Sequence[str]) -> tuple[str, ...]:
    if not chains:
        raise ValueError("chains must not be empty")
    names = tuple(chains)
    seen_joints: set[str] = set()
    for name in names:
        if name not in session.robot.chains:
            raise KeyError(name)
        spec = session.robot.chains[name]
        hit = seen_joints.intersection(spec.joints)
        if hit:
            raise ValueError(f"selected chains share joints {hit}")
        seen_joints.update(spec.joints)
    return names


def _gripper_joint(session: Session, logical: str) -> str:
    return str(session.robot.record_cfg["entries"][logical]["joint_name"])


def reset(
    session: Session,
    *,
    chains: Sequence[str] | None = None,
    pin_base: bool = True,
) -> np.ndarray:
    del pin_base
    if chains is None:
        raise ValueError("reset requires chains=[...]")
    session.sim.reset()
    _apply_mount(session)
    catalog_mod.apply_catalog_positions(
        session.sim,
        session.scene.catalog_pos,
        session.scene.catalog_quat,
    )
    active = _parse_chains(session, chains)
    session.chains_active = active
    free_joints: list[str] = []
    for name in active:
        spec = session.robot.chains[name]
        free_joints.extend(spec.joints)
        free_joints.append(_gripper_joint(session, spec.gripper))
    lock_base = "floating_base" in session.robot.locks
    freeze.attach(
        session.sim,
        free_joint_names=free_joints,
        follow_actuators=session.robot.follow_actuators,
        lock_floating_base=lock_base,
    )
    state = session.sim.read_state()
    q16 = session.joints.read_wm_state(state.qpos)
    session.control.hold_q16(q16)
    return q16.copy()
