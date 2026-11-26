from __future__ import annotations

from collections.abc import Mapping, Sequence

import mujoco
import numpy as np

from collect.body_pose import body_id, body_pose, set_body_pos


def catalog_names(catalog: Sequence[dict] | Sequence[str]) -> list[str]:
    names: list[str] = []
    for item in catalog:
        if isinstance(item, str):
            names.append(item)
        else:
            names.append(str(item["name"]))
    return names


def catalog_positions(catalog: Sequence[dict] | Sequence[str]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for item in catalog:
        if isinstance(item, dict) and "pos" in item:
            out[str(item["name"])] = np.asarray(item["pos"], dtype=np.float64).reshape(3)
    return out


def catalog_quats(catalog: Sequence[dict] | Sequence[str]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for item in catalog:
        if isinstance(item, dict) and "quat_wxyz" in item:
            out[str(item["name"])] = np.asarray(item["quat_wxyz"], dtype=np.float64).reshape(4)
    return out


def extra_key_qpos(catalog: Sequence[dict] | Sequence[str]) -> list[float]:
    """7-DoF packs for catalog entries that declare quat_wxyz (scene freejoints)."""
    extra: list[float] = []
    for item in catalog:
        if not isinstance(item, dict) or "quat_wxyz" not in item:
            continue
        pos = np.asarray(item.get("pos", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
        quat = np.asarray(item["quat_wxyz"], dtype=np.float64).reshape(4)
        extra.extend(pos.tolist())
        extra.extend(quat.tolist())
    return extra


def validate_catalog(sim, names: Sequence[str]) -> None:
    if sim.model is None:
        raise RuntimeError("call open() first")
    for name in names:
        body_id(sim.model, name)


def _free_qadr(model: mujoco.MjModel, name: str) -> int | None:
    bid = body_id(model, name)
    jntadr = int(model.body_jntadr[bid])
    jntnum = int(model.body_jntnum[bid])
    for k in range(jntnum):
        jid = jntadr + k
        if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
            return int(model.jnt_qposadr[jid])
    return None


def apply_catalog_positions(
    sim,
    positions: Mapping[str, np.ndarray],
    quats: Mapping[str, np.ndarray] | None = None,
) -> None:
    if sim.model is None or sim.data is None:
        raise RuntimeError("call open() first")
    quats = quats or {}
    for name, xyz in positions.items():
        qadr = _free_qadr(sim.model, name)
        xyz = np.asarray(xyz, dtype=np.float64).reshape(3)
        if qadr is not None:
            sim.data.qpos[qadr : qadr + 3] = xyz
            quat = quats.get(name)
            if quat is None:
                quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            sim.data.qpos[qadr + 3 : qadr + 7] = np.asarray(quat, dtype=np.float64).reshape(4)
        else:
            set_body_pos(sim, name, xyz)
    mujoco.mj_forward(sim.model, sim.data)


def frame_pose(session, name: str) -> np.ndarray:
    if name not in session.scene.catalog:
        raise KeyError(name)
    return body_pose(session.sim, name)
