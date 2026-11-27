from __future__ import annotations

from collections.abc import Mapping, Sequence

import mujoco
import numpy as np


class FreezeState:
    def __init__(self) -> None:
        self.qpos0: np.ndarray | None = None
        self.frozen_qadr: np.ndarray | None = None
        self.frozen_dadr: np.ndarray | None = None
        self.hold_ctrl: np.ndarray | None = None
        self.free_act: np.ndarray | None = None
        self.attached = False


def wrap(sim) -> None:
    if getattr(sim, "_collect_freeze_wrapped", False):
        return
    if getattr(sim, "_collect_freeze", None) is None:
        sim._collect_freeze = FreezeState()
    state: FreezeState = sim._collect_freeze
    orig = sim.step

    def stepped(ctrl: np.ndarray):
        ctrl = np.asarray(ctrl, dtype=np.float64).reshape(-1)
        if state.attached and state.hold_ctrl is not None and state.free_act is not None:
            mixed = np.array(state.hold_ctrl, dtype=np.float64, copy=True)
            mixed[state.free_act] = ctrl[state.free_act]
            ctrl = mixed
        st = orig(ctrl)
        if state.attached and state.qpos0 is not None and sim.data is not None and sim.model is not None:
            if state.frozen_qadr is not None:
                sim.data.qpos[state.frozen_qadr] = state.qpos0[state.frozen_qadr]
            if state.frozen_dadr is not None:
                sim.data.qvel[state.frozen_dadr] = 0.0
            mujoco.mj_forward(sim.model, sim.data)
            return sim.read_state()
        return st

    sim.step = stepped  # type: ignore[method-assign]
    sim._collect_freeze_wrapped = True


def attach(
    sim,
    *,
    free_joint_names: Sequence[str],
    follow_actuators: Mapping[str, str] | None = None,
    lock_floating_base: bool = True,
) -> None:
    if sim.model is None or sim.data is None:
        raise RuntimeError("call open() first")
    wrap(sim)
    state: FreezeState = sim._collect_freeze
    model = sim.model
    free_j = set(free_joint_names)
    follow = follow_actuators or {}
    for slave_name, master_name in follow.items():
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, str(slave_name))
        mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, str(master_name))
        if sid < 0 or mid < 0:
            continue
        master_jid = int(model.actuator_trnid[mid, 0])
        master_jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, master_jid) or ""
        if master_jname not in free_j:
            continue
        slave_jid = int(model.actuator_trnid[sid, 0])
        slave_jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, slave_jid) or ""
        if slave_jname:
            free_j.add(slave_jname)
    frozen_q: list[int] = []
    frozen_d: list[int] = []
    if lock_floating_base:
        frozen_q.extend(range(7))
        frozen_d.extend(range(6))
    for jid in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        jtype = int(model.jnt_type[jid])
        if jtype == int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        if name in free_j:
            continue
        qadr = int(model.jnt_qposadr[jid])
        dadr = int(model.jnt_dofadr[jid])
        if jid + 1 < model.njnt:
            nq = int(model.jnt_qposadr[jid + 1] - qadr)
            nv = int(model.jnt_dofadr[jid + 1] - dadr)
        else:
            nq = int(model.nq - qadr)
            nv = int(model.nv - dadr)
        frozen_q.extend(range(qadr, qadr + nq))
        frozen_d.extend(range(dadr, dadr + nv))

    free_act: set[int] = set()
    for jname in free_j:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid < 0:
            continue
        for aid in range(model.nu):
            if int(model.actuator_trnid[aid, 0]) == jid:
                free_act.add(aid)

    hold = np.zeros(model.nu, dtype=np.float64)
    for aid in range(model.nu):
        jid = int(model.actuator_trnid[aid, 0])
        if jid < 0:
            continue
        qadr = int(model.jnt_qposadr[jid])
        hold[aid] = float(sim.data.qpos[qadr])

    state.qpos0 = np.array(sim.data.qpos, dtype=np.float64, copy=True)
    state.frozen_qadr = np.array(sorted(set(frozen_q)), dtype=int)
    state.frozen_dadr = np.array(sorted(set(frozen_d)), dtype=int)
    state.hold_ctrl = hold
    state.free_act = np.array(sorted(free_act), dtype=int)
    state.attached = True
