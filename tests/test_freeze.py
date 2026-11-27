import numpy as np

from collect.execute import Executor
from collect.session import reset
from tests.conftest import CHAINS


def _qpos_adr(session, joint_name: str) -> int:
    import mujoco

    jid = mujoco.mj_name2id(session.sim.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    return int(session.sim.model.jnt_qposadr[jid])


def test_hip_frozen_shoulder_can_move(session):
    q16 = reset(session, chains=CHAINS)
    hip_adr = _qpos_adr(session, "left_hip_pitch_joint")
    sh_adr = _qpos_adr(session, "left_shoulder_pitch_joint")
    hip0 = float(session.sim.data.qpos[hip_adr])
    sh0 = float(session.sim.data.qpos[sh_adr])
    cmd = q16.copy()
    cmd[0] += 0.25
    ex = Executor(session)
    ex.reset_interp()
    ex.step_action(cmd, 0.0666667)
    hip1 = float(session.sim.data.qpos[hip_adr])
    sh1 = float(session.sim.data.qpos[sh_adr])
    assert abs(hip1 - hip0) < 1e-8
    assert abs(sh1 - sh0) > 1e-4


def test_follow_finger_closes_with_master(session):
    q16 = reset(session, chains=CHAINS)
    f1 = _qpos_adr(session, "left_dex1_finger_joint_1")
    f2 = _qpos_adr(session, "left_dex1_finger_joint_2")
    q1_0 = float(session.sim.data.qpos[f1])
    q2_0 = float(session.sim.data.qpos[f2])
    cmd = q16.copy()
    cmd[14] = 0.0
    ex = Executor(session)
    ex.reset_interp()
    for _ in range(24):
        ex.step_action(cmd, 0.0666667)
    q1_1 = float(session.sim.data.qpos[f1])
    q2_1 = float(session.sim.data.qpos[f2])
    assert abs(q1_1 - q1_0) > 1e-3
    assert abs(q2_1 - q2_0) > 1e-3
