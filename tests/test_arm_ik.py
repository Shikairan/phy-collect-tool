import numpy as np
import pytest

from collect.arm_ik import ArmIK, IkFailed
from collect.body_pose import gripper_center
from collect.session import open_session, reset

PACKAGE_ROOT = __import__("pathlib").Path("/home/data/wm-dex1/wm-dex1-mujoco")
CONFIG = PACKAGE_ROOT / "config_kitchen.yaml"
URDF = PACKAGE_ROOT / "assets/g1_29dof_mode_15_with_dex1_1/g1_29dof_mode_15_with_dex1_1.urdf"

IK_KW = dict(
    pos_fail=0.02,
    w_trans=50.0,
    w_rot=1.0,
    w_reg=0.02,
    w_smooth=0.1,
    ipopt_max_iter=50,
    ipopt_tol=1e-6,
)


@pytest.fixture(scope="module")
def kitchen_ik():
    session = open_session(CONFIG, PACKAGE_ROOT)
    reset(session)
    mesh = URDF.parent
    ik_l = ArmIK(URDF, mesh, session.joints, "left", **IK_KW)
    ik_r = ArmIK(URDF, mesh, session.joints, "right", **IK_KW)
    yield session, ik_l, ik_r
    session.sim.close()


def test_reduced_nq(kitchen_ik):
    _, ik_l, _ = kitchen_ik
    assert ik_l.reduced.model.nq == 7


def test_fk_agrees_with_mujoco(kitchen_ik):
    session, ik_l, ik_r = kitchen_ik
    data = session.sim.data
    for ik, arm in ((ik_l, "left"), (ik_r, "right")):
        p1 = ik.fk(data)[:3, 3]
        p2 = gripper_center(session.sim, arm)
        assert np.linalg.norm(p1 - p2) < 0.005


def test_solve_small_offset_unchanged_qpos(kitchen_ik):
    session, ik_l, _ = kitchen_ik
    data = session.sim.data
    qpos_before = np.array(data.qpos, copy=True)
    T0 = ik_l.fk(data)
    T_tgt = T0.copy()
    T_tgt[:3, 3] += np.array([0.02, 0.0, 0.0])
    seed = session.joints.read_wm_state(data.qpos)[:7]
    q7 = ik_l.solve(data, T_tgt, seed)
    assert q7.shape == (7,)
    T_p = np.linalg.inv(ik_l._T_world_pelvis(data)) @ T_tgt
    err = float(np.linalg.norm(ik_l._fk_pelvis(q7)[:3, 3] - T_p[:3, 3]))
    assert err < 0.02
    assert np.allclose(data.qpos, qpos_before)


def test_unreachable_raises(kitchen_ik):
    session, ik_l, _ = kitchen_ik
    data = session.sim.data
    T0 = ik_l.fk(data)
    T_far = T0.copy()
    T_far[0, 3] += 5.0
    seed = session.joints.read_wm_state(data.qpos)[:7]
    with pytest.raises(IkFailed):
        ik_l.solve(data, T_far, seed)