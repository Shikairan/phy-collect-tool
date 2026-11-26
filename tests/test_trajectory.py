from __future__ import annotations

import numpy as np
import pytest

from collect.arm_ik import IkFailed
from collect.trajectory import Keypoint, _stitch, compute
from collect.pose_path import LinearPosePath

PACKAGE_ROOT = __import__("pathlib").Path("/home/data/wm-dex1/wm-dex1-mujoco")
CONFIG = PACKAGE_ROOT / "config_kitchen.yaml"
URDF = PACKAGE_ROOT / "assets/g1_29dof_mode_15_with_dex1_1/g1_29dof_mode_15_with_dex1_1.urdf"


class FakePath:
    def sample(self, poses, step_m):
        return [np.array(poses[0]), np.array(poses[-1])]


class FakeIK:
    def __init__(self, arm: str, fail_after: int | None = None):
        self.arm = arm
        self._n = 0
        self._fail_after = fail_after

    def fk(self, data):
        T = np.eye(4)
        T[2, 3] = 1.0
        return T

    def solve(self, data, target_T, seed_q):
        self._n += 1
        if self._fail_after is not None and self._n > self._fail_after:
            raise IkFailed(1.0, 1.0, self.arm)
        return np.asarray(seed_q, dtype=np.float64) + 0.01


def test_stitch_gripper_open_close():
    q = np.zeros(7)
    row_open = _stitch(q, q, 5.45, 3.0)
    row_close = _stitch(q + 0.01, q + 0.01, 0.0, 3.0)
    assert row_open.shape == (16,)
    assert row_close.shape == (16,)
    assert row_open[14] == 5.45
    assert row_close[14] == 0.0


def test_compute_aborts_on_ik_failed():
    data = None
    kps = [
        Keypoint("left", "f", np.zeros(3), "open"),
        Keypoint("left", "f", np.zeros(3), "close"),
    ]
    ik_a = FakeIK("left", fail_after=1)
    ik_i = FakeIK("right")
    q16 = np.zeros(16)
    with pytest.raises(IkFailed):
        compute(
            kps,
            data=data,
            ik_active=ik_a,
            ik_idle=ik_i,
            q16_seed=q16,
            frame_pose=lambda n: np.eye(4),
            path=FakePath(),
            step_m=0.01,
            gripper_open=5.45,
            gripper_closed=0.0,
        )


def test_compute_short_kitchen_run():
    from collect.arm_ik import ArmIK
    from collect.body_pose import body_pose
    from collect.session import open_session, reset

    session = open_session(CONFIG, PACKAGE_ROOT)
    try:
        q16 = reset(session)
        data = session.sim.data
        qpos0 = np.array(data.qpos, copy=True)
        ik_kw = dict(
            pos_fail=0.05,
            w_trans=50.0,
            w_rot=1.0,
            w_reg=0.02,
            w_smooth=0.1,
            ipopt_max_iter=50,
            ipopt_tol=1e-6,
        )
        mesh = URDF.parent
        ik_l = ArmIK(URDF, mesh, session.joints, "left", **ik_kw)
        ik_r = ArmIK(URDF, mesh, session.joints, "right", **ik_kw)
        T_pelvis = body_pose(session.sim, "pelvis")
        T_ee = ik_l.fk(data)
        local = np.linalg.inv(T_pelvis) @ T_ee
        p0 = local[:3, 3].copy()
        kps = [
            Keypoint("left", "pelvis", p0, "open"),
            Keypoint("left", "pelvis", p0 + np.array([0.0, 0.0, 0.001]), "close"),
        ]
        out = compute(
            kps,
            data=data,
            ik_active=ik_l,
            ik_idle=ik_r,
            q16_seed=q16,
            frame_pose=lambda n: body_pose(session.sim, n),
            path=LinearPosePath(),
            step_m=0.5,
            gripper_open=5.45,
            gripper_closed=0.0,
        )
        assert out.shape[1] == 16
        assert np.allclose(data.qpos, qpos0)
    finally:
        session.sim.close()