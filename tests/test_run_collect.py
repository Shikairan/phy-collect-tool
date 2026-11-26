import numpy as np
import pytest

PACKAGE_ROOT = __import__("pathlib").Path("/home/data/wm-dex1/wm-dex1-mujoco")
CONFIG = PACKAGE_ROOT / "config_kitchen.yaml"
URDF = PACKAGE_ROOT / "assets/g1_29dof_mode_15_with_dex1_1/g1_29dof_mode_15_with_dex1_1.urdf"

# import script helpers
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def test_first_segment():
    from run_collect import _first_segment

    kps = _first_segment("thor_actor_61")
    assert len(kps) == 3
    assert np.allclose(kps[0].position, kps[1].position)
    assert kps[0].gripper == "open"
    assert kps[1].gripper == "close"


def test_check_ee_agree(session):
    from collect.arm_ik import ArmIK
    from run_collect import _check_ee_agree, FK_POS_TOL

    mesh = URDF.parent
    ik_kw = dict(
        pos_fail=0.02,
        w_trans=50.0,
        w_rot=1.0,
        w_reg=0.02,
        w_smooth=0.1,
        ipopt_max_iter=50,
        ipopt_tol=1e-6,
    )
    ik_l = ArmIK(URDF, mesh, session.joints, "left", **ik_kw)
    ik_r = ArmIK(URDF, mesh, session.joints, "right", **ik_kw)
    _check_ee_agree(session, ik_l, ik_r, FK_POS_TOL)