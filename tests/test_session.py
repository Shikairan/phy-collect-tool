import numpy as np

from collect.body_pose import body_pose
from collect.session import open_session, reset

PACKAGE_ROOT = __import__("pathlib").Path("/home/data/wm-dex1/wm-dex1-mujoco")
CONFIG = PACKAGE_ROOT / "config_kitchen.yaml"


def test_open_and_reset(session):
    assert session.sim.model.nu == 33
    assert session.control._traj_interp is True
    q16 = reset(session)
    assert q16.shape == (16,)
    pelvis = body_pose(session.sim, "pelvis")
    assert np.allclose(pelvis[:3, 3], [1.57, -5.30, 0.793], atol=0.02)
    mug = body_pose(session.sim, "thor_actor_61")
    assert abs(mug[2, 3] - 0.90) < 0.05