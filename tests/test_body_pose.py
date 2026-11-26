import numpy as np
import pytest

from collect.body_pose import body_pose, set_body_pos
from collect.session import open_session, reset

PACKAGE_ROOT = __import__("pathlib").Path("/home/data/wm-dex1/wm-dex1-mujoco")
CONFIG = PACKAGE_ROOT / "config_kitchen.yaml"


def test_body_pose_shape_and_unknown():
    session = open_session(CONFIG, PACKAGE_ROOT)
    try:
        reset(session)
        T = body_pose(session.sim, "thor_actor_61")
        assert T.shape == (4, 4)
        assert np.allclose(T[3], [0, 0, 0, 1])
        with pytest.raises(KeyError):
            body_pose(session.sim, "no_such_body_xyz")
    finally:
        session.sim.close()


def test_set_body_pos_and_reset():
    session = open_session(CONFIG, PACKAGE_ROOT)
    try:
        reset(session)
        xyz = np.array([1.0, -4.0, 0.91])
        set_body_pos(session.sim, "thor_actor_61", xyz)
        T = body_pose(session.sim, "thor_actor_61")
        pos = T[:3, 3]
        assert np.allclose(pos[:2], xyz[:2], atol=1e-3)
        assert abs(pos[2] - xyz[2]) < 0.02
        session.sim.reset()
    finally:
        session.sim.close()