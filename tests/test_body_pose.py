import numpy as np
import pytest

from collect.body_pose import body_pose, set_body_pos
from collect.session import reset
from tests.conftest import CHAINS


def test_body_pose_shape_and_unknown(session):
    reset(session, chains=CHAINS)
    T = body_pose(session.sim, "target_p1")
    assert T.shape == (4, 4)
    assert np.allclose(T[3], [0, 0, 0, 1])
    with pytest.raises(KeyError):
        body_pose(session.sim, "no_such_body_xyz")


def test_set_body_pos_and_reset(session):
    reset(session, chains=CHAINS)
    xyz = np.array([0.3, 0.2, 0.91])
    set_body_pos(session.sim, "target_p1", xyz)
    T = body_pose(session.sim, "target_p1")
    pos = T[:3, 3]
    assert np.allclose(pos[:2], xyz[:2], atol=1e-3)
    assert abs(pos[2] - xyz[2]) < 0.02
    session.sim.reset()
