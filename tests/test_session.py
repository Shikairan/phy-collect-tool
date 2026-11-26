import numpy as np

from collect.body_pose import body_pose
from collect.session import reset
from tests.conftest import CHAINS


def test_open_and_reset(session):
    assert session.sim.model.nu == 33
    assert session.control._traj_interp is True
    q16 = reset(session, chains=CHAINS)
    assert q16.shape == (16,)
    pelvis = body_pose(session.sim, "pelvis")
    assert np.allclose(pelvis[:3, 3], [0.0, 0.0, 0.793], atol=0.02)
    body_pose(session.sim, "target_p1")
