import numpy as np
import pytest

from collect.catalog import frame_pose
from collect.session import reset
from tests.conftest import CHAINS


def test_catalog_frame_ok(session):
    reset(session, chains=CHAINS)
    T = frame_pose(session, "target_p1")
    assert T.shape == (4, 4)


def test_catalog_unknown_frame(session):
    reset(session, chains=CHAINS)
    with pytest.raises(KeyError):
        frame_pose(session, "thor_actor_61")
