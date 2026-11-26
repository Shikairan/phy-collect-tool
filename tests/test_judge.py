import pytest

from collect.body_pose import body_pose
from collect.judge import lifted
from collect.session import reset


def test_lifted_impossible_min_dz(session):
    reset(session)
    z0 = body_pose(session.sim, "thor_actor_61")[2, 3]
    v = lifted(
        session.sim,
        "thor_actor_61",
        "left_dex1_finger_link_1",
        z0,
        min_dz=1.0,
        max_xy=0.5,
    )
    assert v.ok is False


def test_lifted_loose_xy(session):
    reset(session)
    z0 = body_pose(session.sim, "thor_actor_61")[2, 3]
    v = lifted(
        session.sim,
        "thor_actor_61",
        "left_dex1_finger_link_1",
        z0,
        min_dz=0.0,
        max_xy=10.0,
    )
    assert v.ok is True


def test_unknown_body_keyerror(session):
    reset(session)
    with pytest.raises(KeyError):
        lifted(session.sim, "no_body", "left_dex1_finger_link_1", 0.0, 0.0, 1.0)