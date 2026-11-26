from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from collect.body_pose import body_pose, set_body_pos
from collect.session import open_session, reset
from tests.conftest import CHAINS, SESSION_YAML, WM_ROOT

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def empty_session():
    session = open_session(SESSION_YAML, WM_ROOT)
    reset(session, chains=CHAINS)
    yield session
    session.close()


def test_empty_scene_loads(empty_session):
    assert empty_session.sim.model.nu == 33
    for i in range(1, 9):
        body_pose(empty_session.sim, f"target_p{i}")


def test_set_target_marker_pos(empty_session):
    xyz = np.array([0.3, 0.2, 0.95])
    set_body_pos(empty_session.sim, "target_p1", xyz)
    pos = body_pose(empty_session.sim, "target_p1")[:3, 3]
    assert np.linalg.norm(pos[:2] - xyz[:2]) < 1e-3
    assert abs(pos[2] - xyz[2]) < 0.02


def test_debug_side_renders(empty_session):
    import mujoco

    cid = mujoco.mj_name2id(
        empty_session.sim.model, mujoco.mjtObj.mjOBJ_CAMERA, "debug_side"
    )
    assert cid >= 0
    empty_session.config["camera"]["mjcf_name"] = "debug_side"
    if empty_session.sim.renderer is not None:
        empty_session.sim.renderer.close()
        empty_session.sim.renderer = None
    assert empty_session.config["camera"]["height"] == 480
    assert empty_session.config["camera"]["width"] == 640
    try:
        img = empty_session.sim.render_rgb()
        assert img.pixels.shape[0] == 480
        assert img.pixels.shape[1] == 640
    except RuntimeError as exc:
        if "GL" in str(exc):
            pytest.skip("no MuJoCo GL backend for render")
        raise


def test_overlay_projection():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from overlay import world_to_pixel

    session = open_session(SESSION_YAML, WM_ROOT)
    try:
        reset(session, chains=CHAINS)
        import mujoco as mj

        mj.mj_forward(session.sim.model, session.sim.data)
        cam = session.config["camera"]["mjcf_name"]
        w, h = 640, 480
        cam_id = mj.mj_name2id(session.sim.model, mj.mjtObj.mjOBJ_CAMERA, cam)
        cpos = session.sim.data.cam_xpos[cam_id].copy()
        R = session.sim.data.cam_xmat[cam_id].reshape(3, 3)
        front = cpos + R @ np.array([0.0, 0.0, -0.5])
        uv_front = world_to_pixel(session.sim.model, session.sim.data, cam, front, w, h)
        assert uv_front is not None
        behind = cpos + R @ np.array([0.0, 0.0, 0.5])
        assert world_to_pixel(session.sim.model, session.sim.data, cam, behind, w, h) is None
    finally:
        session.close()
