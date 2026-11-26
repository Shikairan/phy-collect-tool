from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from collect.body_pose import body_pose
from collect.catalog import frame_pose
from collect.execute import Executor
from collect.session import open_session, reset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_table_mug_poke import CHAINS, SESSION_YAML, WM_ROOT, poke_actions  # noqa: E402


@pytest.fixture()
def table_session():
    session = open_session(SESSION_YAML, WM_ROOT)
    yield session
    session.close()


def _count_body(model, name: str) -> int:
    n = 0
    for i in range(model.nbody):
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) == name:
            n += 1
    return n


def _qpos_adr(session, joint_name: str) -> int:
    jid = mujoco.mj_name2id(session.sim.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    return int(session.sim.model.jnt_qposadr[jid])


def test_compose_unique_bodies(table_session):
    model = table_session.sim.model
    for name in ("pelvis", "table", "mug"):
        assert _count_body(model, name) == 1
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "mug_freejoint") >= 0


def test_catalog_mug_frame(table_session):
    reset(table_session, chains=CHAINS)
    T = frame_pose(table_session, "mug")
    assert T.shape == (4, 4)
    assert np.linalg.norm(T[:3, 3] - np.array([-0.10, 0.42, 0.74])) < 0.03


def test_hip_frozen_table_static(table_session):
    q16 = reset(table_session, chains=CHAINS)
    hip_adr = _qpos_adr(table_session, "left_hip_pitch_joint")
    hip0 = float(table_session.sim.data.qpos[hip_adr])
    table0 = body_pose(table_session.sim, "table")[:3, 3].copy()
    cmd = q16.copy()
    cmd[0] += 0.25
    ex = Executor(table_session)
    ex.reset_interp()
    ex.step_action(cmd, 0.0666667)
    hip1 = float(table_session.sim.data.qpos[hip_adr])
    table1 = body_pose(table_session.sim, "table")[:3, 3]
    assert abs(hip1 - hip0) < 1e-8
    assert np.linalg.norm(table1 - table0) < 1e-8


def test_poke_moves_mug(table_session):
    reset(table_session, chains=CHAINS)
    table0 = body_pose(table_session.sim, "table")[:3, 3].copy()
    mug0 = body_pose(table_session.sim, "mug")[:3, 3].copy()
    actions = poke_actions(table_session)
    assert actions.shape[1] == 16
    mug0 = body_pose(table_session.sim, "mug")[:3, 3].copy()
    ex = Executor(table_session)
    ex.reset_interp()
    ex.run_commands(actions, float(table_session.robot.action_dt))
    mug1 = body_pose(table_session.sim, "mug")[:3, 3]
    table1 = body_pose(table_session.sim, "table")[:3, 3]
    assert np.linalg.norm(table1 - table0) < 1e-6
    assert float(np.linalg.norm((mug1 - mug0)[:2])) > 0.01


def test_poke_render_optional(table_session):
    reset(table_session, chains=CHAINS)
    table_session.config["camera"]["mjcf_name"] = "debug_left"
    if table_session.sim.renderer is not None:
        table_session.sim.renderer.close()
        table_session.sim.renderer = None
    try:
        img = table_session.sim.render_rgb()
    except RuntimeError as exc:
        if "GL" in str(exc):
            pytest.skip("no MuJoCo GL backend for render")
        raise
    assert img.pixels.shape[0] == 480
    out = ROOT / "episodes/table_mug_poke"
    out.mkdir(parents=True, exist_ok=True)
    from PIL import Image

    Image.fromarray(img.pixels, "RGB").save(out / "test_debug_left.png")
