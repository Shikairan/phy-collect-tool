from __future__ import annotations

import inspect
from pathlib import Path

import mujoco
import numpy as np
import pytest

from collect.body_pose import body_id, body_pose
from collect.catalog import apply_catalog_positions
from collect.round_env import RoundEnv, _free_qadr

ROOT = Path(__file__).resolve().parents[1]
ROUND_YAML = ROOT / "configs/rounds/table_mug.yaml"
WM_ROOT = Path("/home/data/wm-dex1/wm-dex1-mujoco")
SRC = ROOT / "collect/round_env.py"


@pytest.fixture()
def env():
    e = RoundEnv(ROUND_YAML, seed=0, wm_root=WM_ROOT)
    yield e
    e.close()


def _geom_rgba(session, name: str) -> np.ndarray:
    gid = mujoco.mj_name2id(session.sim.model, mujoco.mjtObj.mjOBJ_GEOM, name)
    return np.array(session.sim.model.geom_rgba[gid], dtype=np.float64, copy=True)


def _mug_qpos(session) -> np.ndarray:
    qadr = _free_qadr(session.sim.model, "mug")
    return np.array(session.sim.data.qpos[qadr : qadr + 7], dtype=np.float64, copy=True)


def _spot_xy(session) -> np.ndarray:
    bid = body_id(session.sim.model, "place_spot")
    return np.array(session.sim.data.xpos[bid][:2], dtype=np.float64, copy=True)


def _qpos_joint(session, joint_name: str) -> float:
    jid = mujoco.mj_name2id(session.sim.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    adr = int(session.sim.model.jnt_qposadr[jid])
    return float(session.sim.data.qpos[adr])


def test_reset_no_arm_kw():
    assert "arm" not in inspect.signature(RoundEnv.reset).parameters


def test_no_executor_import():
    src = SRC.read_text(encoding="utf-8")
    assert "Executor" not in src
    assert "from collect.trajectory" not in src
    assert "from collect.execute" not in src


def test_one_session(env):
    env.reset()
    sid = id(env.session.sim)
    env.reset()
    assert id(env.session.sim) == sid


def test_two_resets_differ(env):
    env.reset()
    q0 = _mug_qpos(env.session)
    s0 = _spot_xy(env.session)
    c0 = _geom_rgba(env.session, "table_top")
    m0 = _geom_rgba(env.session, "mug_cyl_visual")
    env.reset()
    q1 = _mug_qpos(env.session)
    s1 = _spot_xy(env.session)
    c1 = _geom_rgba(env.session, "table_top")
    m1 = _geom_rgba(env.session, "mug_cyl_visual")
    pose_diff = (not np.allclose(q0, q1, atol=1e-8)) or (not np.allclose(s0, s1, atol=1e-8))
    color_diff = (not np.allclose(c0, c1, atol=1e-8)) or (not np.allclose(m0, m1, atol=1e-8))
    assert pose_diff and color_diff


def test_seed_reproducible():
    a = RoundEnv(ROUND_YAML, seed=1, wm_root=WM_ROOT)
    b = RoundEnv(ROUND_YAML, seed=1, wm_root=WM_ROOT)
    try:
        a.reset()
        b.reset()
        assert a.session.chains_active == b.session.chains_active
        assert np.allclose(_mug_qpos(a.session), _mug_qpos(b.session), atol=1e-7)
        assert np.allclose(_spot_xy(a.session), _spot_xy(b.session), atol=1e-7)
        assert np.allclose(
            _geom_rgba(a.session, "table_top"),
            _geom_rgba(b.session, "table_top"),
            atol=1e-7,
        )
        assert np.allclose(
            _geom_rgba(a.session, "mug_cyl_visual"),
            _geom_rgba(b.session, "mug_cyl_visual"),
            atol=1e-7,
        )
    finally:
        a.close()
        b.close()


def test_color_not_leaked(env):
    env.reset()
    first = _geom_rgba(env.session, "mug_cyl_visual")
    env.reset()
    second = _geom_rgba(env.session, "mug_cyl_visual")
    assert np.allclose(second, env._last["mug_rgba"], atol=1e-6)
    assert not np.allclose(first, second, atol=1e-5)
    assert np.allclose(_geom_rgba(env.session, "table_top"), np.array([1.0, 1.0, 1.0, 1.0]))


def test_arm_from_mug_x(env):
    env.reset()
    x = float(env._last["mug_x"])
    chain = env._last["chain"]
    if x < 0.0:
        assert chain == "left_arm_dex1"
        assert env.session.chains_active == ("left_arm_dex1",)
        other = "right_shoulder_pitch_joint"
    else:
        assert chain == "right_arm_dex1"
        assert env.session.chains_active == ("right_arm_dex1",)
        other = "left_shoulder_pitch_joint"
    q0 = _qpos_joint(env.session, other)
    dt = float(env.session.sim.model.opt.timestep)
    st = env.session.sim.read_state()
    q16 = env.session.joints.read_wm_state(st.qpos)
    q16 = q16.copy()
    q16[0] += 0.2
    q16[7] += 0.2
    env.session.control.hold_q16(q16)
    for _ in range(30):
        st = env.session.sim.read_state()
        ctrl, _ = env.session.control.compute(st, dt)
        env.session.sim.step(ctrl)
    q1 = _qpos_joint(env.session, other)
    assert abs(q1 - q0) < 1e-8


def test_overlap_after_settle(env):
    env.reset()
    mug_xy = _spot_xy(env.session)
    qadr = _free_qadr(env.session.sim.model, "mug")
    env.session.sim.data.qpos[qadr : qadr + 2] = mug_xy
    env.session.sim.data.qpos[qadr + 2] = 0.90
    mujoco.mj_forward(env.session.sim.model, env.session.sim.data)
    assert env._spot_overlap()
    assert not env._is_legal()


def test_mug_upright_on_table(env):
    env.reset()
    T = body_pose(env.session.sim, "mug")
    up = T[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    c = float(np.clip(np.dot(up, np.array([0.0, 0.0, 1.0])), -1.0, 1.0))
    tilt = float(np.degrees(np.arccos(c)))
    z = float(T[2, 3])
    assert tilt < 5.0
    assert abs(z - 0.74) < 0.03


def test_fallen_is_legal(env):
    env.reset()
    apply_catalog_positions(
        env.session.sim,
        {"mug": np.array([2.0, 2.0, 0.20])},
        {"mug": np.array([1.0, 0.0, 0.0, 0.0])},
    )
    qadr = _free_qadr(env.session.sim.model, "mug")
    assert float(env.session.sim.data.qpos[qadr + 2]) < 0.74
    assert not env._embedded_in_table()
    assert env._is_legal()
