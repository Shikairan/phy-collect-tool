from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from collect.body_pose import body_id, body_pose  # noqa: E402
from collect.record import EpisodeBuffer  # noqa: E402
from pack_spot import (  # noqa: E402
    CHAIN_ARM,
    opening_from_ee,
    approach_candidates,
    approach_keypoints,
    side_grasp_rotation,
    collision_aabb_center,
    disable_visual_finger_collision,
    configure_grip_mug_friction,
    contact_normal_from_frame,
    grasp_snapshot,
    gripper_close_rows,
    mug_mass_info,
    gripper_motor_for_gap,
    mug_center_local,
    opposite_handle_direction,
    pinch_locals,
    near_rim_direction,
    home_rows,
    load_cfg,
    make_T,
    mug_tilt_deg,
    open_env,
    run_episode,
    sample_height,
    snap_out_of_sector,
    solve_vertical_descent,
    success_ok,
    upright_rotation,
    vertical_descent_targets,
    vertical_deviation,
    _ik_grasp_kw,
    _q16_now,
    _solve_row,
)

CFG = load_cfg(HERE / "pack_spot.yaml")
OUTCOMES = {"skip", "ik_fail", "not_grasped", "success", "fail"}
INSTRUCTION = "Pack the cylinder on the round spot"


def test_source_not_in_collect():
    assert (HERE / "pack_spot.py").is_file()
    assert (HERE / "run_pack_spot.py").is_file()
    assert not (REPO / "collect" / "pack_spot.py").exists()
    assert not (REPO / "collect" / "run_pack_spot.py").exists()


def test_snap_leaves_handle_sector():
    handle = np.array([0.0, -1.0])
    sector = np.radians(35.0)
    on_handle = snap_out_of_sector(handle, handle, sector)
    ang = abs(float(np.degrees(np.arctan2(
        handle[0] * on_handle[1] - handle[1] * on_handle[0],
        handle[0] * on_handle[0] + handle[1] * on_handle[1],
    ))))
    assert abs(ang - 35.0) < 1e-6
    side = snap_out_of_sector(np.array([1.0, 0.0]), handle, sector)
    assert np.allclose(side, np.array([1.0, 0.0]), atol=1e-9)


def test_pinch_is_opposite_the_handle():
    handle_local = np.array([0.0, -1.0, 0.0])
    yaw = np.radians(40.0)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    handle_w = R @ handle_local
    d = opposite_handle_direction(handle_w)
    assert float(np.dot(d, handle_w[:2])) < -0.99
    pinch, _outside = pinch_locals(R, d, 0.0464, 0.097, 0.08)
    assert np.allclose(pinch[:2], np.array([0.0, 0.0464]), atol=1e-6)


def test_near_rim_stays_on_robot_side():
    mug = np.array([0.0, 0.50])
    pelvis = np.array([0.0, 0.0])
    toward = np.array([0.0, -1.0])
    on_handle = near_rim_direction(mug, pelvis, np.array([0.0, -1.0, 0.0]), 35.0)
    assert float(np.dot(on_handle, toward)) > 0.8
    ang = abs(float(np.degrees(np.arctan2(
        toward[0] * on_handle[1] - toward[1] * on_handle[0],
        toward[0] * on_handle[0] + toward[1] * on_handle[1],
    ))))
    assert abs(ang - 35.0) < 1e-6
    clear = near_rim_direction(mug, pelvis, np.array([1.0, 0.0, 0.0]), 35.0)
    assert np.allclose(clear, toward, atol=1e-8)


def test_approach_candidates_outside_sector():
    mug = np.array([0.0, 0.5])
    pelvis = np.array([0.0, 0.0])
    handle_w = np.array([0.0, -1.0, 0.0])
    dirs = approach_candidates(mug, pelvis, handle_w, 35.0)
    assert 1 <= len(dirs) <= 3
    handle_xy = np.array([0.0, -1.0])
    for d in dirs:
        ang = abs(float(np.degrees(np.arctan2(
            handle_xy[0] * d[1] - handle_xy[1] * d[0],
            handle_xy[0] * d[0] + handle_xy[1] * d[1],
        ))))
        assert ang + 1e-6 >= 35.0


def test_upright_keeps_handle_yaw():
    tilt = np.radians(20.0)
    c, s = np.cos(tilt), np.sin(tilt)
    R = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    handle_local = np.array([0.0, -1.0, 0.0])
    up_local = np.array([0.0, 0.0, 1.0])
    R_up = upright_rotation(R, handle_local, up_local)
    assert mug_tilt_deg(R_up, up_local) < 1e-6
    handle_src = R @ handle_local
    handle_dst = R_up @ handle_local
    src_xy = handle_src[:2] / np.linalg.norm(handle_src[:2])
    dst_xy = handle_dst[:2] / np.linalg.norm(handle_dst[:2])
    assert np.allclose(src_xy, dst_xy, atol=1e-8)
    assert abs(handle_dst[2]) < 1e-8


def test_sample_height_in_range():
    rng = np.random.default_rng(0)
    for _ in range(200):
        h = sample_height(rng, 0.05, 0.10)
        assert 0.05 <= h <= 0.10


def test_success_predicate():
    up = np.array([0.0, 0.0, 1.0])
    R = np.eye(3)
    p = np.array([0.20, 0.75, 0.74])
    spot = np.array([0.20, 0.75])
    kw = dict(table_z=0.74, xy_tol=0.05, tilt_max_deg=15.0, z_tol=0.02, up_local=up)
    assert success_ok(p, R, spot, **kw)
    assert not success_ok(p + np.array([0.2, 0.0, 0.0]), R, spot, **kw)
    assert not success_ok(p + np.array([0.0, 0.0, 0.05]), R, spot, **kw)
    R_flip = np.diag([1.0, -1.0, -1.0])
    assert not success_ok(p, R_flip, spot, **kw)


def test_straddle_gap_splits_the_wall():
    motor = gripper_motor_for_gap(0.026, 0.0, 5.45)
    q = motor * 0.0087155963 - 0.023
    half = (0.0458 + 2.0 * q) / 2.0
    mid = 0.0464
    inner_face = mid - half
    outer_face = mid + half
    assert inner_face < 0.0416
    assert outer_face > 0.0513
    assert inner_face - 0.016 > 0.0
    assert 0.0 < motor < 5.45


def test_mug_is_axis_aligned_upright_box():
    import mujoco

    env = open_env(CFG, seed=0, repo_root=REPO)
    try:
        session = env.reset()
        model = session.sim.model
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "mug_cyl_collision")
        assert int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_BOX)
        assert np.allclose(model.geom_size[gid, :3], [0.025, 0.025, 0.06], atol=1e-9)
        T = body_pose(session.sim, "mug")
        assert np.allclose(T[:3, :3], np.eye(3), atol=1e-4)
    finally:
        env.close()


def test_pinch_target_is_bottle_center():
    env = open_env(CFG, seed=0, repo_root=REPO)
    try:
        session = env.reset()
        T = body_pose(session.sim, "mug")
        c_w = collision_aabb_center(session.sim, "mug")
        local = mug_center_local(session.sim, T)
        origin = T[:3, 3]
        assert float(np.linalg.norm(c_w[:2] - origin[:2])) < 0.02
        assert 0.04 < float(local[2]) < 0.08
        world = (T @ np.array([local[0], local[1], local[2], 1.0]))[:3]
        assert np.allclose(world, c_w, atol=1e-8)
    finally:
        env.close()


def test_approach_clears_table():
    T_ee = make_T(np.eye(3), np.array([0.10, 0.20, 0.70]))
    T_mug = make_T(np.eye(3), np.array([0.00, 0.45, 0.74]))
    pinch = np.array([0.0, 0.0, 0.055])
    toward = np.array([0.0, -1.0])
    kps = approach_keypoints("right", T_ee, T_mug, pinch, 0.96, toward, 30.0)
    assert max(float(kp.position[2]) for kp in kps) >= 0.96
    assert abs(float(kps[1].position[1]) - float(kps[0].position[1])) > 0.05
    hover, down = kps[2], kps[3]
    assert np.allclose(hover.position[:2], down.position[:2], atol=1e-8)
    assert float(hover.position[2]) > float(down.position[2]) + 0.05
    assert np.allclose(down.position[:2], np.array([0.00, 0.45]), atol=1e-8)
    assert np.allclose(down.position[2], 0.74 + 0.055, atol=1e-8)
    assert np.allclose(down.orientation, side_grasp_rotation("right"), atol=1e-8)
    assert np.allclose(down.orientation[:, 0], np.array([-1.0, 0.0, 0.0]), atol=1e-8)
    kps_l = approach_keypoints("left", T_ee, T_mug, pinch, 0.96, toward, 30.0)
    assert np.allclose(kps_l[3].orientation[:, 0], np.array([1.0, 0.0, 0.0]), atol=1e-8)
    kps_ahead = approach_keypoints(
        "right", T_ee, T_mug, pinch, 0.96, toward, 30.0, grasp_ahead_m=0.047
    )
    assert np.allclose(kps_ahead[3].position, np.array([0.047, 0.45, 0.795]), atol=1e-8)
    kps_ahead_l = approach_keypoints(
        "left", T_ee, T_mug, pinch, 0.96, toward, 30.0, grasp_ahead_m=0.047
    )
    assert np.allclose(kps_ahead_l[3].position, np.array([-0.047, 0.45, 0.795]), atol=1e-8)
    open_r = opening_from_ee(make_T(kps_ahead[3].orientation, kps_ahead[3].position), 0.047)
    assert np.allclose(open_r, np.array([0.00, 0.45, 0.795]), atol=1e-8)
    kps_up = approach_keypoints(
        "right", T_ee, T_mug, pinch, 0.96, toward, 30.0, grasp_ahead_m=0.047, above_m=0.02
    )
    open_up = opening_from_ee(make_T(kps_up[3].orientation, kps_up[3].position), 0.047)
    assert np.allclose(open_up[:2], np.array([0.00, 0.45]), atol=1e-8)
    assert float(open_up[2]) > 0.795


def test_gripper_close_only_moves_active_motor():
    q = np.zeros(16)
    q[15] = 5.45
    g = gripper_motor_for_gap(float(CFG["pinch_gap"]), 0.0, 5.45)
    rows = gripper_close_rows(q, "right", g, 10)
    assert rows.shape == (10, 16)
    assert np.allclose(rows[:, 15], g)
    assert np.allclose(rows[:, :15], 0.0)
    assert 0.0 < g < 5.45


def test_pinch_gap_is_two_centimetres():
    assert float(CFG["pinch_gap"]) == pytest.approx(0.02)


def test_dual_view_hstack_capture():
    env = open_env(CFG, seed=0, repo_root=REPO)
    try:
        session = env.reset()
        session.config["camera"]["mjcf_name"] = "debug_across"
        q16 = _q16_now(session)
        buf = EpisodeBuffer(
            "dual",
            float(session.config["wm"]["action_dt"]),
            second_camera="right_wrist_cam",
        )
        buf.capture(session.sim, session.joints, q16)
        h, w, c = buf._rgb[0].shape
        assert c == 3
        single = session.sim.render_rgb().pixels
        assert w == 2 * int(single.shape[1])
        assert h == int(single.shape[0])
    finally:
        env.close()


def test_contact_normal_from_frame_unit():
    mug = {0}
    frame = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    n_mug = contact_normal_from_frame(0, mug, frame)
    assert np.allclose(n_mug, [1.0, 0.0, 0.0], atol=1e-9)
    n_finger = contact_normal_from_frame(1, mug, frame)
    assert np.allclose(n_finger, [-1.0, 0.0, 0.0], atol=1e-9)


def test_grasp_snapshot_reset_open():
    env = open_env(CFG, seed=0, repo_root=REPO)
    try:
        session = env.reset()
        disable_visual_finger_collision(session.sim)
        up_local = np.asarray(CFG["mug_up_local"], dtype=np.float64)
        mass = mug_mass_info(session.sim)
        assert mass["mug_mass_kg"] > 0.0
        assert mass["mug_weight_n"] > 0.0
        snap = grasp_snapshot(session.sim, "left", up_local)
        json.dumps(snap)
        assert snap["pad1"] is False
        assert snap["pad2"] is False
        assert snap["n1"] == pytest.approx(0.0)
        assert snap["n2"] == pytest.approx(0.0)
        assert snap["c1"] is None
        assert snap["c2"] is None
        assert len(snap["mug_grip"]) == 3
        assert len(snap["mug_up_grip"]) == 3
        assert snap["gap_m"] == pytest.approx(0.09, abs=0.02)
        assert abs(snap["mug_z"] - float(CFG["table_z"])) < 0.08
    finally:
        env.close()


def test_home_interp_idle_frozen():
    q_from = np.zeros(16)
    q_stand = np.linspace(1.0, 2.5, 16)
    rows = home_rows(q_from, q_stand, "left", 0.05)
    idle = list(range(7, 14)) + [15]
    assert np.allclose(rows[:, idle], 0.0)
    assert np.allclose(rows[-1, :7], q_stand[:7])
    assert np.isclose(rows[-1, 14], q_stand[14])
    rows_r = home_rows(q_from, q_stand, "right", 0.05)
    idle_l = list(range(0, 7)) + [14]
    assert np.allclose(rows_r[:, idle_l], 0.0)


def test_grip_mug_sliding_friction_is_four():
    import mujoco

    env = open_env(CFG, seed=0, repo_root=REPO)
    try:
        configure_grip_mug_friction(env.session.sim)
        model = env.session.sim.model
        mug_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "mug_cyl_collision")
        assert mug_gid >= 0
        assert float(model.geom_friction[mug_gid, 0]) == pytest.approx(2.0)
        for finger in (1, 2):
            for arm in ("left", "right"):
                name = f"{arm}_dex1_finger_{finger}_collision"
                pid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
                assert pid >= 0
                assert float(model.geom_friction[pid, 0]) == pytest.approx(4.0)
                assert float(model.geom_friction[pid, 1]) == pytest.approx(4.0)
        r1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_dex1_finger_1_collision")
        slide = spin = None
        for i in range(int(model.npair)):
            g1, g2 = int(model.pair_geom1[i]), int(model.pair_geom2[i])
            if {g1, g2} == {mug_gid, r1}:
                slide = float(model.pair_friction[i, 0])
                spin = float(model.pair_friction[i, 1])
                break
        assert slide == pytest.approx(4.0)
        assert spin == pytest.approx(4.0)
    finally:
        env.close()


def test_visual_finger_geoms_lose_collision():
    env = open_env(CFG, seed=0, repo_root=REPO)
    try:
        session = env.reset()
        n = disable_visual_finger_collision(session.sim)
        assert n == 4
        model = session.sim.model
        for name in (
            "left_dex1_finger_link_1",
            "left_dex1_finger_link_2",
            "right_dex1_finger_link_1",
            "right_dex1_finger_link_2",
        ):
            bid = body_id(model, name)
            saw_visual = False
            saw_col = False
            for i in range(model.ngeom):
                if int(model.geom_bodyid[i]) != bid:
                    continue
                if int(model.geom_group[i]) == 1:
                    saw_visual = True
                    assert int(model.geom_contype[i]) == 0
                    assert int(model.geom_conaffinity[i]) == 0
                if int(model.geom_group[i]) == 3:
                    saw_col = True
                    assert int(model.geom_contype[i]) != 0
            assert saw_visual and saw_col
    finally:
        env.close()


def test_approach_xy_fail_is_one_centimetre():
    assert float(CFG["approach_xy_fail"]) == pytest.approx(0.01)
    assert float(CFG["descent_rot_fail"]) == pytest.approx(0.15)
    assert float(CFG["pinch_gap"]) == pytest.approx(0.02)


def test_vertical_descent_targets_only_change_z():
    R = side_grasp_rotation("right", 0.0, 0.0)
    xy = np.array([0.12, 0.50])
    targets = vertical_descent_targets(xy, 0.96, 0.82, R, 0.02)
    assert len(targets) >= 2
    zs = []
    for T in targets:
        assert np.allclose(T[:2, 3], xy, atol=1e-12)
        assert np.allclose(T[:3, :3], R, atol=1e-12)
        zs.append(float(T[2, 3]))
    assert zs[0] == pytest.approx(0.96)
    assert zs[-1] == pytest.approx(0.82)
    assert all(b < a for a, b in zip(zs, zs[1:]))


def _descent_rows(session, pitch_deg: float, yaw_deg: float):
    chain = session.chains_active[0]
    arm = CHAIN_ARM[chain]
    ik = session.ik(chain, **_ik_grasp_kw(CFG))
    T_mug = body_pose(session.sim, "mug")
    pinch = mug_center_local(session.sim, T_mug)
    kps = approach_keypoints(
        arm,
        ik.fk(session.sim.data),
        T_mug,
        pinch,
        float(CFG["approach_clearance_z"]),
        np.array([0.0, -1.0]),
        float(CFG["wrist_tilt_deg"]),
        pitch_deg,
        yaw_deg,
        float(CFG["ik_to_opening_m"]),
        float(CFG["grasp_above_center_m"]),
    )
    T_hover = make_T(kps[2].orientation, kps[2].position)
    T_pinch = make_T(kps[3].orientation, kps[3].position)
    g_open = float(session.config["limits"]["gripper_motor"]["max"])
    ik.pos_fail = float(CFG["hover_pos_fail"])
    seed = _solve_row(ik, session.sim.data, _q16_now(session), T_hover, arm, g_open)
    c_axis = collision_aabb_center(session.sim, "mug")
    rows = solve_vertical_descent(
        ik,
        session.sim.data,
        seed,
        arm=arm,
        ee_xy=T_pinch[:2, 3],
        z_top=float(T_hover[2, 3]),
        z_bottom=float(T_pinch[2, 3]),
        rotation=T_pinch[:3, :3],
        gripper_value=g_open,
        xy_tol=float(CFG["approach_xy_fail"]),
        rot_tol=float(CFG["descent_rot_fail"]),
        z_tol=float(CFG["descent_z_tol"]),
        pos_fail=float(CFG["ik_grasp"]["pos_fail"]),
        opening_xy=c_axis[:2],
        ahead_m=float(CFG["ik_to_opening_m"]),
        z_step=float(CFG["step_m"]),
    )
    return ik, rows, T_pinch, c_axis


def test_descent_solution_keeps_xy_and_orientation():
    env = open_env(CFG, seed=0, repo_root=REPO)
    try:
        session = env.reset()
        ik, rows, T_pinch, c_axis = _descent_rows(
            session, float(CFG["grasp_pitch_deg"]), float(CFG["grasp_yaw_deg"])
        )
        assert len(rows) >= 2
        xy_tol = float(CFG["approach_xy_fail"])
        rot_tol = float(CFG["descent_rot_fail"])
        zs = []
        for i, row in enumerate(rows):
            xy_err, rot, open_err, z_ee = vertical_deviation(
                ik,
                session.sim.data,
                row,
                T_pinch[:2, 3],
                T_pinch[:3, :3],
                c_axis[:2],
                float(CFG["ik_to_opening_m"]),
            )
            assert xy_err <= xy_tol
            assert open_err <= xy_tol
            assert rot <= rot_tol
            zs.append(z_ee)
            if i == 0:
                continue
            prev = rows[i - 1]
            for alpha in (0.25, 0.5, 0.75):
                mid = (1.0 - alpha) * prev + alpha * row
                m_xy, m_rot, m_open, _m_z = vertical_deviation(
                    ik,
                    session.sim.data,
                    mid,
                    T_pinch[:2, 3],
                    T_pinch[:3, :3],
                    c_axis[:2],
                    float(CFG["ik_to_opening_m"]),
                )
                assert m_xy <= xy_tol
                assert m_open <= xy_tol
                assert m_rot <= rot_tol
        assert zs[-1] < zs[0] - 0.05
        z_band = 2.0 * float(CFG["descent_z_tol"])
        assert all(b <= a + z_band + 1e-9 for a, b in zip(zs, zs[1:]))
    finally:
        env.close()


def test_one_episode_finishes(tmp_path):
    env = open_env(CFG, seed=0, repo_root=REPO)
    rng = np.random.default_rng(0)
    dest = tmp_path / "ep_0000"
    try:
        outcome, info = run_episode(env, CFG, rng, dest)
    finally:
        env.close()
    assert outcome in OUTCOMES
    assert info["outcome"] == outcome
    grasp = info.get("grasp")
    if grasp is not None:
        assert "close_end" in grasp
    assert info.get("mug_mass_kg", 0.0) > 0.0
    assert info.get("mug_weight_n", 0.0) > 0.0
    if outcome == "not_grasped":
        assert info.get("lifted_reason")
        assert grasp is not None
        assert "lift_end" in grasp
        trace = info.get("lift_trace")
        assert isinstance(trace, list) and len(trace) > 0
        row0 = trace[0]
        for key in ("n1", "n2", "mug_z", "mug_grip", "c1", "c2"):
            assert key in row0
        assert info.get("pad_aabb", {}).get("f1")
        c1 = row0.get("c1")
        if isinstance(c1, dict):
            assert "inside" in c1 and "nearest" in c1
    meta = dest / "meta.json"
    if outcome == "success":
        data = json.loads(meta.read_text(encoding="utf-8"))
        assert data["instruction"] == INSTRUCTION
    else:
        assert not meta.exists()
