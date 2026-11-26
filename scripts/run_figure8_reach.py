#!/usr/bin/env python3
"""左臂世界系竖直面连续「8」字，夹爪 +X 恒指机器人正前方（世界 +X）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
for p in (ROOT, SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

PACKAGE_ROOT = Path("/home/data/wm-dex1/wm-dex1-mujoco")
CONFIG_PATH = ROOT / "configs/empty_g1_33dof.yaml"
OUT_DIR = ROOT / "episodes/empty_reach"
EPISODE_DIR = OUT_DIR / "figure8_ep"
INSTRUCTION = "Draw a figure eight with the left gripper facing forward."

# 大 8 字：固定前伸 x，在 Y–Z 平面摆动
FIG8_CENTER = np.array([0.10, 0.32, 0.84], dtype=np.float64)
FIG8_AMP_Y = 0.20
FIG8_AMP_Z = 0.14
STEP_M = 0.016
LOOPS = 1.0

POS_FAIL = 0.13
W_TRANS = 50.0
W_ROT = 10.0
W_REG = 0.02
W_SMOOTH = 0.1
IPOPT_MAX_ITER = 80
IPOPT_TOL = 1e-6
FK_POS_TOL = 0.005

from collect.arm_ik import ArmIK, IkFailed  # noqa: E402
from collect.execute import Executor  # noqa: E402
from collect.pose_path import FigureEightPosePath  # noqa: E402
from collect.record import EpisodeBuffer  # noqa: E402
from collect.session import open_session, reset  # noqa: E402
from collect.trajectory import compute_dense  # noqa: E402
from run_collect import _check_ee_agree  # noqa: E402


def orientation_forward() -> np.ndarray:
    """夹爪 +X = 世界 +X（正前方），+Y 左，+Z 上。"""
    return np.eye(3, dtype=np.float64)


def main() -> int:
    urdf = PACKAGE_ROOT / "assets/g1_29dof_mode_15_with_dex1_1/g1_29dof_mode_15_with_dex1_1.urdf"
    mesh_dir = urdf.parent
    session = open_session(CONFIG_PATH, PACKAGE_ROOT)
    session.config["camera"]["mjcf_name"] = "debug_left"
    if session.sim.renderer is not None:
        session.sim.renderer.close()
        session.sim.renderer = None

    buf: EpisodeBuffer | None = None
    try:
        q16 = reset(session, pin_base=True)
        cfg = session.config
        action_dt = float(cfg.get("wm", {}).get("action_dt", 0.0666667))
        g_lim = cfg["limits"]["gripper_motor"]
        g_open = float(g_lim["max"])
        g_closed = float(g_lim["min"])

        ik_kw = dict(
            pos_fail=POS_FAIL,
            w_trans=W_TRANS,
            w_rot=W_ROT,
            w_reg=W_REG,
            w_smooth=W_SMOOTH,
            ipopt_max_iter=IPOPT_MAX_ITER,
            ipopt_tol=IPOPT_TOL,
        )
        ik_left = ArmIK(urdf, mesh_dir, session.joints, "left", **ik_kw)
        ik_right = ArmIK(urdf, mesh_dir, session.joints, "right", **ik_kw)

        try:
            _check_ee_agree(session, ik_left, ik_right, FK_POS_TOL)
        except SystemExit as e:
            print(e, file=sys.stderr)
            return 1

        R_fix = orientation_forward()
        path = FigureEightPosePath(
            FIG8_CENTER,
            amp_y=FIG8_AMP_Y,
            amp_z=FIG8_AMP_Z,
        )
        dense_T = path.sample_poses(R_fix, STEP_M, periods=LOOPS)
        print(f"figure-8 poses: {len(dense_T)} step_m={STEP_M}")

        try:
            q16_list = compute_dense(
                dense_T,
                data=session.sim.data,
                ik_active=ik_left,
                ik_idle=ik_right,
                q16_seed=q16,
                arm="left",
                gripper_flag="open",
                gripper_open=g_open,
                gripper_closed=g_closed,
            )
        except IkFailed as e:
            print(f"IK failed: {e}", file=sys.stderr)
            return 1

        buf = EpisodeBuffer(INSTRUCTION, action_dt)
        executor = Executor(session)
        executor.reset_interp()
        for row in q16_list:
            executor.step_action(row, action_dt)
            buf.capture(session.sim, session.joints, action=row)

        meta = {
            "task": "figure8",
            "step_m": STEP_M,
            "judged": False,
            "camera": "debug_left",
            "N_poses": int(q16_list.shape[0]),
            "loops": LOOPS,
        }
        buf.save(EPISODE_DIR, meta)

        action = np.load(EPISODE_DIR / "action.npy")
        state = np.load(EPISODE_DIR / "state.npy")
        t = int(action.shape[0])
        mean_err = float(np.mean(np.abs(action - state)))
        print(f"saved {EPISODE_DIR} T={t} mean|action-state|={mean_err:.6f}")
        return 0
    finally:
        session.sim.close()


if __name__ == "__main__":
    raise SystemExit(main())