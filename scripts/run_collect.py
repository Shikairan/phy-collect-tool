#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# 占位：看完第一条轨迹再调
STEP_M = 0.01
Z_APPROACH = 0.02
Z_LIFT = 0.04
FK_POS_TOL = 0.005
POS_FAIL = 0.02
W_TRANS = 50.0
W_ROT = 1.0
W_REG = 0.02
W_SMOOTH = 0.1
IPOPT_MAX_ITER = 50
IPOPT_TOL = 1e-6

PACKAGE_ROOT = Path("/home/data/wm-dex1/wm-dex1-mujoco")
CONFIG_PATH = PACKAGE_ROOT / "config_kitchen.yaml"
EPISODES_ROOT = Path("/home/data/mujoco-collect-tool/episodes")
INSTRUCTION = "Pack white cup into box."

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from collect.arm_ik import ArmIK, IkFailed  # noqa: E402
from collect.body_pose import body_pose, gripper_center  # noqa: E402
from collect.execute import Executor  # noqa: E402
from collect.pose_path import LinearPosePath  # noqa: E402
from collect.record import EpisodeBuffer  # noqa: E402
from collect.session import open_session, reset  # noqa: E402
from collect.trajectory import Keypoint, compute  # noqa: E402


def _check_ee_agree(session, ik_left, ik_right, pos_tol: float) -> None:
    data = session.sim.data
    pairs = (
        (ik_left, "left"),
        (ik_right, "right"),
    )
    for ik, arm in pairs:
        p_pin = ik.fk(data)[:3, 3]
        p_mj = gripper_center(session.sim, arm)
        err = float(np.linalg.norm(p_pin - p_mj))
        if err > pos_tol:
            raise SystemExit(
                f"EE mismatch {arm}: pin={p_pin} mj={p_mj} err={err:.4f} > {pos_tol}"
            )


def _first_segment(mug_body: str) -> list[Keypoint]:
    p = np.array([0.0, 0.0, Z_APPROACH], dtype=np.float64)
    p_lift = np.array([0.0, 0.0, Z_APPROACH + Z_LIFT], dtype=np.float64)
    return [
        Keypoint("left", mug_body, p, "open"),
        Keypoint("left", mug_body, p.copy(), "close"),
        Keypoint("left", mug_body, p_lift, "close"),
    ]


def main() -> int:
    urdf = PACKAGE_ROOT / "assets/g1_29dof_mode_15_with_dex1_1/g1_29dof_mode_15_with_dex1_1.urdf"
    mesh_dir = urdf.parent
    session = open_session(CONFIG_PATH, PACKAGE_ROOT)
    try:
        q16 = reset(session, pin_base=True)
        cfg = session.config
        action_dt = float(cfg.get("wm", {}).get("action_dt", 0.0666667))
        g_lim = cfg["limits"]["gripper_motor"]
        g_open = float(g_lim["max"])
        g_closed = float(g_lim["min"])
        mug = cfg["kitchen"]["mug_body"]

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

        keypoints = _first_segment(mug)
        try:
            q16_list = compute(
                keypoints,
                data=session.sim.data,
                ik_active=ik_left,
                ik_idle=ik_right,
                q16_seed=q16,
                frame_pose=lambda n: body_pose(session.sim, n),
                path=LinearPosePath(),
                step_m=STEP_M,
                gripper_open=g_open,
                gripper_closed=g_closed,
            )
        except IkFailed as e:
            print(f"IK failed: {e}", file=sys.stderr)
            return 1

        executor = Executor(session)
        executor.reset_interp()
        buf = EpisodeBuffer(INSTRUCTION, action_dt)
        for row in q16_list:
            executor.step_action(row, action_dt)
            buf.capture(session.sim, session.joints, action=row)

        episode_dir = EPISODES_ROOT / "episode_000"
        meta = {
            "mug_body": mug,
            "N": int(q16_list.shape[0]),
            "step_m": STEP_M,
            "judged": False,
        }
        buf.save(episode_dir, meta)
        print(f"saved {episode_dir}")
        return 0
    finally:
        session.sim.close()


if __name__ == "__main__":
    raise SystemExit(main())