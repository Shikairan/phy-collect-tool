#!/usr/bin/env python3
from __future__ import annotations

import math
import shutil
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
for p in (ROOT, SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

PACKAGE_ROOT = Path("/home/data/wm-dex1/wm-dex1-mujoco")
CONFIG_PATH = ROOT / "configs/empty_g1_33dof.yaml"
OUT_DIR = ROOT / "episodes/empty_reach"

# 世界系米，8 点极大间隔（相邻目标约 20–35 cm），方便演示摆臂幅度
TARGETS = [
    [-0.013, 0.231, 0.679],
    [-0.193, 0.451, 0.879],
    [0.167, 0.451, 0.879],
    [-0.193, 0.151, 0.879],
    [0.167, 0.151, 0.879],
    [-0.033, 0.318, 0.879],
    [0.167, 0.318, 0.701],
    [-0.193, 0.284, 0.736],
]
TARGET_BODIES = [f"target_p{i}" for i in range(1, len(TARGETS) + 1)]
STEP_M = 0.018
DWELL_S = 0.55
REACH_TOL = 0.06
FK_POS_TOL = 0.005
POS_FAIL = 0.13
W_TRANS = 50.0
W_ROT = 9.0
W_REG = 0.02
W_SMOOTH = 0.1
IPOPT_MAX_ITER = 80
IPOPT_TOL = 1e-6

from collect.arm_ik import ArmIK, IkFailed  # noqa: E402
from collect.body_pose import body_pose, gripper_center, set_body_pos  # noqa: E402
from collect.execute import Executor  # noqa: E402
from collect.pose_path import LinearPosePath  # noqa: E402
from collect.session import open_session, reset  # noqa: E402
from collect.trajectory import Keypoint, _make_T, compute  # noqa: E402
from overlay import draw_target_overlay  # noqa: E402
from run_collect import _check_ee_agree  # noqa: E402


def _keypoint_row_indices(
    keypoints: list[Keypoint],
    keypoints_T: list[np.ndarray],
    path: LinearPosePath,
    step_m: float,
) -> list[int]:
    indices = [0]
    offset = 0
    for i in range(len(keypoints) - 1):
        seg = path.sample([keypoints_T[i], keypoints_T[i + 1]], step_m)
        offset += len(seg) - 1
        indices.append(offset)
    return indices


def _orientation_pelvis_to_target(
    pelvis_xyz: np.ndarray,
    target_xyz: np.ndarray,
    up: np.ndarray | None = None,
) -> np.ndarray:
    """夹爪 +X 对准从骨盆中心指向目标点的射线。"""
    if up is None:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    o = np.asarray(pelvis_xyz, dtype=np.float64).reshape(3)
    p = np.asarray(target_xyz, dtype=np.float64).reshape(3)
    x = p - o
    n = float(np.linalg.norm(x))
    if n < 1e-9:
        raise ValueError("target coincident with pelvis")
    x = x / n
    y = np.cross(up, x)
    if float(np.linalg.norm(y)) < 1e-8:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        y = np.cross(up, x)
    y = y / np.linalg.norm(y)
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


def _build_keypoints_T(
    keypoints: list[Keypoint],
    frame_pose,
    default_R: np.ndarray | None = None,
) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for kp in keypoints:
        if kp.orientation is not None:
            R = np.asarray(kp.orientation, dtype=np.float64).reshape(3, 3)
        elif default_R is not None:
            R = np.asarray(default_R, dtype=np.float64).reshape(3, 3)
        else:
            raise ValueError(f"keypoint {kp.frame} has no orientation")
        T_frame = np.asarray(frame_pose(kp.frame), dtype=np.float64).reshape(4, 4)
        pos = np.asarray(kp.position, dtype=np.float64).reshape(3)
        p_h = T_frame @ np.array([pos[0], pos[1], pos[2], 1.0], dtype=np.float64)
        out.append(_make_T(R, p_h[:3]))
    return out


def _encode_mp4(frame_paths: list[Path], out_mp4: Path, fps: float) -> None:
    if len(frame_paths) < 2:
        return
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    seq = out_mp4.parent / "_seq"
    if seq.exists():
        shutil.rmtree(seq)
    seq.mkdir(parents=True)
    for i, src in enumerate(frame_paths):
        shutil.copy(src, seq / f"frame_{i:04d}.png")
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        f"{fps:.6f}",
        "-i",
        str(seq / "frame_%04d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    shutil.rmtree(seq, ignore_errors=True)


def main() -> int:
    urdf = PACKAGE_ROOT / "assets/g1_29dof_mode_15_with_dex1_1/g1_29dof_mode_15_with_dex1_1.urdf"
    mesh_dir = urdf.parent
    session = open_session(CONFIG_PATH, PACKAGE_ROOT)
    session.config["camera"]["mjcf_name"] = "debug_left"
    if session.sim.renderer is not None:
        session.sim.renderer.close()
        session.sim.renderer = None
    frame_paths: list[Path] = []
    mp4_path = OUT_DIR / "reach8_left.mp4"
    exit_code = 0

    def _grab_frame(active_kp: int | None) -> None:
        mujoco.mj_forward(session.sim.model, session.sim.data)
        rgb = session.sim.render_rgb().pixels
        cam = session.config["camera"]["mjcf_name"]
        targets = [(f"P{i+1}", np.asarray(t, dtype=np.float64)) for i, t in enumerate(TARGETS)]
        marked = draw_target_overlay(
            rgb,
            session.sim.model,
            session.sim.data,
            cam,
            targets,
            active_index=active_kp,
        )
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUT_DIR / f"frame_{len(frame_paths):06d}.png"
        Image.fromarray(marked, "RGB").save(path)
        frame_paths.append(path)

    try:
        q16 = reset(session, pin_base=True)
        cfg = session.config
        action_dt = float(cfg.get("wm", {}).get("action_dt", 0.0666667))
        g_lim = cfg["limits"]["gripper_motor"]
        g_open = float(g_lim["max"])
        g_closed = float(g_lim["min"])

        for body, xyz in zip(TARGET_BODIES, TARGETS):
            set_body_pos(session.sim, body, np.asarray(xyz, dtype=np.float64))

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

        pelvis_o = body_pose(session.sim, "pelvis")[:3, 3]
        keypoints = [
            Keypoint(
                "left",
                b,
                np.zeros(3),
                "open",
                orientation=_orientation_pelvis_to_target(pelvis_o, np.asarray(t)),
            )
            for b, t in zip(TARGET_BODIES, TARGETS)
        ]
        data = session.sim.data
        keypoints_T = _build_keypoints_T(
            keypoints,
            lambda n: body_pose(session.sim, n),
        )
        path = LinearPosePath()
        ordered_kp_rows = _keypoint_row_indices(keypoints, keypoints_T, path, STEP_M)
        kp_row_to_j = {idx: j for j, idx in enumerate(ordered_kp_rows)}

        try:
            q16_list = compute(
                keypoints,
                data=data,
                ik_active=ik_left,
                ik_idle=ik_right,
                q16_seed=q16,
                frame_pose=lambda n: body_pose(session.sim, n),
                path=path,
                step_m=STEP_M,
                gripper_open=g_open,
                gripper_closed=g_closed,
            )
        except IkFailed as e:
            print(f"IK failed: {e}", file=sys.stderr)
            return 1

        executor = Executor(session)
        executor.reset_interp()
        dwell_n = max(1, int(math.ceil(DWELL_S / action_dt)))
        reach_errors: list[float] = []

        _grab_frame(active_kp=0)

        for ki, row in enumerate(q16_list):
            active = kp_row_to_j.get(ki)
            executor.step_action(row, action_dt)
            _grab_frame(active_kp=active)
            if ki not in kp_row_to_j:
                continue
            j = kp_row_to_j[ki]
            for _ in range(dwell_n - 1):
                executor.step_action(row, action_dt)
                _grab_frame(active_kp=j)
            ee_k = gripper_center(session.sim, "left")
            tgt = np.asarray(TARGETS[j], dtype=np.float64)
            err = float(np.linalg.norm(ee_k - tgt))
            reach_errors.append(err)
            print(f"after dwell P{j+1}: ee={ee_k} target={tgt} err={err:.4f}")

        if len(reach_errors) != len(TARGETS) or any(e > REACH_TOL for e in reach_errors):
            print(f"reach tolerance exceeded (>{REACH_TOL})", file=sys.stderr)
            exit_code = 1

        fps = max(1.0, 1.0 / action_dt)
        _encode_mp4(frame_paths, mp4_path, fps)
        print(f"wrote {mp4_path} frames={len(frame_paths)}")
        return exit_code
    finally:
        session.sim.close()


if __name__ == "__main__":
    raise SystemExit(main())