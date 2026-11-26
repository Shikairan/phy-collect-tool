#!/usr/bin/env python3
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from collect.body_pose import body_pose, gripper_center  # noqa: E402
from collect.catalog import frame_pose  # noqa: E402
from collect.execute import Executor  # noqa: E402
from collect.pose_path import LinearPosePath  # noqa: E402
from collect.session import open_session, reset  # noqa: E402
from collect.trajectory import Keypoint, compute  # noqa: E402

SESSION_YAML = ROOT / "configs/sessions/table_g1.yaml"
WM_ROOT = Path("/home/data/wm-dex1/wm-dex1-mujoco")
OUT_DIR = ROOT / "episodes/table_mug_poke"
CHAINS = ["left_arm_dex1", "right_arm_dex1"]
STEP_M = 0.02
IK_KW = dict(
    pos_fail=0.12,
    w_trans=50.0,
    w_rot=1.0,
    w_reg=0.02,
    w_smooth=0.1,
    ipopt_max_iter=80,
    ipopt_tol=1e-6,
)


def _orientation_pelvis_to_target(pelvis_xyz: np.ndarray, target_xyz: np.ndarray) -> np.ndarray:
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


def poke_actions(session) -> np.ndarray:
    q16 = reset(session, chains=CHAINS)
    g_lim = session.config["limits"]["gripper_motor"]
    g_open = float(g_lim["max"])
    g_closed = float(g_lim["min"])
    ik = session.ik("left_arm_dex1", **IK_KW)
    pelvis = body_pose(session.sim, "pelvis")[:3, 3]
    T_mug = frame_pose(session, "mug")
    mug = T_mug[:3, 3]
    R_mug = T_mug[:3, :3]
    grip = gripper_center(session.sim, "left")
    local0 = R_mug.T @ (grip - mug)
    R = _orientation_pelvis_to_target(pelvis, mug)
    keypoints = [
        Keypoint("left", "mug", local0.copy(), "open", orientation=R),
        Keypoint("left", "mug", np.array([0.0, -0.12, 0.08]), "open", orientation=R),
        Keypoint("left", "mug", np.array([0.0, -0.04, 0.05]), "open", orientation=R),
        Keypoint("left", "mug", np.array([0.0, 0.08, 0.04]), "open", orientation=R),
    ]
    traj = compute(
        keypoints,
        data=session.sim.data,
        ik_active=ik,
        q16_seed=q16,
        frame_pose=lambda n: frame_pose(session, n),
        path=LinearPosePath(),
        step_m=STEP_M,
        gripper_open=g_open,
        gripper_closed=g_closed,
        orientation=R,
    )
    dwell = np.repeat(traj[-1:], 15, axis=0)
    return np.vstack([traj, dwell])


def _encode_mp4(frame_paths: list[Path], out_mp4: Path, fps: float) -> None:
    if len(frame_paths) < 2:
        raise RuntimeError("need at least 2 frames for mp4")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    seq = out_mp4.parent / "_seq"
    if seq.exists():
        shutil.rmtree(seq)
    seq.mkdir(parents=True)
    try:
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
    finally:
        shutil.rmtree(seq, ignore_errors=True)


def main() -> int:
    session = open_session(SESSION_YAML, WM_ROOT)
    cam = "debug_side"
    session.config["camera"]["mjcf_name"] = cam
    if session.sim.renderer is not None:
        session.sim.renderer.close()
        session.sim.renderer = None
    try:
        actions = poke_actions(session)
        mug0 = body_pose(session.sim, "mug")[:3, 3].copy()
        action_dt = float(session.robot.action_dt)
        fps = 1.0 / action_dt
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        frames_dir = OUT_DIR / "frames"
        if frames_dir.exists():
            shutil.rmtree(frames_dir)
        frames_dir.mkdir(parents=True)
        frame_paths: list[Path] = []

        def _grab() -> None:
            mujoco.mj_forward(session.sim.model, session.sim.data)
            rgb = session.sim.render_rgb().pixels
            path = frames_dir / f"frame_{len(frame_paths):04d}.png"
            Image.fromarray(rgb, "RGB").save(path)
            frame_paths.append(path)

        for _ in range(8):
            _grab()
        ex = Executor(session)
        ex.reset_interp()
        for row in actions:
            ex.step_action(row, action_dt)
            _grab()
        mug1 = body_pose(session.sim, "mug")[:3, 3]
        delta = float(np.linalg.norm((mug1 - mug0)[:2]))
        print(f"mug xy displacement {delta:.4f} m  ({mug0} -> {mug1})")
        still = OUT_DIR / "poke_debug_side.png"
        shutil.copy(frame_paths[-1], still)
        mp4 = OUT_DIR / "poke_debug_side.mp4"
        _encode_mp4(frame_paths, mp4, fps)
        print(f"wrote {still}")
        print(f"wrote {mp4}  frames={len(frame_paths)} fps={fps:.2f}")
        return 0 if delta > 0.01 else 1
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
