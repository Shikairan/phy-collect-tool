#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from pack_spot import load_cfg, open_env, run_episode  # noqa: E402

RANK = {"success": 0, "fail": 1, "not_grasped": 1, "ik_fail": 2, "skip": 3, "error": 4}


def _use_debug_across(session, *, width: int = 1280, height: int = 960) -> None:
    session.config["camera"]["mjcf_name"] = "debug_across"
    session.config["camera"]["width"] = int(width)
    session.config["camera"]["height"] = int(height)
    session.sim.model.vis.global_.offwidth = int(width)
    session.sim.model.vis.global_.offheight = int(height)
    if getattr(session.sim, "renderer", None) is not None:
        session.sim.renderer.close()
        session.sim.renderer = None


def _encode_mp4(image_dir: Path, out_mp4: Path, fps: float) -> int:
    frames = sorted(image_dir.glob("*.png"))
    if len(frames) < 2:
        raise RuntimeError(f"need at least 2 frames in {image_dir}")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    seq = out_mp4.parent / f"_seq_{out_mp4.stem}"
    if seq.exists():
        shutil.rmtree(seq)
    seq.mkdir(parents=True)
    try:
        for i, src in enumerate(frames):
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
    return len(frames)


def _rank(outcome: str) -> int:
    return int(RANK.get(outcome, 9))


def _fmt_grasp_row(label: str, snap: dict) -> str:
    return (
        f"  grasp {label}: pad=({snap.get('pad1')},{snap.get('pad2')}) "
        f"n=({snap.get('n1', 0):.2f},{snap.get('n2', 0):.2f})N "
        f"gap_m={snap.get('gap_m', float('nan')):.4f} "
        f"mug_z={snap.get('mug_z', float('nan')):.4f}"
    )


def _local_x(contact: dict | None) -> float | None:
    if not isinstance(contact, dict):
        return None
    loc = contact.get("local")
    if not isinstance(loc, (list, tuple)) or len(loc) < 1:
        return None
    return float(loc[0])


def _mug_grip_vec(snap: dict | None) -> tuple[float, float, float] | None:
    if not isinstance(snap, dict):
        return None
    g = snap.get("mug_grip")
    if not isinstance(g, (list, tuple)) or len(g) < 3:
        return None
    return float(g[0]), float(g[1]), float(g[2])


def _nrm_side_likely(contact: dict | None) -> bool | None:
    if not isinstance(contact, dict):
        return None
    nrm = contact.get("nrm")
    if not isinstance(nrm, (list, tuple)) or len(nrm) < 3:
        return None
    return abs(float(nrm[2])) < 0.5


def _first_unilateral_index(trace: list) -> int | None:
    for i, snap in enumerate(trace):
        if not (snap.get("pad1") and snap.get("pad2")):
            return i
    return None


def _print_grasp_diagnosis(info: dict) -> None:
    mass = info.get("mug_mass_kg")
    weight = info.get("mug_weight_n")
    if mass is not None and weight is not None:
        print(f"  mug mass={float(mass):.5f} kg weight={float(weight):.3f} N")
    grasp = info.get("grasp")
    if isinstance(grasp, dict):
        close = grasp.get("close_end")
        if isinstance(close, dict) and weight is not None:
            n_sum = float(close.get("n1", 0.0)) + float(close.get("n2", 0.0))
            ratio = n_sum / float(weight) if float(weight) > 1e-9 else float("nan")
            print(f"  close_end n_sum={n_sum:.3f} N ({ratio:.2f}x weight)")
        close_snap = grasp.get("close_end")
        mg_close = _mug_grip_vec(close_snap if isinstance(close_snap, dict) else None)
        if mg_close is not None:
            print(
                f"  close_end mug_grip=({mg_close[0]:.4f},{mg_close[1]:.4f},{mg_close[2]:.4f})"
            )
        for key in ("close_end", "lift_end"):
            snap = grasp.get(key)
            if isinstance(snap, dict):
                print(_fmt_grasp_row(key, snap))
    trace = info.get("lift_trace")
    if isinstance(trace, list) and len(trace) > 0:
        first = trace[0]
        last = trace[-1]
        n0 = float(first.get("n1", 0.0)) + float(first.get("n2", 0.0))
        n1 = float(last.get("n1", 0.0)) + float(last.get("n2", 0.0))
        z0 = float(first.get("mug_z", float("nan")))
        z1 = float(last.get("mug_z", float("nan")))
        drop_i = _first_unilateral_index(trace)
        drop_s = "none" if drop_i is None else str(drop_i)
        print(
            f"  lift_trace len={len(trace)} pads_lost_at={drop_s} "
            f"n_sum {n0:.3f}->{n1:.3f} N mug_z {z0:.4f}->{z1:.4f}"
        )
        close_snap = grasp.get("close_end") if isinstance(grasp, dict) else None
        mg0 = _mug_grip_vec(close_snap if isinstance(close_snap, dict) else None)
        if drop_i is not None and mg0 is not None:
            bad = trace[drop_i]
            mg1 = _mug_grip_vec(bad)
            if mg1 is not None:
                dx = mg1[0] - mg0[0]
                dy = mg1[1] - mg0[1]
                dz = mg1[2] - mg0[2]
                print(
                    f"  unilateral@{drop_i} d_mug_grip=({dx:+.4f},{dy:+.4f},{dz:+.4f})"
                )
            for lab, ckey in (("c1", "c1"), ("c2", "c2")):
                c = bad.get(ckey)
                if isinstance(c, dict):
                    print(
                        f"  unilateral@{drop_i} {ckey} nearest={c.get('nearest')} "
                        f"margin_tip={float(c.get('margin_tip', float('nan'))):.4f}"
                    )
                    side = _nrm_side_likely(c)
                    if side is not None:
                        print(
                            f"  unilateral@{drop_i} {ckey} side_grasp={side}"
                        )
        for label, snap in (("lift_f0", first), ("lift_f-1", last)):
            lx1 = _local_x(snap.get("c1"))
            lx2 = _local_x(snap.get("c2"))
            if lx1 is not None or lx2 is not None:
                print(f"  {label} c.local_x=({lx1},{lx2})")
    suspect = info.get("grasp_suspect")
    if suspect:
        print(f"  grasp_suspect: {suspect}")
    reason = info.get("lifted_reason")
    if reason:
        print(f"  lifted_reason: {reason}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack-spot outer-loop video")
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", type=Path, default=HERE / "episodes" / "video")
    parser.add_argument("--cfg", type=Path, default=HERE / "pack_spot.yaml")
    args = parser.parse_args()

    cfg = load_cfg(args.cfg)
    seed = int(cfg["seed"] if args.seed is None else args.seed)
    rng = np.random.default_rng(seed)
    env = open_env(cfg, seed=seed, repo_root=REPO)
    _use_debug_across(env.session)
    fps = 1.0 / float(env.session.config["wm"]["action_dt"])
    out_root = Path(args.out)
    if not out_root.is_absolute():
        out_root = HERE / out_root
    out_root.mkdir(parents=True, exist_ok=True)

    best_mp4: Path | None = None
    best_rank = 99
    try:
        for i in range(int(args.n)):
            tmp = out_root / f"ep_{i:04d}"
            if tmp.exists():
                shutil.rmtree(tmp)
            outcome, info = run_episode(
                env, cfg, rng, tmp, keep=True, dual_view=True
            )
            dest = out_root / f"ep_{i:04d}_{outcome}"
            if dest.exists():
                shutil.rmtree(dest)
            if tmp.exists():
                tmp.rename(dest)
            n_frames = int(info.get("n_frames", 0))
            tilt = float(info.get("tilt_deg", float("nan")))
            arm = info.get("arm", "?")
            print(
                f"ep {i:04d} {outcome} tilt={tilt:.1f} arm={arm} frames={n_frames}"
            )
            _print_grasp_diagnosis(info)
            img_dir = dest / "images"
            if not img_dir.exists() or n_frames < 2:
                continue
            mp4 = dest / "episode.mp4"
            _encode_mp4(img_dir, mp4, fps)
            r = _rank(outcome)
            if r < best_rank:
                best_rank = r
                best_mp4 = mp4
    finally:
        env.close()

    if best_mp4 is not None and best_mp4.is_file():
        latest = out_root / "latest.mp4"
        shutil.copy2(best_mp4, latest)
        print(f"wrote {latest} from {best_mp4}")
    else:
        print("no mp4 produced")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
