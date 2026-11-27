#!/usr/bin/env python3
"""按仿真时间绘制夹爪实际内侧面间距 gap_m。"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
G1 = REPO / "g1-33dof-mug"
for p in (str(REPO), str(G1)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pack_spot  # noqa: E402

_orig_play = pack_spot._play
_GAP_TRACE: list[dict] = []


def _traced_play(executor, buf, session, rows, action_dt, *, on_frame=None):
    up_local = np.asarray(pack_spot.load_cfg(G1 / "pack_spot.yaml")["mug_up_local"])

    def _hook() -> None:
        arm = pack_spot.CHAIN_ARM[session.chains_active[0]]
        snap = pack_spot.grasp_snapshot(session.sim, arm, up_local)
        _GAP_TRACE.append(
            {
                "t": float(session.sim.data.time),
                "gap_m": float(snap["gap_m"]),
                "gap_cm": float(snap["gap_m"]) * 100.0,
            }
        )
        if on_frame is not None:
            on_frame()

    return _orig_play(executor, buf, session, rows, action_dt, on_frame=_hook)


def main() -> None:
    seed = 0
    cfg = pack_spot.load_cfg(G1 / "pack_spot.yaml")
    rng = np.random.default_rng(seed)
    _GAP_TRACE.clear()
    pack_spot._play = _traced_play
    env = pack_spot.open_env(cfg, seed=seed, repo_root=REPO)
    try:
        pack_spot.run_episode(env, cfg, rng, None, keep=False, dual_view=False)
    finally:
        pack_spot._play = _orig_play
        env.close()

    if not _GAP_TRACE:
        raise RuntimeError("empty gap trace")

    pinch_cm = float(cfg.get("pinch_gap", 0.02)) * 100.0
    t = np.array([r["t"] for r in _GAP_TRACE], dtype=np.float64)
    gap_cm = np.array([r["gap_cm"] for r in _GAP_TRACE], dtype=np.float64)
    t -= float(t[0])

    # 合拢开始：间距首次明显低于圆柱直径
    below = np.where(gap_cm < 5.2)[0]
    close_i = int(below[0]) if len(below) else None
    lift_tail = 31
    lift_i = max(0, len(gap_cm) - lift_tail)

    out = REPO / "docs" / "gripper_gap_timeline.png"
    fig, ax = plt.subplots(figsize=(11, 5), dpi=150)
    ax.plot(t, gap_cm, color="#2563eb", linewidth=1.8, label="actual gap_m (qpos)")
    ax.axhline(4.0, color="black", linewidth=1.5, label="4 cm baseline")
    ax.axhline(
        pinch_cm,
        color="#f59e0b",
        linewidth=1.2,
        linestyle="--",
        label=f"pinch_gap cmd {pinch_cm:.1f} cm",
    )
    ax.axhline(5.0, color="#3b82f6", linewidth=1.0, linestyle=":", label="cylinder D 5.0 cm")
    if close_i is not None and close_i > 0:
        ax.axvline(float(t[close_i]), color="#94a3b8", linewidth=1, linestyle="--", alpha=0.8)
        ax.text(float(t[close_i]), ax.get_ylim()[1] * 0.98, " close", fontsize=9, va="top")
    ax.axvline(float(t[lift_i]), color="#22c55e", linewidth=1, linestyle="--", alpha=0.8)
    ax.text(float(t[lift_i]), ax.get_ylim()[1] * 0.98, " lift", fontsize=9, va="top", color="#15803d")
    ax.set_xlabel("sim time since episode start (s)")
    ax.set_ylabel("inner pad gap (cm)")
    ax.set_title(f"gripper actual width vs time (seed {seed}, n={len(gap_cm)} frames)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(max(3.5, float(gap_cm.min()) - 0.5), min(10.5, float(gap_cm.max()) + 0.5))
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(out)
    print(f"close~t={t[close_i]:.2f}s gap={gap_cm[close_i]:.2f}cm" if close_i else "no close marker")
    print(f"end gap={gap_cm[-1]:.2f}cm min={gap_cm.min():.2f}cm")


if __name__ == "__main__":
    main()