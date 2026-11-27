#!/usr/bin/env python3
"""生成夹爪开度对比图（4 cm 基准线）PNG。"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle


def _row(
    ax,
    y: float,
    gap_mm: float,
    label: str,
    *,
    pad_color: str,
    line_color: str,
    line_w: float = 1.5,
    dashes: tuple | None = None,
    show_cyl: bool = False,
) -> None:
    pad_w = 18.0
    half = gap_mm / 2.0
    li, ri = -half, half
    ax.add_patch(
        Rectangle((li - pad_w, y - 4), pad_w, 8, facecolor=pad_color, edgecolor="none")
    )
    ax.add_patch(
        Rectangle((ri, y - 4), pad_w, 8, facecolor=pad_color, edgecolor="none")
    )
    ls = "--" if dashes else "-"
    ax.plot([li, ri], [y, y], color=line_color, linewidth=line_w, linestyle=ls)
    ax.text(-52, y, label, ha="right", va="center", fontsize=10)
    ax.text(0, y - 7.5, f"{gap_mm:.1f} mm", ha="center", va="top", fontsize=9, color="#444")
    if show_cyl:
        ax.add_patch(
            Circle((0, y), 25, fill=False, edgecolor="#3b82f6", linewidth=1, alpha=0.35)
        )


def main() -> None:
    out = Path(__file__).resolve().parents[1] / "docs" / "gripper_gap_diagram.png"
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=150)
    ax.set_xlim(-58, 58)
    ax.set_ylim(8, 98)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.plot([-20, 20], [92, 92], color="black", linewidth=2)
    ax.plot([-20, -20], [90, 94], color="black", linewidth=2)
    ax.plot([20, 20], [90, 94], color="black", linewidth=2)
    ax.text(0, 95.5, "4 cm baseline", ha="center", va="bottom", fontsize=11, fontweight="500")

    ax.text(-52, 84, "Cylinder D=5.0 cm", ha="right", va="center", fontsize=10, fontweight="500")
    ax.add_patch(Circle((0, 84), 25, fill=False, edgecolor="#3b82f6", linewidth=2))
    ax.plot([-25, 25], [84, 84], color="#3b82f6", linestyle="--", linewidth=1)

    _row(ax, 72, 95.0, "Straddle 9.5 cm", pad_color="#94a3b8", line_color="#64748b", dashes=(2, 2))
    _row(ax, 58, 45.8, "Open q=0 ~4.58 cm", pad_color="#94a3b8", line_color="#64748b", dashes=(2, 2))
    _row(
        ax,
        44,
        45.0,
        "Close cmd 4.5 cm",
        pad_color="#f59e0b",
        line_color="#b45309",
        line_w=2.2,
    )
    _row(
        ax,
        30,
        47.3,
        "Close measured ~4.73 cm",
        pad_color="#22c55e",
        line_color="#15803d",
        line_w=2.2,
        show_cyl=True,
    )
    ax.plot([-23, 23], [16, 16], color="#94a3b8", linewidth=1.5, linestyle=(0, (5, 3)))
    ax.text(-52, 16, "Ref cmd 4.6 cm", ha="right", va="center", fontsize=10)
    ax.text(0, 9.5, "46.0 mm", ha="center", va="top", fontsize=9, color="#444")

    ax.text(
        0,
        2,
        "Inner pad gap (top view). Data: _PAD_GAP_AT_Q0, pinch_gap, CHG-026 meta",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#666",
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()