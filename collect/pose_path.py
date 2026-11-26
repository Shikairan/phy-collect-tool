from __future__ import annotations

import math
from typing import Protocol, Sequence

import numpy as np


class PosePath(Protocol):
    def sample(self, poses: Sequence[np.ndarray], step_m: float) -> list[np.ndarray]: ...


def _validate_poses(poses: Sequence[np.ndarray]) -> None:
    if len(poses) == 0:
        raise ValueError("poses must be non-empty")
    for i, p in enumerate(poses):
        arr = np.asarray(p, dtype=np.float64)
        if arr.shape != (4, 4):
            raise ValueError(f"poses[{i}] must be 4x4, got {arr.shape}")


def _make_T(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(p, dtype=np.float64).reshape(3)
    return T


class LinearPosePath:
    def sample(self, poses: Sequence[np.ndarray], step_m: float) -> list[np.ndarray]:
        if step_m <= 0:
            raise ValueError("step_m must be positive")
        _validate_poses(poses)

        out: list[np.ndarray] = [np.array(poses[0], dtype=np.float64, copy=True)]
        if len(poses) == 1:
            return out

        for i in range(len(poses) - 1):
            A = np.asarray(poses[i], dtype=np.float64)
            B = np.asarray(poses[i + 1], dtype=np.float64)
            pA = A[:3, 3]
            pB = B[:3, 3]
            R = B[:3, :3].copy()
            d = float(np.linalg.norm(pB - pA))

            if d < 1e-9:
                out.append(B.copy())
                continue

            n = max(1, int(math.ceil(d / step_m)))
            for k in range(1, n + 1):
                alpha = k / float(n)
                p = (1.0 - alpha) * pA + alpha * pB
                out.append(_make_T(R, p))

        return out


def _resample_by_arclength(
    points: np.ndarray,
    step_m: float,
    *,
    close_loop: bool,
) -> np.ndarray:
    """points: (N, 3) polyline; returns (M, 3) with consecutive spacing <= step_m."""
    if step_m <= 0:
        raise ValueError("step_m must be positive")
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        raise ValueError("need at least two 3D points")
    if close_loop:
        pts = np.vstack([pts, pts[0:1]])
    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(np.sum(seg_lens))
    if total < 1e-12:
        return pts[:1].copy()
    n = max(2, int(math.ceil(total / step_m)) + 1)
    targets = np.linspace(0.0, total, n)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    out = np.empty((n, 3), dtype=np.float64)
    j = 0
    for i, s in enumerate(targets):
        while j < len(seg_lens) - 1 and cum[j + 1] < s - 1e-12:
            j += 1
        ds = max(s - cum[j], 0.0)
        sl = max(seg_lens[j], 1e-15)
        alpha = min(1.0, ds / sl)
        out[i] = (1.0 - alpha) * pts[j] + alpha * pts[j + 1]
    if close_loop and n > 1:
        out[-1] = out[0]
    return out


class FigureEightPosePath:
    """竖直面（Y–Z）上的无穷符号轨迹，恒定姿态由调用方叠在位置点上。"""

    def __init__(
        self,
        center: np.ndarray,
        *,
        amp_y: float,
        amp_z: float,
        x: float | None = None,
    ) -> None:
        self.center = np.asarray(center, dtype=np.float64).reshape(3)
        self.amp_y = float(amp_y)
        self.amp_z = float(amp_z)
        self.x = float(self.center[0] if x is None else x)

    def positions(
        self,
        step_m: float,
        *,
        periods: float = 1.0,
        samples_per_period: int = 800,
    ) -> np.ndarray:
        if step_m <= 0:
            raise ValueError("step_m must be positive")
        if periods <= 0:
            raise ValueError("periods must be positive")
        n = max(64, int(samples_per_period * periods))
        t = np.linspace(0.0, 2.0 * math.pi * periods, n, endpoint=False)
        cy, cz = self.center[1], self.center[2]
        y = cy + self.amp_y * np.sin(t)
        z = cz + self.amp_z * np.sin(t) * np.cos(t)
        x = np.full_like(y, self.x)
        poly = np.column_stack([x, y, z])
        close = abs(periods - round(periods)) < 1e-9 and int(round(periods)) >= 1
        return _resample_by_arclength(poly, step_m, close_loop=close)

    def sample_poses(self, R: np.ndarray, step_m: float, **kwargs) -> list[np.ndarray]:
        R = np.asarray(R, dtype=np.float64).reshape(3, 3)
        out: list[np.ndarray] = []
        for p in self.positions(step_m, **kwargs):
            out.append(_make_T(R, p))
        return out