import numpy as np
import pytest

from collect.pose_path import FigureEightPosePath, LinearPosePath


def _T(xyz):
    T = np.eye(4)
    T[:3, 3] = xyz
    return T


def test_two_points_spacing():
    path = LinearPosePath()
    a, b = _T([0, 0, 0]), _T([0.025, 0, 0])
    out = path.sample([a, b], step_m=0.01)
    assert np.allclose(out[0][:3, 3], a[:3, 3])
    assert np.allclose(out[-1][:3, 3], b[:3, 3])
    for i in range(len(out) - 1):
        dist = np.linalg.norm(out[i + 1][:3, 3] - out[i][:3, 3])
        assert dist <= 0.01 + 1e-9


def test_coincident_points():
    path = LinearPosePath()
    a = _T([1, 2, 3])
    out = path.sample([a, a.copy()], step_m=0.01)
    assert len(out) == 2
    assert np.allclose(out[0][:3, 3], out[1][:3, 3])


def test_three_keypoints_all_present():
    path = LinearPosePath()
    pts = [_T([0, 0, 0]), _T([0.02, 0, 0]), _T([0.02, 0, 0.02])]
    out = path.sample(pts, step_m=0.005)
    for kp in pts:
        found = any(np.allclose(o[:3, 3], kp[:3, 3], atol=1e-12) for o in out)
        assert found


def test_invalid_step():
    with pytest.raises(ValueError):
        LinearPosePath().sample([_T([0, 0, 0])], step_m=0)


def test_figure_eight_spacing_and_loop():
    path = FigureEightPosePath([0.08, 0.3, 0.84], amp_y=0.18, amp_z=0.12)
    pts = path.positions(0.02, periods=1.0)
    assert len(pts) > 20
    for i in range(len(pts) - 1):
        dist = np.linalg.norm(pts[i + 1] - pts[i])
        assert dist <= 0.02 + 1e-6
    assert np.linalg.norm(pts[-1] - pts[0]) < 1e-6
    R = np.eye(3)
    poses = path.sample_poses(R, 0.02)
    for p in poses:
        assert np.allclose(p[:3, :3], R)