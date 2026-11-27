#!/usr/bin/env python3
"""完整抓取对照：仅内存设置 noslip_iterations，不改摩擦/硬度/配置。"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
G1 = REPO / "g1-33dof-mug"
for p in (str(REPO), str(G1)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402

import pack_spot  # noqa: E402
from collect.body_pose import body_id, body_pose  # noqa: E402

_MU_SLIDE = 4.0
_orig_snapshot = pack_spot.grasp_snapshot


def _world_to_grip(sim, arm: str, p_w: np.ndarray) -> np.ndarray:
    T = body_pose(sim, f"{arm}_dex1_base_link")
    return T[:3, :3].T @ (np.asarray(p_w, dtype=np.float64).reshape(3) - T[:3, 3])


def _point_velocity(model, data, bid: int, point: np.ndarray) -> np.ndarray:
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    mujoco.mj_jac(model, data, jacp, None, point, bid)
    return jacp @ data.qvel


def _contact_velocity(model, data, contact, mug_bodies: set[int]) -> dict:
    b1 = int(model.geom_bodyid[int(contact.geom1)])
    b2 = int(model.geom_bodyid[int(contact.geom2)])
    mug_bid, finger_bid = (b1, b2) if b1 in mug_bodies else (b2, b1)
    point = np.asarray(contact.pos, dtype=np.float64).reshape(3)
    mug_v = _point_velocity(model, data, mug_bid, point)
    finger_v = _point_velocity(model, data, finger_bid, point)
    relative = mug_v - finger_v
    frame = np.asarray(contact.frame, dtype=np.float64).reshape(3, 3)
    components = frame @ relative
    return {
        "mug_body": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, mug_bid),
        "finger_body": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, finger_bid),
        "position_world_m": point.tolist(),
        "frame_world": frame.tolist(),
        "mug_velocity_world_m_s": mug_v.tolist(),
        "finger_velocity_world_m_s": finger_v.tolist(),
        "relative_velocity_world_m_s": relative.tolist(),
        "relative_velocity_contact_m_s": components.tolist(),
        "tangent_speed_m_s": float(np.linalg.norm(components[1:])),
        "dist_m": float(contact.dist),
    }


def _snapshot_with_tangent(sim, arm: str, up_local: np.ndarray) -> dict:
    snap = _orig_snapshot(sim, arm, up_local)
    model = sim.model
    data = sim.data
    mug_bodies = pack_spot._subtree_body_ids(model, "mug")
    f1 = body_id(model, f"{arm}_dex1_finger_link_1")
    f2 = body_id(model, f"{arm}_dex1_finger_link_2")
    cforce = np.zeros(6, dtype=np.float64)
    n_sum = 0.0
    ft_sum = 0.0
    acc_p1 = np.zeros(3, dtype=np.float64)
    acc_p2 = np.zeros(3, dtype=np.float64)
    w1 = 0.0
    w2 = 0.0
    contacts = []
    for i in range(int(data.ncon)):
        c = data.contact[i]
        b1 = int(model.geom_bodyid[int(c.geom1)])
        b2 = int(model.geom_bodyid[int(c.geom2)])
        pair = {b1, b2}
        if not (pair & mug_bodies):
            continue
        hit_f1 = f1 in pair
        hit_f2 = f2 in pair
        if not hit_f1 and not hit_f2:
            continue
        mujoco.mj_contactForce(model, data, i, cforce)
        fn = abs(float(cforce[0]))
        ft = float(math.hypot(float(cforce[1]), float(cforce[2])))
        n_sum += fn
        ft_sum += ft
        velocity = _contact_velocity(model, data, c, mug_bodies)
        velocity["contact_index"] = i
        velocity["force_contact"] = cforce.tolist()
        velocity["friction"] = np.asarray(c.friction).tolist()
        velocity["efc_address"] = int(c.efc_address)
        contacts.append(velocity)
        pos = np.asarray(c.pos, dtype=np.float64).reshape(3)
        if hit_f1:
            acc_p1 += fn * pos
            w1 += fn
        if hit_f2:
            acc_p2 += fn * pos
            w2 += fn
    cone = float(ft_sum / (_MU_SLIDE * n_sum)) if n_sum > 1e-9 else float("nan")
    c1g = _world_to_grip(sim, arm, acc_p1 / w1) if w1 > 1e-9 else None
    c2g = _world_to_grip(sim, arm, acc_p2 / w2) if w2 > 1e-9 else None
    snap["n_sum"] = float(n_sum)
    snap["ft_sum"] = float(ft_sum)
    snap["cone_ratio"] = cone
    snap["contacts"] = contacts
    snap["c1_grip"] = None if c1g is None else [float(c1g[0]), float(c1g[1]), float(c1g[2])]
    snap["c2_grip"] = None if c2g is None else [float(c2g[0]), float(c2g[1]), float(c2g[2])]
    return snap


def _xz_speed_mm_s(a: np.ndarray | None, b: np.ndarray | None, dt: float) -> float:
    if a is None or b is None or dt <= 0:
        return float("nan")
    return float(math.hypot(b[0] - a[0], b[2] - a[2]) / dt * 1000.0)


def _mean_hold_tangent(trace: list, hold_i: int | None, dt: float) -> dict:
    empty = {
        "mean_fn": float("nan"),
        "mean_ft": float("nan"),
        "mean_cone": float("nan"),
        "mean_v_c1": float("nan"),
        "mean_v_c2": float("nan"),
    }
    if not trace or hold_i is None or hold_i >= len(trace):
        return empty
    seg = trace[hold_i:]
    fns = [float(s.get("n_sum", 0.0)) for s in seg]
    fts = [float(s.get("ft_sum", 0.0)) for s in seg]
    cones = [float(s.get("cone_ratio", float("nan"))) for s in seg]
    v1: list[float] = []
    v2: list[float] = []
    for snap in seg:
        for contact in snap.get("contacts", []):
            if contact["efc_address"] < 0:
                continue
            speed = contact["tangent_speed_m_s"] * 1000.0
            if contact["finger_body"].endswith("_1"):
                v1.append(speed)
            else:
                v2.append(speed)
    return {
        "mean_fn": float(np.mean(fns)) if fns else float("nan"),
        "mean_ft": float(np.mean(fts)) if fts else float("nan"),
        "mean_cone": float(np.nanmean(np.array(cones, dtype=np.float64))) if cones else float("nan"),
        "mean_v_c1": float(np.mean(v1)) if v1 else float("nan"),
        "mean_v_c2": float(np.mean(v2)) if v2 else float("nan"),
    }


def _vec3(snap: dict | None, key: str) -> np.ndarray | None:
    if not isinstance(snap, dict):
        return None
    v = snap.get(key)
    if not isinstance(v, (list, tuple)) or len(v) < 3:
        return None
    return np.array([float(v[0]), float(v[1]), float(v[2])], dtype=np.float64)


def _fmt_mm(v: np.ndarray | None) -> str:
    if v is None:
        return "n/a"
    return f"({v[0] * 1000:+.1f}, {v[1] * 1000:+.1f}, {v[2] * 1000:+.1f}) mm"


def _fmt_m(v: np.ndarray | None) -> str:
    if v is None:
        return "n/a"
    return f"({v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f})"


def _first_unilateral(trace: list) -> int | None:
    for i, snap in enumerate(trace):
        if not (snap.get("pad1") and snap.get("pad2")):
            return i
    return None


def _n_squeeze(cfg: dict, action_dt: float) -> int:
    return max(1, int(np.ceil(float(cfg.get("pinch_settle_s", 0.30)) / action_dt)))


def _summarize(info: dict, cfg: dict, action_dt: float, noslip_readback: int) -> dict:
    grasp = info.get("grasp") if isinstance(info.get("grasp"), dict) else {}
    close = grasp.get("close_end") if isinstance(grasp.get("close_end"), dict) else None
    lift_end = grasp.get("lift_end") if isinstance(grasp.get("lift_end"), dict) else None
    trace = info.get("lift_trace") if isinstance(info.get("lift_trace"), list) else []
    n_sq = _n_squeeze(cfg, action_dt)
    hold_i = max(0, len(trace) - n_sq) if trace else None
    hold_start = trace[hold_i] if hold_i is not None and hold_i < len(trace) else None
    g_close = _vec3(close, "mug_grip")
    g_hold = _vec3(hold_start, "mug_grip")
    g_end = _vec3(lift_end, "mug_grip")
    if g_end is None and trace:
        g_end = _vec3(trace[-1], "mug_grip")
    delta_hold = (g_end - g_hold) if g_end is not None and g_hold is not None else None
    delta_lift = (g_end - g_close) if g_end is not None and g_close is not None else None
    drop = _first_unilateral(trace)
    z0 = float(close["mug_z"]) if isinstance(close, dict) and "mug_z" in close else float("nan")
    z1 = float(lift_end["mug_z"]) if isinstance(lift_end, dict) and "mug_z" in lift_end else float("nan")
    tan = _mean_hold_tangent(trace, hold_i, action_dt)
    close_cone = float(close.get("cone_ratio", float("nan"))) if isinstance(close, dict) else float("nan")
    end_cone = float(lift_end.get("cone_ratio", float("nan"))) if isinstance(lift_end, dict) else float("nan")
    return {
        "noslip_readback": int(noslip_readback),
        "outcome": info.get("outcome"),
        "lifted_reason": info.get("lifted_reason"),
        "pads_lost_at": "none" if drop is None else str(drop),
        "n_squeeze": n_sq,
        "n_lift_trace": len(trace),
        "hold_i": hold_i,
        "close_grip": g_close,
        "hold_grip": g_hold,
        "end_grip": g_end,
        "delta_hold_m": delta_hold,
        "delta_lift_m": delta_lift,
        "mug_z0": z0,
        "mug_z1": z1,
        "close_fn": float(close.get("n_sum", float("nan"))) if isinstance(close, dict) else float("nan"),
        "close_ft": float(close.get("ft_sum", float("nan"))) if isinstance(close, dict) else float("nan"),
        "close_cone": close_cone,
        "end_fn": float(lift_end.get("n_sum", float("nan"))) if isinstance(lift_end, dict) else float("nan"),
        "end_ft": float(lift_end.get("ft_sum", float("nan"))) if isinstance(lift_end, dict) else float("nan"),
        "end_cone": end_cone,
        "hold_tan": tan,
    }


def _print_row(label: str, row: dict) -> None:
    print(f"=== noslip={label} readback={row['noslip_readback']} ===")
    print(f"  outcome={row['outcome']} pads_lost_at={row['pads_lost_at']}")
    if row.get("lifted_reason"):
        print(f"  lifted_reason: {row['lifted_reason']}")
    print(
        f"  lift_trace={row['n_lift_trace']} n_squeeze={row['n_squeeze']} "
        f"hold_i={row['hold_i']}"
    )
    print(f"  close mug_grip {_fmt_m(row['close_grip'])}")
    print(f"  hold  mug_grip {_fmt_m(row['hold_grip'])}")
    print(f"  end   mug_grip {_fmt_m(row['end_grip'])}")
    print(f"  Δhold {_fmt_mm(row['delta_hold_m'])}")
    print(f"  Δlift {_fmt_mm(row['delta_lift_m'])}")
    print(f"  mug_z {row['mug_z0']:.4f} -> {row['mug_z1']:.4f}")
    tan = row.get("hold_tan") or {}
    print(
        f"  close fn={row.get('close_fn', float('nan')):.2f} N "
        f"ft={row.get('close_ft', float('nan')):.2f} N "
        f"ft/(4 fn)={row.get('close_cone', float('nan')):.3f}"
    )
    print(
        f"  end   fn={row.get('end_fn', float('nan')):.2f} N "
        f"ft={row.get('end_ft', float('nan')):.2f} N "
        f"ft/(4 fn)={row.get('end_cone', float('nan')):.3f}"
    )
    print(
        f"  hold mean fn={tan.get('mean_fn', float('nan')):.2f} N "
        f"ft={tan.get('mean_ft', float('nan')):.2f} N "
        f"ft/(4 fn)={tan.get('mean_cone', float('nan')):.3f} "
        f"v_c1={tan.get('mean_v_c1', float('nan')):.1f} mm/s "
        f"v_c2={tan.get('mean_v_c2', float('nan')):.1f} mm/s (surface relative tangent)"
    )


def _run_once(cfg: dict, seed: int, noslip: int) -> dict:
    pack_spot.grasp_snapshot = _snapshot_with_tangent
    rng = np.random.default_rng(seed)
    env = pack_spot.open_env(cfg, seed=seed, repo_root=REPO)
    orig_reset = env.reset

    def _reset_with_noslip():
        session = orig_reset()
        session.sim.model.opt.noslip_iterations = int(noslip)
        return session

    env.reset = _reset_with_noslip
    try:
        outcome, info = pack_spot.run_episode(
            env, cfg, rng, None, keep=False, dual_view=False
        )
        info["outcome"] = outcome
        noslip_rb = int(env.session.sim.model.opt.noslip_iterations)
        action_dt = float(env.session.config["wm"]["action_dt"])
        return _summarize(info, cfg, action_dt, noslip_rb)
    finally:
        pack_spot.grasp_snapshot = _orig_snapshot
        env.reset = orig_reset
        env.close()


def main() -> int:
    seed = 0
    cfg = pack_spot.load_cfg(G1 / "pack_spot.yaml")
    rows = []
    for n in (0, 10):
        row = _run_once(cfg, seed, n)
        _print_row(str(n), row)
        rows.append(row)

    d0 = rows[0]["delta_lift_m"]
    d1 = rows[1]["delta_lift_m"]
    h0 = rows[0]["delta_hold_m"]
    h1 = rows[1]["delta_hold_m"]
    dz_lift0 = abs(float(d0[2])) if d0 is not None else float("nan")
    dz_lift1 = abs(float(d1[2])) if d1 is not None else float("nan")
    dz_hold0 = abs(float(h0[2])) if h0 is not None else float("nan")
    dz_hold1 = abs(float(h1[2])) if h1 is not None else float("nan")
    print("--- compare ---")
    print(
        f"  |ΔZ| lift  noslip0={dz_lift0 * 1000:.1f} mm  noslip10={dz_lift1 * 1000:.1f} mm"
    )
    print(
        f"  |ΔZ| hold  noslip0={dz_hold0 * 1000:.1f} mm  noslip10={dz_hold1 * 1000:.1f} mm"
    )
    still_large = (not math.isnan(dz_lift1) and dz_lift1 >= 0.035) or (
        not math.isnan(dz_hold1) and dz_hold1 >= 0.035
    )
    if still_large:
        print("  verdict: still ~40 mm; need contact tangent force/velocity")
        return 2
    print("  verdict: slip reduced vs ~40 mm; tangent solver drift likely")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
