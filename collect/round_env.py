from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import yaml

from collect.body_pose import body_id, set_body_pos
from collect.catalog import apply_catalog_positions
from collect.session import REPO_ROOT, Session, open_session, reset as session_reset

_WHITE = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
_TABLE_TOP_CENTER = np.array([0.0, 0.75, 0.71], dtype=np.float64)
_TABLE_TOP_HALF = np.array([0.70, 0.40, 0.03], dtype=np.float64)
_EMBED_MARGIN = 0.001
_EMBED_MARGIN_Z = 0.005


def _load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"expected mapping in {path}")
    return data


def _geom_id(model: mujoco.MjModel, name: str) -> int:
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    if gid < 0:
        raise KeyError(name)
    return gid


def _mat_id(model: mujoco.MjModel, name: str) -> int:
    mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, name)
    if mid < 0:
        raise KeyError(name)
    return mid


def _subtree_body_ids(model: mujoco.MjModel, root: str) -> set[int]:
    root_id = body_id(model, root)
    ids: set[int] = set()
    for i in range(model.nbody):
        b = i
        while b > 0:
            if b == root_id:
                ids.add(i)
                break
            b = int(model.body_parentid[b])
    ids.add(root_id)
    return ids


def _free_qadr(model: mujoco.MjModel, name: str) -> int:
    bid = body_id(model, name)
    jntadr = int(model.body_jntadr[bid])
    jntnum = int(model.body_jntnum[bid])
    for k in range(jntnum):
        jid = jntadr + k
        if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
            return int(model.jnt_qposadr[jid])
    raise RuntimeError(f"no freejoint on {name}")


def _free_dadr(model: mujoco.MjModel, name: str) -> int:
    bid = body_id(model, name)
    jntadr = int(model.body_jntadr[bid])
    jntnum = int(model.body_jntnum[bid])
    for k in range(jntnum):
        jid = jntadr + k
        if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
            return int(model.jnt_dofadr[jid])
    raise RuntimeError(f"no freejoint on {name}")


def _uniform_quat_wxyz(rng: np.random.Generator) -> np.ndarray:
    u1, u2, u3 = (float(x) for x in rng.random(3))
    twopi = 2.0 * np.pi
    return np.array(
        [
            np.sqrt(1.0 - u1) * np.sin(twopi * u2),
            np.sqrt(1.0 - u1) * np.cos(twopi * u2),
            np.sqrt(u1) * np.sin(twopi * u3),
            np.sqrt(u1) * np.cos(twopi * u3),
        ],
        dtype=np.float64,
    )


def _yaw_quat_wxyz(rng: np.random.Generator) -> np.ndarray:
    yaw = float(rng.uniform(0.0, 2.0 * np.pi))
    half = 0.5 * yaw
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)


def _geom_name(model: mujoco.MjModel, gid: int) -> str:
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""


class RoundEnv:
    def __init__(
        self,
        round_yaml: Path,
        *,
        seed: int | None = None,
        wm_root: Path | None = None,
        repo_root: Path | None = None,
    ) -> None:
        repo_root = repo_root or REPO_ROOT
        round_yaml = Path(round_yaml)
        if not round_yaml.is_absolute():
            round_yaml = (repo_root / round_yaml).resolve()
        self.cfg = _load_yaml(round_yaml)
        session_yaml = Path(self.cfg["session"])
        if not session_yaml.is_absolute():
            session_yaml = (repo_root / session_yaml).resolve()
        use_seed = int(self.cfg.get("seed", 0) if seed is None else seed)
        self.rng = np.random.default_rng(use_seed)
        self.session = open_session(session_yaml, wm_root, repo_root=repo_root)
        model = self.session.sim.model
        self._mug = str(self.cfg["mug_body"])
        self._spot = str(self.cfg["spot_body"])
        self._mug_visual = [str(n) for n in self.cfg["mug_visual_geoms"]]
        self._table_visual = [str(n) for n in self.cfg["table_visual_geoms"]]
        self._mug_mats = [str(n) for n in self.cfg["mug_visual_materials"]]
        self._table_mats = [str(n) for n in self.cfg["table_visual_materials"]]
        self._visual_geoms = self._mug_visual + self._table_visual
        self._visual_mats = self._mug_mats + self._table_mats
        self._default_geom_rgba = {
            n: np.array(model.geom_rgba[_geom_id(model, n)], dtype=np.float64, copy=True)
            for n in self._visual_geoms
        }
        self._default_mat_rgba = {
            n: np.array(model.mat_rgba[_mat_id(model, n)], dtype=np.float64, copy=True)
            for n in self._visual_mats
        }
        self._pelvis_bodies = _subtree_body_ids(model, "pelvis")
        self._mug_bodies = _subtree_body_ids(model, self._mug)
        self._last: dict = {}

    def close(self) -> None:
        self.session.close()

    def reset(self) -> Session:
        nmax = int(self.cfg["resample_max"])
        last_err = "resample exhausted"
        for _ in range(nmax):
            sample = self._sample()
            chain = self._chain_for_x(float(sample["mug_xyz"][0]))
            session_reset(self.session, chains=[chain])
            self._restore_defaults()
            self._whiten_materials()
            self._replace(sample)
            self._change(sample)
            mujoco.mj_forward(self.session.sim.model, self.session.sim.data)
            self._settle()
            self._last = {
                "chain": chain,
                "mug_x": float(sample["mug_xyz"][0]),
                "mug_xyz": sample["mug_xyz"].copy(),
                "mug_quat": sample["mug_quat"].copy(),
                "spot_xy": sample["spot_xy"].copy(),
                "mug_rgba": sample["mug_rgba"].copy(),
                "table_rgba": sample["table_rgba"].copy(),
            }
            if self._is_legal():
                st = self.session.sim.read_state()
                q16 = self.session.joints.read_wm_state(st.qpos)
                self.session.control.hold_q16(q16)
                return self.session
            last_err = "illegal after settle"
        raise RuntimeError(last_err)

    def _sample(self) -> dict:
        box = self.cfg["mug_box"]
        lo = np.asarray(box["xyz_min"], dtype=np.float64)
        hi = np.asarray(box["xyz_max"], dtype=np.float64)
        mug_xyz = self.rng.uniform(lo, hi)
        if bool(self.cfg.get("mug_upright", False)):
            mug_xyz[2] = float(self.cfg["mug_z"])
            if bool(self.cfg.get("mug_axis_aligned", False)):
                mug_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            else:
                mug_quat = _yaw_quat_wxyz(self.rng)
        else:
            mug_quat = _uniform_quat_wxyz(self.rng)
        s_lo = np.asarray(self.cfg["spot_xy_min"], dtype=np.float64)
        s_hi = np.asarray(self.cfg["spot_xy_max"], dtype=np.float64)
        spot_xy = self.rng.uniform(s_lo, s_hi)
        r_lo = np.asarray(self.cfg["rgba_min"], dtype=np.float64)
        r_hi = np.asarray(self.cfg["rgba_max"], dtype=np.float64)
        mug_rgba = self.rng.uniform(r_lo, r_hi)
        mug_rgba[3] = 1.0
        if "table_rgba" in self.cfg:
            table_rgba = np.asarray(self.cfg["table_rgba"], dtype=np.float64).reshape(4).copy()
        else:
            table_rgba = self.rng.uniform(r_lo, r_hi)
            table_rgba[3] = 1.0
        return {
            "mug_xyz": mug_xyz,
            "mug_quat": mug_quat,
            "spot_xy": spot_xy,
            "mug_rgba": mug_rgba,
            "table_rgba": table_rgba,
        }

    def _chain_for_x(self, mug_x: float) -> str:
        chains = self.cfg["arm_chains"]
        if mug_x < float(self.cfg["left_if_x_lt"]):
            return str(chains["left"])
        return str(chains["right"])

    def _restore_defaults(self) -> None:
        model = self.session.sim.model
        for name, rgba in self._default_mat_rgba.items():
            model.mat_rgba[_mat_id(model, name)] = rgba
        for name, rgba in self._default_geom_rgba.items():
            model.geom_rgba[_geom_id(model, name)] = rgba

    def _whiten_materials(self) -> None:
        model = self.session.sim.model
        for name in self._visual_mats:
            model.mat_rgba[_mat_id(model, name)] = _WHITE

    def _replace(self, sample: dict) -> None:
        sim = self.session.sim
        apply_catalog_positions(
            sim,
            {self._mug: sample["mug_xyz"]},
            {self._mug: sample["mug_quat"]},
        )
        z = float(self.cfg["spot_z"])
        set_body_pos(
            sim,
            self._spot,
            np.array([sample["spot_xy"][0], sample["spot_xy"][1], z], dtype=np.float64),
        )
        dadr = _free_dadr(sim.model, self._mug)
        sim.data.qvel[dadr : dadr + 6] = 0.0

    def _change(self, sample: dict) -> None:
        model = self.session.sim.model
        for name in self._mug_visual:
            model.geom_rgba[_geom_id(model, name)] = sample["mug_rgba"]
        for name in self._table_visual:
            model.geom_rgba[_geom_id(model, name)] = sample["table_rgba"]

    def _settle(self) -> None:
        sim = self.session.sim
        settle = self.cfg["settle"]
        max_steps = int(settle["max_steps"])
        still_need = int(settle["still_steps"])
        speed_eps = float(settle["speed_eps"])
        dt = float(sim.model.opt.timestep)
        st = sim.read_state()
        q16 = self.session.joints.read_wm_state(st.qpos)
        self.session.control.hold_q16(q16)
        dadr = _free_dadr(sim.model, self._mug)
        still = 0
        for _ in range(max_steps):
            st = sim.read_state()
            ctrl, _diag = self.session.control.compute(st, dt)
            sim.step(ctrl)
            speed = float(np.linalg.norm(sim.data.qvel[dadr : dadr + 6]))
            if speed < speed_eps:
                still += 1
                if still >= still_need:
                    return
            else:
                still = 0

    def _is_legal(self) -> bool:
        if not self._finite_mug_qpos():
            return False
        if self._spot_overlap():
            return False
        if self._embedded_in_table():
            return False
        if self._robot_penetration():
            return False
        return True

    def _finite_mug_qpos(self) -> bool:
        sim = self.session.sim
        qadr = _free_qadr(sim.model, self._mug)
        q = np.asarray(sim.data.qpos[qadr : qadr + 7], dtype=np.float64)
        return bool(np.isfinite(q).all())

    def _spot_overlap(self) -> bool:
        sim = self.session.sim
        mug = np.asarray(sim.data.xpos[body_id(sim.model, self._mug)][:2], dtype=np.float64)
        spot = np.asarray(sim.data.xpos[body_id(sim.model, self._spot)][:2], dtype=np.float64)
        return float(np.linalg.norm(mug - spot)) < float(self.cfg["overlap_xy"])

    def _embedded_in_table(self) -> bool:
        sim = self.session.sim
        p = np.asarray(sim.data.xpos[body_id(sim.model, self._mug)], dtype=np.float64)
        margin = np.array([_EMBED_MARGIN, _EMBED_MARGIN, _EMBED_MARGIN_Z], dtype=np.float64)
        half = _TABLE_TOP_HALF - margin
        delta = np.abs(p - _TABLE_TOP_CENTER)
        return bool(np.all(delta < half))

    def _is_mug_collision(self, gid: int) -> bool:
        model = self.session.sim.model
        bid = int(model.geom_bodyid[gid])
        if bid not in self._mug_bodies:
            return False
        return int(model.geom_contype[gid]) != 0

    def _is_robot_geom(self, gid: int) -> bool:
        model = self.session.sim.model
        name = _geom_name(model, gid)
        if name == "floor" or name.startswith("table") or name.startswith("place_spot"):
            return False
        bid = int(model.geom_bodyid[gid])
        return bid in self._pelvis_bodies

    def _robot_penetration(self) -> bool:
        sim = self.session.sim
        thresh = float(self.cfg["contact_dist"])
        for i in range(int(sim.data.ncon)):
            con = sim.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            pair = (
                (self._is_mug_collision(g1) and self._is_robot_geom(g2))
                or (self._is_mug_collision(g2) and self._is_robot_geom(g1))
            )
            if pair and float(con.dist) < thresh:
                return True
        return False
