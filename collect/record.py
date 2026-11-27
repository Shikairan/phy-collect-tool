from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image


def _render_named(sim, camera_name: str) -> np.ndarray:
    saved = sim.config["camera"]["mjcf_name"]
    sim.config["camera"]["mjcf_name"] = str(camera_name)
    try:
        return np.asarray(sim.render_rgb().pixels, dtype=np.uint8)
    finally:
        sim.config["camera"]["mjcf_name"] = saved


class EpisodeBuffer:
    def __init__(
        self,
        instruction: str,
        action_dt: float,
        *,
        second_camera: str | None = None,
    ) -> None:
        self.instruction = instruction
        self.action_dt = float(action_dt)
        self.second_camera = second_camera
        self._t: list[float] = []
        self._rgb: list[np.ndarray] = []
        self._state: list[np.ndarray] = []
        self._action: list[np.ndarray] = []

    def capture(self, sim, joints, action: np.ndarray) -> None:
        q_act = np.asarray(action, dtype=np.float64).reshape(16)
        if q_act.shape != (16,):
            raise ValueError("action must have length 16")
        img = sim.render_rgb()
        pixels = np.asarray(img.pixels, dtype=np.uint8)
        if self.second_camera:
            extra = _render_named(sim, self.second_camera)
            if extra.shape[0] != pixels.shape[0]:
                raise RuntimeError("second camera height must match primary")
            pixels = np.concatenate([pixels, extra], axis=1)
        st = sim.read_state()
        q_state = joints.read_wm_state(st.qpos)
        self._t.append(float(st.sim_time))
        self._rgb.append(pixels.copy())
        self._state.append(q_state.copy())
        self._action.append(q_act.copy())

    def discard(self) -> None:
        self._t.clear()
        self._rgb.clear()
        self._state.clear()
        self._action.clear()

    def save(self, directory: Path, meta: dict) -> None:
        if len(self._t) == 0:
            raise RuntimeError("empty episode")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        img_dir = directory / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        for i, rgb in enumerate(self._rgb):
            Image.fromarray(rgb, "RGB").save(img_dir / f"{i:06d}.png")
        state = np.stack(self._state, axis=0)
        action = np.stack(self._action, axis=0)
        timestamps = np.array(self._t, dtype=np.float64)
        np.save(directory / "state.npy", state, allow_pickle=False)
        np.save(directory / "action.npy", action, allow_pickle=False)
        np.save(directory / "timestamps.npy", timestamps, allow_pickle=False)
        out_meta = dict(meta)
        out_meta["instruction"] = self.instruction
        out_meta["action_dt"] = self.action_dt
        out_meta["n_frames"] = len(self._t)
        out_meta["state_shape"] = list(state.shape)
        out_meta["action_shape"] = list(action.shape)
        with open(directory / "meta.json", "w", encoding="utf-8") as f:
            json.dump(out_meta, f, indent=2, ensure_ascii=False)