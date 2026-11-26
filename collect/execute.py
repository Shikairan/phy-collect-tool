from __future__ import annotations

import numpy as np

from collect.session import Session


class Executor:
    def __init__(self, session: Session) -> None:
        self.sim = session.sim
        self.joints = session.joints
        self.control = session.control
        self._seeded = False

    def reset_interp(self) -> None:
        self._seeded = False

    def step_action(self, q16: np.ndarray, action_dt: float) -> None:
        if action_dt <= 0:
            raise ValueError("action_dt must be positive")
        q16 = np.asarray(q16, dtype=np.float64).reshape(16)
        if q16.shape != (16,):
            raise ValueError("q16 must have length 16")

        state = self.sim.read_state()
        t0 = float(state.sim_time)
        t_end = t0 + float(action_dt)

        if not self._seeded:
            seed = self.joints.read_wm_state(state.qpos)
            self.control.set_action(q16, duration_s=action_dt, sim_time=t0, q16_seed=seed)
            self._seeded = True
        else:
            self.control.set_action(q16, duration_s=action_dt, sim_time=t0)

        dt = float(self.sim.model.opt.timestep)
        while self.sim.read_state().sim_time < t_end - 0.5 * dt:
            st = self.sim.read_state()
            ctrl, _diag = self.control.compute(st, dt)
            self.sim.step(ctrl)

    def run_commands(self, actions: np.ndarray, action_dt: float) -> None:
        actions = np.asarray(actions, dtype=np.float64)
        if actions.ndim == 1:
            actions = actions.reshape(1, 16)
        if actions.shape[0] == 0:
            return
        for row in actions:
            self.step_action(row, action_dt)