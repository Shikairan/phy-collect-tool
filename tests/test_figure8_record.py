from __future__ import annotations

from pathlib import Path

import numpy as np

from collect.execute import Executor
from collect.record import EpisodeBuffer
from collect.session import open_session, reset

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = Path("/home/data/wm-dex1/wm-dex1-mujoco")
CONFIG = ROOT / "configs/empty_g1_33dof.yaml"


def test_step_capture_save_two_rows(tmp_path):
    session = open_session(CONFIG, PACKAGE_ROOT)
    try:
        q16 = reset(session, pin_base=True)
        action_dt = float(session.config.get("wm", {}).get("action_dt", 0.0666667))
        buf = EpisodeBuffer("figure8 test", action_dt)
        executor = Executor(session)
        executor.reset_interp()
        rows = np.vstack([q16, q16 + np.linspace(0, 0.02, 16)])
        for row in rows:
            executor.step_action(row, action_dt)
            buf.capture(session.sim, session.joints, action=row)
        ep = tmp_path / "ep"
        buf.save(ep, {"task": "figure8", "judged": False})
        action = np.load(ep / "action.npy")
        state = np.load(ep / "state.npy")
        assert action.shape == (2, 16)
        assert state.shape == (2, 16)
        assert action.shape == state.shape
    finally:
        session.sim.close()