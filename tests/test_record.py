import numpy as np
import pytest

from collect.record import EpisodeBuffer
from collect.session import reset
from tests.conftest import CHAINS


def test_capture_and_save(tmp_path, session):
    action_dt = float(session.config.get("wm", {}).get("action_dt", 0.0666667))
    buf = EpisodeBuffer("test", action_dt)
    q16 = reset(session, chains=CHAINS)
    qpos0 = np.array(session.sim.data.qpos, copy=True)
    buf.capture(session.sim, session.joints, action=q16)
    assert np.allclose(session.sim.data.qpos, qpos0)
    buf.save(tmp_path / "ep", {"judged": False})
    action = np.load(tmp_path / "ep" / "action.npy")
    state = np.load(tmp_path / "ep" / "state.npy")
    assert action.shape == (1, 16)
    assert state.shape == (1, 16)
    assert (tmp_path / "ep" / "images" / "000000.png").exists()


def test_discard_then_save_fails(session):
    buf = EpisodeBuffer("x", 0.0666667)
    q16 = reset(session, chains=CHAINS)
    buf.capture(session.sim, session.joints, q16)
    buf.discard()
    with pytest.raises(RuntimeError):
        buf.save(__import__("pathlib").Path("/tmp/should_not"), {})