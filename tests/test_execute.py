import numpy as np

from collect.execute import Executor
from collect.session import reset
from tests.conftest import CHAINS


def test_step_action_advances_time(session):
    executor = Executor(session)
    executor.reset_interp()
    t0 = session.sim.read_state().sim_time
    q16 = reset(session, chains=CHAINS)
    executor.reset_interp()
    executor.step_action(q16, 0.0666667)
    t1 = session.sim.read_state().sim_time
    assert abs((t1 - t0) - 0.0666667) < 0.01


def test_no_teleport_to_action(session):
    executor = Executor(session)
    executor.reset_interp()
    q16 = reset(session, chains=CHAINS).copy()
    executor.reset_interp()
    q16[0] += 0.3
    executor.step_action(q16, 0.0666667)
    measured = session.joints.read_wm_state(session.sim.read_state().qpos)
    assert not np.allclose(measured[0], q16[0], atol=0.05)


def test_run_commands_two_rows(session):
    executor = Executor(session)
    executor.reset_interp()
    q16 = reset(session, chains=CHAINS)
    executor.reset_interp()
    t0 = session.sim.read_state().sim_time
    actions = np.stack([q16, q16], axis=0)
    executor.run_commands(actions, 0.0666667)
    t1 = session.sim.read_state().sim_time
    assert abs((t1 - t0) - 2 * 0.0666667) < 0.02