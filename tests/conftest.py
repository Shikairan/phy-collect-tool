from pathlib import Path

import pytest

from collect.session import open_session, reset

PACKAGE_ROOT = Path("/home/data/wm-dex1/wm-dex1-mujoco")
CONFIG_PATH = PACKAGE_ROOT / "config_kitchen.yaml"


@pytest.fixture(scope="session")
def package_root():
    return PACKAGE_ROOT


@pytest.fixture(scope="session")
def config_path():
    return CONFIG_PATH


@pytest.fixture()
def session(package_root, config_path):
    s = open_session(config_path, package_root)
    reset(s, pin_base=True)
    yield s
    if s.sim is not None:
        s.sim.close()