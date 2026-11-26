from pathlib import Path

import pytest

from collect.session import open_session, reset

COLLECT_ROOT = Path(__file__).resolve().parents[1]
WM_ROOT = Path("/home/data/wm-dex1/wm-dex1-mujoco")
SESSION_YAML = COLLECT_ROOT / "configs/sessions/empty_g1.yaml"
CHAINS = ["left_arm_dex1"]


@pytest.fixture(scope="session")
def package_root():
    return WM_ROOT


@pytest.fixture(scope="session")
def config_path():
    return SESSION_YAML


@pytest.fixture()
def session(package_root, config_path):
    s = open_session(config_path, package_root)
    reset(s, chains=CHAINS)
    yield s
    s.close()
