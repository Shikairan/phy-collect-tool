from collect.compose import compose_xml
from collect.session import REPO_ROOT, open_session
from tests.conftest import SESSION_YAML, WM_ROOT


def test_compose_loads_pelvis_and_marker():
    scene = REPO_ROOT / "scenes/empty_floor.xml"
    robot = WM_ROOT / "assets/g1_29dof_mode_15_with_dex1_1/g1_33dof.xml"
    mesh = robot.parent
    wrapper, tmp = compose_xml(scene, robot, mesh)
    try:
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(wrapper))
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis") >= 0
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_p1") >= 0
        n_pelvis = 0
        for i in range(model.nbody):
            if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) == "pelvis":
                n_pelvis += 1
        assert n_pelvis == 1
    finally:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)


def test_open_session_composes():
    s = open_session(SESSION_YAML, WM_ROOT)
    try:
        assert s.sim.model.nu == 33
        assert "target_p1" in s.scene.catalog
    finally:
        s.close()
