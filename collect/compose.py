from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path

# Copied from g1_33dof.xml <key name="stand">. Extra scene freejoint qpos is appended.
ROBOT_STAND_QPOS = (
    "0 0 0.793 1 0 0 0 "
    "0 0 0 0 0 0 "
    "0 0 0 0 0 0 "
    "0 0 0 "
    "0.2 0.2 0 1.28 0 0 0 "
    "0.0245 0.0245 "
    "0.2 -0.2 0 1.28 0 0 0 "
    "0.0245 0.0245"
)


def compose_xml(
    scene_xml: Path,
    robot_xml: Path,
    mesh_dir: Path,
    extra_key_qpos: Sequence[float] | None = None,
) -> tuple[Path, Path]:
    """Write a temporary wrapper MJCF. Returns (wrapper_path, tmp_dir)."""
    scene_xml = scene_xml.resolve()
    robot_xml = robot_xml.resolve()
    mesh_abs = mesh_dir.resolve()
    if (mesh_abs / "meshes").is_dir() and not (mesh_abs / "pelvis.STL").exists():
        mesh_abs = mesh_abs / "meshes"
    tmp_dir = Path(tempfile.mkdtemp(prefix="collect_compose_"))
    wrapper = tmp_dir / "session.xml"
    parts = [
        '<mujoco model="collect_session">',
        "  <compiler angle=\"radian\"",
        f'            meshdir="{mesh_abs}"',
        '            autolimits="true" boundmass="0.001" boundinertia="1e-8"/>',
        '  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>',
        "  <visual>",
        '    <headlight diffuse="0.6 0.6 0.6" ambient="0.1 0.1 0.1" specular="0.9 0.9 0.9"/>',
        '    <rgba haze="0.15 0.25 0.35 1"/>',
        '    <global azimuth="-140" elevation="-20"/>',
        "  </visual>",
        f'  <include file="{robot_xml}"/>',
        f'  <include file="{scene_xml}"/>',
    ]
    extra = list(extra_key_qpos or [])
    if extra:
        extra_s = " ".join(f"{float(x):.8g}" for x in extra)
        parts.extend(
            [
                "  <keyframe>",
                f'    <key name="stand_padded" qpos="{ROBOT_STAND_QPOS} {extra_s}"/>',
                "  </keyframe>",
            ]
        )
    parts.append("</mujoco>")
    parts.append("")
    wrapper.write_text("\n".join(parts), encoding="utf-8")
    return wrapper, tmp_dir
