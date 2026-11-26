# collect/session.py

**层级：** [加载层](../03-加载层.md)

把 yaml、mjb、`JointMap`、站立策略、`Controller` 收成一次会话。调用方不再自己拼 `run_kitchen_reach.py` 里那串构造。

## 这个文件做什么

- 读场景 yaml（厨房默认 `config_kitchen.yaml`）。
- 构造并 `open` 已有的 `SimEnv`。
- 构造已有的 `JointMap`、`HoldQStandPolicy`、`Controller`。
- `reset`：keyframe → yaml 出生点（若有）→ 钉基座 → 抓住腿腰 → 返回站立 16 维。

不 `mj_step`，不解关键点，不解 IK，不写 episode，不摆杯子，不藏杂物。

## 需要开发的类和函数

### `class Session`

数据容器，不用写方法（可用 `@dataclass`）。

| 字段 | 类型 | 谁创建 | 谁读 |
| --- | --- | --- | --- |
| `sim` | `wm_mujoco.sim_env.SimEnv` | `open_session` | 执行层 `step`、记录层 `render_rgb`、轨迹层经 `body_pose` |
| `joints` | `wm_mujoco.joint_map.JointMap` | `open_session` | 记录层 `read_wm_state`；IK 读 `_entries` 的地址 |
| `control` | `wm_mujoco.controller.Controller` | `open_session` | 执行层 `set_action` / `compute` |
| `stand` | `wm_mujoco.controller.HoldQStandPolicy` | `open_session` | `reset` 里 `capture_stand`；之后由 `Controller` 内部读 |
| `config` | `dict` | `open_session` 读 yaml | 层外取 `wm.action_dt`、`limits.gripper_motor` |
| `package_root` | `pathlib.Path` | 调用方传入 | 解析 yaml 里相对 mjb 路径；`SimEnv(..., root=package_root)` |

`Session` 不持有 `ArmIK`、不持有 `EpisodeBuffer`。

---

### `_ensure_wm_mujoco(package_root: Path) -> None`

**内部函数。** 若 `import wm_mujoco` 失败，把 `str(package_root)` 插到 `sys.path[0]` 再试一次。不要改环境变量 `PYTHONPATH`。

**连接：** 仅 `open_session` 开头调用一次。

---

### `_apply_spawn_from_yaml(session: Session) -> None`

**内部函数。** 读 `session.config.get("kitchen")`。

- 同时有 `spawn_xyz`（长度 3）和 `spawn_quat_wxyz`（长度 4，wxyz）：写入 `session.sim.data.qpos[0:3]` 和 `[3:7]`，`qvel[:] = 0`，`mujoco.mj_forward`。
- 缺任一键：什么也不做。
- 不读 `mug_body`，不改任何物体 `body_pos`，不读 `hide_table_actors`。

厨房 yaml 里这两项是 `[1.57, -5.30, 0.793]` 和 `[0.70710678, 0.0, 0.0, 0.70710678]`。键名写在加载层，因为出生点属于场景复位，不是任务。

---

### `open_session(config_path: Path, package_root: Path) -> Session`

**输入**

| 参数 | 类型 | 含义 |
| --- | --- | --- |
| `config_path` | `Path` | 场景 yaml。厨房用 `/home/data/wm-dex1/wm-dex1-mujoco/config_kitchen.yaml` |
| `package_root` | `Path` | `/home/data/wm-dex1/wm-dex1-mujoco`。yaml 里 `sim.xml_path` 相对这里 |

**步骤（必须按这个顺序）**

1. `_ensure_wm_mujoco(package_root)`。
2. `yaml.safe_load` 读 `config_path`，得到 `cfg: dict`。
3. `sim = SimEnv(cfg, root=package_root)`；`sim.open()`。厨房是 mjb，`fixed_base` 必须为 false。
4. `joints = JointMap(sim.model, cfg["joint_map"])`。`order` 必须 16 项。
5. `stand = HoldQStandPolicy(sim.model, cfg["stand"])`。
6. `control = Controller(cfg, joints, stand, sim.model)`。不准改 `pd.traj_interp`。
7. 返回 `Session(sim, joints, control, stand, cfg, package_root)`。

**输出：** 尚未 `reset` 的 `Session`。

---

### `reset(session: Session, *, pin_base: bool = True) -> np.ndarray`

**输入**

| 参数 | 类型 | 含义 |
| --- | --- | --- |
| `session` | `Session` | `open_session` 的返回值 |
| `pin_base` | `bool` | 默认 True。在出生点写完之后调用 `sim.pin_floating_base(True)` |

没有 `place` 回调。

**步骤**

1. `session.sim.reset()`。按 yaml `sim.keyframe`（厨房是 `stand`）落到 keyframe。
2. `_apply_spawn_from_yaml(session)`。
3. 若 `pin_base`：`session.sim.pin_floating_base(True)`。必须在出生点之后，否则钉住的是 keyframe 里的骨盆。
4. `state = session.sim.read_state()`。
5. `session.stand.capture_stand(state)`。
6. `q16 = session.joints.read_wm_state(state.qpos)`，形状 `(16,)`。
7. `session.control.hold_q16(q16)`。
8. `return q16.copy()`。

**输出：** 站立 16 维。给 `trajectory.compute` 当 `q16_seed`。记录层不在这里拍图。

**连接**

```text
reset
  → sim.reset
  → 若有 spawn_*：写 qpos[0:7]，mj_forward
  → pin_floating_base
  → stand.capture_stand
  → hold_q16
  → 返回 q16
```

## 不做

- 不调用 `trajectory.compute`、`ArmIK`、`Executor`、`EpisodeBuffer`。
- 不拷贝 `set_mug` / `hide_table_clutter`。本轮脚本也不调它们。
- 不加载 Dual 权重、不 import `wm_policy`。
