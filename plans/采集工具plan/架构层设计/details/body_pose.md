# collect/body_pose.py

**层级：** [仿真层](../04-仿真层.md)

不重写 `wm_mujoco.sim_env.SimEnv`。本文件只补仿真层对外还缺的「按名字读写 body 位姿」，让上层不要自己散落 `mj_name2id`。

## 这个文件做什么

- 从正在跑的那一份 `MjData` 读某个 body 的世界系 4×4。
- 可选：改焊死物体的 `model.body_pos` 再 `mj_forward`（加载层 `reset` 的摆位回调会用）。
- 只碰传入的 `sim.model` / `sim.data`。不 `mj_step`，不创建第二份模型。

## 需要开发的函数

### `body_id(model, name: str) -> int`

**输入**

| 参数 | 类型 | 含义 |
| --- | --- | --- |
| `model` | `mujoco.MjModel` | 已 `open` 的那份 |
| `name` | `str` | MJCF / mjb 里的 body 名 |

**输出：** `int`，`mj_name2id(..., mjOBJ_BODY, name)` 的结果。

**失败：** id `< 0` 时 `raise KeyError(name)`。不要返回 -1 让上层静默用错。

**连接：** 本文件内部用。`set_body_pos`、`body_pose` 都先走这里。层外脚本不要直接调这个，除非调试。

---

### `body_pose(sim, name: str) -> np.ndarray`

**输入**

| 参数 | 类型 | 含义 |
| --- | --- | --- |
| `sim` | `SimEnv` | 必须已经 `open`，`sim.model` / `sim.data` 非空 |
| `name` | `str` | body 名，例如层外传入的杯子名 |

**输出：** `float64` 数组，形状 `(4, 4)`，齐次变换，世界系。

构造方式（不要用 `body_pos` 那份模型默认值，要用当前 `MjData`）：

```text
T[:3, 3]  = data.xpos[bid]
T[:3, :3] = data.xmat[bid].reshape(3, 3)
T[3, :]   = [0, 0, 0, 1]
```

返回拷贝，调用方改 T 不影响 `MjData`。

**失败：** `sim.data is None` → `RuntimeError("call open() first")`；名字不存在 → `KeyError`。

**连接**

| 调用方 | 怎么用 |
| --- | --- |
| `trajectory.compute` | 经 `frame_pose=lambda n: body_pose(sim, n)` 解关键点 |
| `judge.lifted` / `inside_opening` | 读物体和手指 body |
| `scripts/run_collect.py` | 组 `frame_pose`；`meta` 里可记当前杯位 |

禁止：IK 用这个函数当末端。手臂末端由 Pinocchio 的 Dex1 `OP_FRAME` 给出，不是某个 wrist body 的原点。

---

### `set_body_pos(sim, name: str, xyz: np.ndarray) -> None`

**输入**

| 参数 | 类型 | 含义 |
| --- | --- | --- |
| `sim` | `SimEnv` | 已 open |
| `name` | `str` | 焊死物体的 body 名 |
| `xyz` | 长度 3 的数组 | 写入 `model.body_pos[bid]`，单位米 |

写完立刻 `mujoco.mj_forward(sim.model, sim.data)`。不改 quat（厨房杯子 `thor_actor_61` 的 body 没有自由关节，只动平移）。

**输出：** 无。之后 `body_pose` 读到的就是新位置。

**连接：** 只给加载层的 `place` 回调用。本轮脚本可以不调（杯子先不改）。不要在执行层、记录层里调。

## 不做

- 不封装 `step` / `render_rgb` / `pin_floating_base`（已在 `SimEnv`）。
- 不读关节、不拼 16 维。
- 文件里不出现杯子、盒子的默认名字。
