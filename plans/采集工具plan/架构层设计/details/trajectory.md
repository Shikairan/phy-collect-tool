# collect/trajectory.py

**层级：** [人为轨迹计算层](../05-人为轨迹计算层.md)

人给的点 → 绝对位置 → `PosePath` 加密 → 逐点 IK → `[N, 16]` 关节列表。列表不带时间，不切 chunk。

本文件源码不出现杯子、盒子、路点编号。物体名只作为 `Keypoint.frame` 字符串传进来。

## 这个文件做什么

一次 `compute` 解调用方交来的整段。失败抛 `IkFailed`，不返回前缀。

## 需要开发的类型和函数

### `class Keypoint`（`@dataclass(frozen=True)`）

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `arm` | `"left"` 或 `"right"` | 这一段的活动臂。整段所有点必须同一只臂，否则 `compute` 开头 `ValueError` |
| `frame` | `str` | 坐标系 body 名，经 `frame_pose(frame)` 取 4×4 |
| `position` | `ndarray` 形状 `(3,)` | 在 `frame` 里的平移，**米**。厘米换算在层外做完再填 |
| `gripper` | `"open"` 或 `"close"` | 这个关键点自己的开合。中间插值点不读这个字段 |

没有姿态字段。朝向整段共用。

---

### `_make_T(R: np.ndarray, p: np.ndarray) -> np.ndarray`

内部。`R` `(3,3)`，`p` `(3,)` → `(4,4)`。

---

### `_gripper_value(flag: str, gripper_open: float, gripper_closed: float) -> float`

内部。`"open"` → `gripper_open`（厨房 yaml `limits.gripper_motor.max` = 5.45）；`"close"` → `gripper_closed`（`min` = 0）。其它字符串 → `ValueError`。

---

### `_stitch(q_left: np.ndarray, q_right: np.ndarray, g_left: float, g_right: float) -> np.ndarray`

内部。四段拼成 `(16,)`：

| 下标 | 内容 |
| --- | --- |
| 0:7 | 左臂 7 |
| 7:14 | 右臂 7 |
| 14 | 左夹爪电机 |
| 15 | 右夹爪电机 |

和 `joint_map.order` 一致。返回新数组。

---

### `_assign_gripper_per_sample(keypoints, dense_count_per_segment) -> list[str]`

内部。几何插值按段进行。第 `i` 段从关键点 `i` 到 `i+1`：

- 段内**不含终点**的点（含段起点，若它还没被前一段当作终点写下）：夹爪 = `keypoints[i].gripper`
- 段的终点：夹爪 = `keypoints[i+1].gripper`

这样「同一位置、开 → 合」在 `LinearPosePath` 里是零距离段，输出两行位姿相同、夹爪不同，中间没有半开。

实现时最简单：不要对整表一次 `sample` 再猜哪一行是关键点；改为

```text
dense_T = [T0]
grips   = [keypoints[0].gripper]
for i in range(len(keypoints) - 1):
    seg = path.sample([T[i], T[i+1]], step_m)   # 含两端
    for T_k in seg[1:-1]:
        dense_T.append(T_k)
        grips.append(keypoints[i].gripper)      # 中间点 = 段起点开合
    dense_T.append(seg[-1])
    grips.append(keypoints[i+1].gripper)        # 关键点行 = 它自己的开合
```

`path.sample` 仍按协议工作（两端都在输出里）。

---

### `compute(...) -> np.ndarray`

```python
def compute(
    keypoints: Sequence[Keypoint],
    *,
    data: mujoco.MjData,
    ik_active: ArmIK,
    ik_idle: ArmIK,
    q16_seed: np.ndarray,
    frame_pose: Callable[[str], np.ndarray],
    path: PosePath,
    step_m: float,
    gripper_open: float,
    gripper_closed: float,
    orientation: np.ndarray | None = None,
) -> np.ndarray:
```

架构文档里的 `compute` 没有 `data`。实现必须有它：`ArmIK.fk` / `solve` 要读当前 `MjData`。由层外传入 `session.sim.data`。本函数只读，不 `mj_step`、不改 `qpos`。

**输入**

| 参数 | 含义 |
| --- | --- |
| `keypoints` | 至少 1 个。本轮脚本给 3 个：到杯口（开）、同位置合上、抬离（合） |
| `data` | 真仿真 `MjData`，复位后、执行前的那一帧 |
| `ik_active` | 活动臂。本轮左手 → `ArmIK(urdf, mesh_dir, joints, "left", ...)`，内部 Pinocchio |
| `ik_idle` | 空闲臂。本轮右手，同一 URDF 另一个 `ArmIK` |
| `q16_seed` | `reset` 返回的 `(16,)` |
| `frame_pose` | `str → (4,4)`。默认 `lambda n: body_pose(sim, n)` |
| `path` | `LinearPosePath()` 或以后别的 `PosePath` |
| `step_m` | 米。层外传入 |
| `gripper_open` / `gripper_closed` | 电机坐标，层外从 yaml `limits.gripper_motor` 读 |
| `orientation` | 可选 `(3,3)`。`None` 时用 `ik_active.fk(data)[:3,:3]` |

**步骤（顺序不准改）**

1. 校验：`len(keypoints) ≥ 1`；所有 `arm` 相同；`q16_seed.shape == (16,)`；`ik_active` 的 `arm` 与关键点一致。
2. `R = orientation` 或 `ik_active.fk(data)[:3, :3].copy()`。
3. `T_idle = ik_idle.fk(data).copy()`。这是空闲臂整段要解向的末端。开算之后不再 `fk` 空闲臂。
4. 对每个关键点：`T_frame = frame_pose(kp.frame)`，必须是 `(4,4)`。`p_world = T_frame @ [x,y,z,1]`。`T_key = _make_T(R, p_world[:3])`。
5. 按上面的分段方式得到 `dense_T` 和 `grips`（`"open"`/`"close"` 列表，等长）。
6. 种子：
   - 活动臂 `seed_a = q16_seed[0:7]` 若 `arm=="left"` 否则 `q16_seed[7:14]`
   - 空闲臂 `seed_i` 取另一段 7 维
7. 对 `k, T_k in enumerate(dense_T)`：
   - `q_a = ik_active.solve(data, T_k, seed_a)`；`seed_a = q_a`
   - `q_i = ik_idle.solve(data, T_idle, seed_i)`；`seed_i = q_i`
   - 若活动臂是左：`q_left, q_right = q_a, q_i`，否则反过来
   - 活动夹爪 = `_gripper_value(grips[k], ...)`；空闲夹爪 = `q16_seed[14]`（左闲）或 `q16_seed[15]`（右闲）
   - `rows.append(_stitch(...))`
   - 任一次 `IkFailed` 立刻抛出，`rows` 丢弃
8. `return np.stack(rows, axis=0)`，形状 `[N, 16]`，`float64`。`N ≥ len(keypoints)`。

**输出：** 命令，不是实测关节。执行层每一行原样 `set_action`。记录层把这一行写成 `action.npy` 对应行。

**连接**

```text
run_collect
    q16_seed = reset(session)
    q16_list = compute(..., data=session.sim.data, frame_pose=λ n: body_pose(session.sim, n), path=LinearPosePath(), ...)
        → body_pose            仿真层只读
        → path.sample          pose_path.py
        → ik_active.fk/solve   arm_ik.py
        → ik_idle.fk/solve
    for row in q16_list:
        executor.step_action(row)
        buf.capture(..., action=row)
```

空闲臂每个点都 `solve` 向同一个 `T_idle`，种子用上一解，不是把 `q16_seed` 的 7 维原样钉死。

## 不做

- 不 `set_action`、不 `mj_step`、不渲染。
- 不 import `JointTrajectoryInterpolator`。
- 不在本文件里读 yaml、不填默认杯口厘米数。
- 本轮调用方只调一次。函数保持纯：同样输入同样输出（IK 副本不改真 `data`）。
