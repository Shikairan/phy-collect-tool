# collect/execute.py

**层级：** [运动执行层](../07-运动执行层.md)

把一行 16 维绝对关节目标交给已有 `Controller`，再用真实动力学走完一个 `action_dt`。不等待手臂到达该行。

## 这个文件做什么

- `step_action`：下发一行 + 循环 `compute` / `sim.step` 直到仿真时间走过 `action_dt`。
- `run_commands`：对 `[T,16]` 每一行调一次 `step_action`（回放、以后模型吐出的 16 维）。

不渲染、不写 npy、不调 IK、不几何插值。图像和实测 state 由记录层在本层返回之后去读。

`pd.traj_interp` 保持 yaml 里的 true。不要在本文件里改 `session.config["pd"]`。

## 需要开发的类

### `class Executor`

#### `__init__(self, session: Session)`

**输入：** 加载层的 `Session`。保存引用：

| 成员 | 来自 | 用途 |
| --- | --- | --- |
| `self.sim` | `session.sim` | `read_state`、`step` |
| `self.joints` | `session.joints` | 第一拍 `set_action` 的 `q16_seed` |
| `self.control` | `session.control` | `set_action` / `compute` |
| `self._seeded` | `False` | 插值器是否已经用当前实测种子起步 |

不拷贝 `MjModel`。

---

#### `step_action(self, q16: np.ndarray, action_dt: float) -> None`

**输入**

| 参数 | 类型 | 含义 |
| --- | --- | --- |
| `q16` | `(16,)` float64 | 轨迹层某一行，或回放某一行。绝对关节目标，电机坐标 |
| `action_dt` | `float` | 这一拍仿真时长。厨房 yaml `wm.action_dt = 0.0666667`。由层外传入，本文件不读 yaml |

校验：`q16` 展平后长度 16；`action_dt > 0`。否则 `ValueError`。

**步骤**

1. `state = self.sim.read_state()`。`t0 = state.sim_time`。`t_end = t0 + action_dt`。
2. `q16 = np.asarray(q16, dtype=np.float64).reshape(16)`。
3. 第一次调用（`not self._seeded`）：
   ```text
   seed = self.joints.read_wm_state(state.qpos)
   self.control.set_action(q16, duration_s=action_dt, sim_time=t0, q16_seed=seed)
   self._seeded = True
   ```
   之后：
   ```text
   self.control.set_action(q16, duration_s=action_dt, sim_time=t0)
   ```
   已有 `Controller` 在 `traj_interp=true` 时会把这一行 `schedule_waypoint` 到大约 `t0 + action_dt`。若关节距离超过 `max_pos_speed * action_dt`，到达时刻可以晚于 `t_end`。本函数仍然只跑到 `t_end` 就返回，不把点加密，不把 `action_dt` 拉长。
4. `dt = float(self.sim.model.opt.timestep)`（厨房 0.002 s）。
5. 循环直到 `self.sim.read_state().sim_time >= t_end - 0.5 * dt`（避免多跨半步）：
   ```text
   st = self.sim.read_state()
   ctrl, _diag = self.control.compute(st, dt)
   self.sim.step(ctrl)
   ```
   `ctrl` 长度必须等于 `sim.model.nu`（厨房 33）。`compute` 内部已经把腿腰 `hold_q` 写进对应 actuator。
6. 返回 `None`。不要返回实测 q16（那是记录层的事）。

**禁止**

- `JointMap.write_wm_into_qpos` 当执行。
- 在循环里 `render_rgb`（记录层在返回后拍一张即可；执行中途 500 Hz 不存图）。
- 调 `ArmIK`。

**连接**

```text
run_collect
    executor.step_action(row, action_dt)
        → Controller.set_action          已有，traj_interp 开
        → loop:
              Controller.compute         PD + 力矩限幅
              SimEnv.step                仿真层，内部 pin_base
    buf.capture(...)                   记录层，本函数返回之后
```

---

#### `run_commands(self, actions: np.ndarray, action_dt: float) -> None`

**输入：** `actions` 形状 `[T, 16]`；`action_dt` 同上。

**步骤：** `for row in actions: self.step_action(row, action_dt)`。不在这里 `capture`。层外若要留档，自己在循环里调记录层。

`T==0`：直接返回。

**连接：** 回放脚本读 `action.npy` 后走这一条。不经过 `compute()`（轨迹层）和 `ArmIK`。

---

#### 复位后再跑

新的 `reset` 之后必须 `self._seeded = False`，否则插值器还握着上一段的时间轴。提供：

```python
def reset_interp(self) -> None:
    self._seeded = False
```

`scripts/run_collect.py` 在每次 `reset` 之后调一次。不要在 `step_action` 里根据仿真时间自动猜。

## 不做

- 不持有 `EpisodeBuffer`。
- 不判断抬起 / 进盒。
- 不为真机加等待、对齐、重发。
