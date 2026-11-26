# collect/record.py

**层级：** [记录层](../09-记录层.md)

在 `Executor.step_action` **返回之后**只读仿真。不发命令、不 `mj_step`、不改 `qpos`、不调 IK。

`action` 记层外刚发给执行层的那一行。`state` 记这一拍结束时的实测。两者可以不一致，照实写。

## 这个文件做什么

缓存一整段 15 Hz 样本，成功才 `save` 成目录，否则 `discard`。

## 需要开发的类

### `class EpisodeBuffer`

#### `__init__(self, instruction: str, action_dt: float)`

| 参数 | 类型 | 含义 |
| --- | --- | --- |
| `instruction` | `str` | 整段共用的语言指令。由层外传入。本文件不写死 `Pack white cup into box.` |
| `action_dt` | `float` | 记入 `meta.json`，方便回放 |

内部列表，开始都为空：

| 成员 | 每拍追加 |
| --- | --- |
| `_t` | `float`，`sim.data.time`（capture 时刻，即该拍结束） |
| `_rgb` | `uint8` `(H,W,3)`，拷贝 |
| `_state` | `(16,)` 实测 |
| `_action` | `(16,)` 发出去的目标 |

还保存 `self.instruction`、`self.action_dt`。

---

#### `capture(self, sim, joints, action: np.ndarray) -> None`

**输入**

| 参数 | 类型 | 含义 |
| --- | --- | --- |
| `sim` | `SimEnv` | 已 open。本函数只调 `render_rgb` 和 `read_state` |
| `joints` | `JointMap` | `read_wm_state(qpos)` |
| `action` | `(16,)` | **刚刚**传入 `step_action` 的那一行，不是 `Controller` 内部 500 Hz 的 `q16_des` |

**步骤（顺序）**

1. `img = sim.render_rgb()`。`pixels` 已是 uint8 HWC。厨房相机名来自 yaml，本函数不写相机名。
2. `st = sim.read_state()`。
3. `q_state = joints.read_wm_state(st.qpos)`。
4. `q_act = np.asarray(action, dtype=np.float64).reshape(16).copy()`。
5. 追加：`st.sim_time`、`img.pixels.copy()`、`q_state.copy()`、`q_act`。

**输出：** 无。`len(_t)` 增加 1。

**失败：** `action` 不是 16 维 → `ValueError`。`sim.data is None` 让 `render_rgb` 自己抛。

**连接**

```text
for row in q16_list:
    executor.step_action(row, action_dt)     # 先下发并走完这一拍
    buf.capture(sim, joints, action=row)     # 再读图和实测
```

不要在 `step_action` 之前 capture：那会把「上一拍结束」的图配上「这一拍还没执行」的 action，和「拍结束时的 state + 本拍发出的 action」不一致。约定是：**capture 在 step_action 之后**，state 是本拍结束，action 是本拍命令。手臂可以还没走到 action。

---

#### `save(self, directory: Path, meta: dict) -> None`

**输入**

| 参数 | 含义 |
| --- | --- |
| `directory` | 本段目录，例如 `.../episodes/episode_000`。本函数 `mkdir(parents=True)` |
| `meta` | 层外给的 dict。本函数再写入 `instruction`、`action_dt`、`n_frames`。物体名、杯位由层外放进这个 dict，本文件不查 body |

`len(_t)==0` → `raise RuntimeError("empty episode")`，不建目录。

**写出**

```text
directory/
  meta.json
  images/
    000000.png
    000001.png
    ...
  state.npy          # [T, 16] float64
  action.npy         # [T, 16] float64
  timestamps.npy     # [T] float64
```

- PNG：`pixels` 是 RGB uint8。用 `PIL.Image.fromarray(rgb, "RGB").save(...)`。文件名 6 位零填充，与行号一致。
- npy：`np.save(..., allow_pickle=False)`。
- `meta.json`：UTF-8，`json.dump(..., indent=2, ensure_ascii=False)`。把传入 `meta` 浅拷贝后加入：
  - `instruction`
  - `action_dt`
  - `n_frames` = T
  - `state_shape` / `action_shape`

**输出：** 无。写完不清空缓存，调用方若要再采一段应 new 一个 `EpisodeBuffer`。

---

#### `discard(self) -> None`

清空四个列表。不删已经 `save` 出去的目录。本轮脚本在 IK 失败、或层外决定不要这段时调用。

## 不做

- 不 import `Executor`、`ArmIK`、`judge`。
- 不写力矩、接触力、腿腰。
- 不在 500 Hz 物理步上追加样本。
- 不把 `Controller` 诊断里的 `q16_des` 当成 action。
