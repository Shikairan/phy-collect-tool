# collect/judge.py

**层级：** [外环判断层](../08-外环判断层.md)

只读仿真层的 body 位姿。不调 IK、不调执行、不持有第二份 `MjData`。

**本轮 `scripts/run_collect.py` 不 import 本文件。** 杯子焊死、盒子还没有。函数仍按架构写完，供以后层外调用。

## 这个文件做什么

对当前一帧回答是或否。阈值、body 名全部由调用方传入。本文件不出现杯子、盒子的默认字符串。

## 需要开发的类型和函数

### `class Verdict`（`@dataclass(frozen=True)`）

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `ok` | `bool` | 是否满足 |
| `reason` | `str` | 失败时说明哪一项没过、实际数值是多少；成功可用 `"ok"` |

不要只返回 `bool`，层外丢段时需要 reason 打日志。

---

### `lifted(sim, body: str, finger_body: str, z0: float, min_dz: float, max_xy: float) -> Verdict`

**输入**

| 参数 | 含义 |
| --- | --- |
| `sim` | `SimEnv`，只读 |
| `body` | 被举的物体 body 名 |
| `finger_body` | 用来比水平距离的手指 / 腕 body 名。**不是** IK 的 Dex1 中点。调用方自己选一个仿真里存在的名字，例如 `left_dex1_finger_link_1` |
| `z0` | 调用方在合上之前自己记下的物体世界 z，米 |
| `min_dz` | 至少抬高这么多才算抬起，米 |
| `max_xy` | 物体原点与 `finger_body` 原点的水平距离上限，米 |

**计算**

```text
T_b = body_pose(sim, body)
T_f = body_pose(sim, finger_body)
z  = T_b[2, 3]
dx = T_b[0, 3] - T_f[0, 3]
dy = T_b[1, 3] - T_f[1, 3]
xy = hypot(dx, dy)
ok = (z >= z0 + min_dz) and (xy <= max_xy)
```

**输出：** `Verdict`。失败时 `reason` 写清 `z`、`z0+min_dz`、`xy`、`max_xy`。

**连接：** 只 import `body_pose`。禁止 `from collect.arm_ik import ...`。

---

### `inside_opening(sim, body: str, container: str, half_extents, local_offset) -> Verdict`

**输入**

| 参数 | 形状 | 含义 |
| --- | --- | --- |
| `body` | 名 | 物体 |
| `container` | 名 | 容器 |
| `half_extents` | `(3,)` | 容器局部系里开口盒子的半长，米 |
| `local_offset` | `(3,)` | 开口中心相对容器 body 原点的偏移，米 |

**计算**

```text
T_obj = body_pose(sim, body)
T_box = body_pose(sim, container)
p_w   = T_obj[:3, 3]
R     = T_box[:3, :3]
p_box = T_box[:3, 3]
p_local = R.T @ (p_w - p_box) - local_offset
ok = all(abs(p_local[i]) <= half_extents[i] for i in 0..2)
```

**输出：** `Verdict`。失败时带上 `p_local` 和 `half_extents`。

名字不存在时让 `body_pose` 抛 `KeyError`，本函数不改成 `ok=False`（那会把缺 body 伪装成「没进开口」）。

## 不做

- 不保存上一帧，`z0` 必须每次传入。
- 不发夹爪命令、不 `mj_step`。
- 不做谓词组合器、状态机。
- 不因为物体焊死而改 `body_pos`。
