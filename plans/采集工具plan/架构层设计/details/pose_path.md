# collect/pose_path.py

**层级：** [人为轨迹计算层](../05-人为轨迹计算层.md) 内部的可替换对象。不是单独一层。

只做几何：4×4 序列加密。不知道时间、不知道 `action_dt`、不知道关节、不知道夹爪、不知道杯子。

## 这个文件做什么

定义插值协议，并给出第一份实现 `LinearPosePath`（分段线性）。以后换曲线只换这个文件里的类，`trajectory.compute` 的调用顺序不变。

## 需要开发的类型

### `class PosePath(Protocol)`

```python
def sample(self, poses: Sequence[np.ndarray], step_m: float) -> list[np.ndarray]: ...
```

**输入**

| 参数 | 类型 | 含义 |
| --- | --- | --- |
| `poses` | 长度 ≥ 1 的序列 | 每个元素 `(4, 4)`，已经是世界系绝对位姿。第一个、最后一个、以及中间每一个**关键点**都在这个序列里 |
| `step_m` | `float` | 空间步长，米。`> 0`。具体厘米由层外传入，本文件不写死 |

**输出：** `list[np.ndarray]`，每个 `(4, 4)`。

**必须满足**

1. `poses[0]` 是输出第一个，`poses[-1]` 是输出最后一个。
2. 每一个 `poses[i]` 都在输出里出现（同一位置的两个关键点会出现两次，供夹爪从开变合）。
3. 相邻输出位置的欧氏距离 ≤ `step_m + 1e-9`，零距离的相邻关键点除外。
4. 不写时间戳，不采样成固定 16 个点，点数可以超过 16。

**失败：** `step_m <= 0` → `ValueError`。`len(poses) == 0` → `ValueError`。某个元素不是 `(4,4)` → `ValueError`。

---

### `class LinearPosePath`

实现 `PosePath`。无状态，`__init__(self)` 不收参数。

**`sample(self, poses, step_m) -> list[np.ndarray]`**

对每一对相邻关键点 `A = poses[i]`、`B = poses[i+1]`：

```text
pA, pB = A[:3,3], B[:3,3]
d = ||pB - pA||
```

- `d < 1e-9`：不插中间点。输出里在 `A` 之后追加一份 `B` 的拷贝（位置姿态都等于 B；若 A 与 B 完全相同，就是重复一行）。
- 否则：`n = max(1, ceil(d / step_m))`。对 `k = 1 .. n`：
  - `α = k / n`
  - 位置 `p = (1-α) pA + α pB`
  - 姿态：本轮整段朝向已经相同，取 `B[:3,:3]`（或 `A[:3,:3]`，二者应相等）。**不要**在两点之间 slerp。非线性以后换别的 `PosePath`。
  - 拼 4×4 追加。

`k` 从 1 起，避免把 `A` 重复写进段内；整段开头先放 `poses[0]` 的拷贝。

`ceil` 保证最后一点精确落在关键点上，不会因为步长除不尽而停在关键点前面。

**数值**

返回的每个矩阵都是新数组。输入 `poses` 不要被原地改。

## 和别的文件怎么接

```text
trajectory.compute
    1. 把 Keypoint 解成绝对 4×4 列表 keypoints_T
    2. dense_T = path.sample(keypoints_T, step_m)
    3. 按段给 dense_T 贴夹爪开合（贴标签的逻辑在 trajectory.py，不在本文件）
```

本文件 **不准** import `arm_ik`、`session`、`mujoco`。只依赖 `numpy`。

## 不做

- 不按 `max_pos_speed` 拉时间。那是控制器里已有的 `JointTrajectoryInterpolator`，和本对象不是同一个东西。
- 不输出 16 维。
- 第一份实现就是直线。样条、圆弧以后另写一个类，实现同一个 `PosePath`。
