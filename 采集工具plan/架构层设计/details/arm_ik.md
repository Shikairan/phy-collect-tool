# collect/arm_ik.py

**层级：** [IK 层](../06-IK层.md)

只被 [trajectory.py](trajectory.md) 调用。运动学和求解放在 **Pinocchio + CasADi**，不要自己写 `mj_jac` 迭代。

禁止：

- `from unitree_deploy...g1_arm_ik import G1_29_ArmIK`（那是真机仓，14 指 URDF，末端是腕前 5 cm 空架）。
- 解 `g1_body29_hand14.urdf`。
- 在 `sim.data` 上改 `qpos` 或 `mj_step`。
- Meshcat、`WeightedMovingFilter`、`pin.rnea`（采集不用可视化、不用滤关节、不用前馈力矩）。

## 这个文件做什么

- 加载**厨房那份** Dex1 URDF 到 Pinocchio。
- 锁腿、腰、双手夹爪、另一臂，剩下该臂 7 关节。
- 末端 `OP_FRAME` = Dex1 两指中点（`dex1_base`，相对 `wrist_yaw` 平移 0.0415 m）。
- `fk`：仿真 7 维 → Pinocchio FK → 乘上仿真骨盆 → 世界系 4×4。
- `solve`：世界系目标 → 变到骨盆系 → CasADi Opti → 7 维。失败 `IkFailed`。

## 需要的第三方库

`import pinocchio as pin`，`from pinocchio import casadi as cpin`，`import casadi`。

环境是 `unifolm-wma`。缺库就在这个 env 里装，不要改 Dual 源码、不要另开一份真机仓依赖。

## 需要开发的类型

### `class IkFailed(Exception)`

| 属性 | 类型 | 含义 |
| --- | --- | --- |
| `pos_err` | `float` | 解完后位置误差，米（Pinocchio 末端 vs 目标，骨盆系或世界系同一尺度） |
| `rot_err` | `float` | `pin.log3` 旋转误差模长，弧度 |
| `arm` | `str` | `"left"` 或 `"right"` |

不要返回 `None`，不要失败时把 `seed_q` 当成解。

---

### `DEX1_EE_OFFSET`

模块常量，`np.array([0.0415, 0.0, 0.0])`。来自厨房 URDF 的 `left_base_joint` / `right_base_joint`：`wrist_yaw_link` → `*_dex1_base_link`。

两根手指的 link 都接在这个 base 上、原点重合，对称滑动时中点就是 base。姿态与 `wrist_yaw_link` 相同。

这不是真机的 `[0.05, 0, 0]`。

---

### `class ArmIK`

#### `__init__(self, urdf_path, mesh_dir, joint_map, arm, *, pos_fail, w_trans, w_rot, w_reg, w_smooth, ipopt_max_iter, ipopt_tol)`

| 参数 | 类型 | 含义 |
| --- | --- | --- |
| `urdf_path` | `Path` | `package_root/assets/g1_29dof_mode_15_with_dex1_1/g1_29dof_mode_15_with_dex1_1.urdf` |
| `mesh_dir` | `Path` | 该 URDF 所在目录（Pinocchio 解析 mesh 用）。IK 不渲染，但仍要能 load |
| `joint_map` | `JointMap` | 只用来：该臂 7 个 `joint_name`、从 `MjData.qpos` 读种子、找 pelvis |
| `arm` | `"left"` 或 `"right"` | 决定锁哪 7 个关节、末端 frame 名字 |
| `pos_fail` | `float` | 解完位置误差大于此（米）→ `IkFailed`。由脚本传入 |
| `w_trans` / `w_rot` / `w_reg` / `w_smooth` | `float` | Opti 代价权重。真机仓是 50 / 1 / 0.02 / 0.1，脚本可先抄再改 |
| `ipopt_max_iter` / `ipopt_tol` | | 传给 CasADi。真机仓 50 / 1e-6，同样由脚本传入 |

构造步骤：

1. `robot = pin.RobotWrapper.BuildFromURDF(str(urdf_path), str(mesh_dir))`。这份 URDF 的根是 `pelvis`（没有 floating joint），和厨房钉住基座之后的运动学一致。
2. `lock` 列表 = URDF 里所有关节，去掉该臂 7 个。至少包括：左右腿各 6、腰 3、左右 `dex1_finger_joint_1/2`、另一臂 7 个。缺名字 → `RuntimeError`。
3. `reduced = robot.buildReducedRobot(lock, reference_configuration=zeros)`。厨房 stand 的腿腰是 0，和这个参考一致。
4. 断言 `reduced.model.nq == 7`。断言 7 个活动关节的名字（按 Pinocchio 顺序）与 `joint_map` 里该臂 7 个 `joint_name` **逐项相同**。对不上就 raise，不要静默重排。
5. `reduced.model.addFrame(pin.Frame(ee_name, reduced.model.getJointId(wrist_yaw_joint), pin.SE3(I, DEX1_EE_OFFSET), pin.FrameType.OP_FRAME))`。
   - 左：`ee_name="L_ee"`，关节 `left_wrist_yaw_joint`
   - 右：`R_ee`，`right_wrist_yaw_joint`
6. `self._ee_id = reduced.model.getFrameId(ee_name)`。
7. 建 CasADi：`cmodel = cpin.Model(reduced.model)`，`cdata = cmodel.createData()`。
   - `cq = SX.sym("q", 7)`
   - `cTf = SX.sym("tf", 4, 4)`
   - `cpin.framesForwardKinematics(cmodel, cdata, cq)`
   - `translational_error = cdata.oMf[ee_id].translation - cTf[:3,3]`
   - `rotational_error = cpin.log3(cdata.oMf[ee_id].rotation @ cTf[:3,:3].T)`
8. `opti = casadi.Opti()`。
   - `var_q` 长度 7；`var_q_last`、`param_tf` 为 parameter。
   - 约束：`bounded(lowerPositionLimit, var_q, upperPositionLimit)`。
   - 目标：`w_trans * ||trans||² + w_rot * ||rot||² + w_reg * ||var_q||² + w_smooth * ||var_q - var_q_last||²`。
   - `opti.solver("ipopt", {"ipopt": {"print_level": 0, "max_iter": ipopt_max_iter, "tol": ipopt_tol}, "print_time": False, "calc_lam_p": False})`。
9. 缓存 `self._qpos_adr`：`joint_map` 该臂 7 项的 `qpos_adr`，供 `fk`/`solve` 从 `MjData` 读种子。缓存 pelvis 的 body 名 `"pelvis"`（第一次用时 `mj_name2id`）。

**不持有** `MjModel` 的运动学副本。`MjData` 只提供：7 个臂角、pelvis 的 4×4。

---

#### `_T_world_pelvis(self, data) -> np.ndarray`

内部。`bid = mj_name2id(data 对应 model…)` —— `ArmIK` 需要知道 pelvis 的 xpos/xmat。构造时传入的 `joint_map.model` 就是厨房 `MjModel`，用它查 id：

```text
T[:3, 3]  = data.xpos[pelvis]
T[:3, :3] = data.xmat[pelvis].reshape(3, 3)
```

返回 `(4,4)` 拷贝。

世界系 ↔ 骨盆系：

```text
T_pelvis_ee = inv(T_world_pelvis) @ T_world_ee
T_world_ee  = T_world_pelvis @ T_pelvis_ee
```

---

#### `_q7_from_data(self, data) -> np.ndarray`

内部。`data.qpos[self._qpos_adr]`，形状 `(7,)`。厨房 sign=1、offset=0，与 Pinocchio 铰链角相同。

---

#### `_fk_pelvis(self, q7) -> np.ndarray`

内部。纯 Pinocchio，骨盆系 4×4：

```text
pin.forwardKinematics(reduced.model, reduced.data, q7)
pin.updateFramePlacements(reduced.model, reduced.data)
return reduced.data.oMf[ee_id].homogeneous.copy()
```

---

#### `fk(self, data: mujoco.MjData) -> np.ndarray`

**输入：** 已 `mj_forward` 的真仿真 `MjData`。只读。

**输出：** `(4, 4)` 世界系末端。

```text
q7 = _q7_from_data(data)
T_pelvis_ee = _fk_pelvis(q7)
return _T_world_pelvis(data) @ T_pelvis_ee
```

**连接：** `trajectory.compute` 用来取缺省朝向、空闲臂要保持的末端。`scripts/run_collect.py` 在 `compute` 之前用本函数对 `body_pose(..., "left_dex1_base_link")`（右臂对称）比一次位置。`judge` 不准调。

---

#### `solve(self, data: mujoco.MjData, target_T: np.ndarray, seed_q: np.ndarray) -> np.ndarray`

**输入**

| 参数 | 形状 | 含义 |
| --- | --- | --- |
| `data` | 真仿真 `MjData` | 只读骨盆 4×4。不写 qpos |
| `target_T` | `(4, 4)` | **世界系**目标，轨迹层解出来的点 |
| `seed_q` | `(7,)` | 该臂当前角，与 16 维里那一段相同 |

**步骤**

1. `T_pelvis_tgt = inv(_T_world_pelvis(data)) @ target_T`。
2. `opti.set_initial(var_q, seed_q)`。
3. `opti.set_value(param_tf, T_pelvis_tgt)`。
4. `opti.set_value(var_q_last, seed_q)`（平滑项贴种子，不是贴上一次 Opti 的内部状态）。
5. `opti.solve()`。
6. 若 CasADi 抛异常 → `IkFailed`（带上 seed 处的误差）。
7. `sol_q = opti.value(var_q)`，形状 `(7,)`。
8. 用 `_fk_pelvis(sol_q)` 对 `T_pelvis_tgt` 算 `pos_err`、`rot_err`。`pos_err > pos_fail` → `IkFailed`。
9. `return sol_q.copy()`。不要再做滑动平均。

**输出：** 该臂 7 维，给轨迹层拼 16 维。

**连接**

```text
trajectory.compute
    T_k 是 MuJoCo 世界系
    q_a = ik_active.solve(sim.data, T_k, seed_a)
    q_i = ik_idle.solve(sim.data, T_idle, seed_i)
        → 内部变到骨盆系，Pinocchio+CasADi 求解
        → 不碰 sim.data
```

`Executor` 不准调用。回放不准调用。

## 和真机 `G1_29_ArmIK` 的差别（对照用，不要拷文件）

| | 真机仓 | 本文件 |
| --- | --- | --- |
| URDF | `g1_body29_hand14.urdf` | 厨房 `g1_29dof_mode_15_with_dex1_1.urdf` |
| 末端 | 腕前 +0.05 m | Dex1 base +0.0415 m（两指中点） |
| 变量 | 双臂 14 维一次解 | 单臂 7 维 |
| 失败 | 退回当前角 | `IkFailed` |
| 滤波 / 力矩 / Meshcat | 有 | 无 |
| 源码 | Dual 仓，不改 | `collect/arm_ik.py` |

工具链相同：`pin.RobotWrapper`、`buildReducedRobot`、`cpin`、`casadi.Opti`、`ipopt`。

## 不做

- 不拼 16 维、不管夹爪开合。
- 不 `mj_jac`、不手写 DLS。
- 不 import Dual 真机仓模块。
