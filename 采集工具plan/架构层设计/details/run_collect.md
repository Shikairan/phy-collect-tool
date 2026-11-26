# scripts/run_collect.py

**层级：** 层外调用。不是七层之一。允许出现杯子名、厘米数、指令字符串。

本轮只走通：复位（含 yaml 出生点）→ 对末端 → 算列表 → 逐行下发 → 记录。不调用 `judge`，不改杯子，不藏杂物，不加盒子，不重解。IK 没失败就落盘。

## 这个文件做什么

把各层公开接口按 [10-层间调用.md](../10-层间调用.md) 串起来。关键点表和末端对齐检查只存在这里。

## 需要开发的函数

### `main() -> int`

命令行可以暂时没有参数。固定路径：

| 用途 | 值 |
| --- | --- |
| yaml | `/home/data/wm-dex1/wm-dex1-mujoco/config_kitchen.yaml` |
| package_root | `/home/data/wm-dex1/wm-dex1-mujoco` |
| 输出根目录 | `/home/data/mujoco-collect-tool/episodes` |
| 指令 | `"Pack white cup into box."`（本轮只当字段，不表示进盒成功） |

环境：`conda activate unifolm-wma`，`MUJOCO_GL=egl`。不要改 `LD_LIBRARY_PATH`。

脚本顶部集中占位（看完第一条轨迹再改这里）：`STEP_M`、`z_approach`、`z_lift`、IK 的 `pos_fail` / 权重 / ipopt、以及 **`FK_POS_TOL`**（Pinocchio 与 MuJoCo 末端位置差上限，米）。

**步骤**

1. `session = open_session(config_path, package_root)`。
2. `q16 = reset(session, pin_base=True)`。加载层会写 yaml 出生点并钉基座。这里不要再传摆位，不要调藏杂物。
3. 从 `session.config` 读 `action_dt`、夹爪 `max`/`min`、`mug = cfg["kitchen"]["mug_body"]`。
4. 构造两个 `ArmIK`（厨房 Dex1 URDF）。不要 `import G1_29_ArmIK`。
5. `_check_ee_agree(session, ik_left, ik_right, FK_POS_TOL)`。超差则打印两边位置，`return 1`，不 `compute`。
6. `keypoints = _first_segment(mug)`。
7. `q16_list = compute(..., data=session.sim.data, ik_active=ik_left, ik_idle=ik_right, q16_seed=q16, frame_pose=lambda n: body_pose(session.sim, n), path=LinearPosePath(), ...)`。
   - `IkFailed`：打印误差，`return 1`，不建目录。
8. `executor = Executor(session)`；`buf = EpisodeBuffer(instruction, action_dt)`。
9. `for row in q16_list: executor.step_action(row, action_dt); buf.capture(session.sim, session.joints, action=row)`。
10. `buf.save(episode_dir, meta)`。`meta` 含 `mug_body`、`N`、`step_m`、`judged: false`。本轮无外环判断，IK 成功即落盘。
11. `session.sim.close()`；`return 0`。

---

### `_check_ee_agree(session, ik_left, ik_right, pos_tol: float) -> None`

只在本文件。`reset` 之后、`compute` 之前调用。

对左右各一次：

| 臂 | Pinocchio | MuJoCo |
| --- | --- | --- |
| 左 | `ik_left.fk(session.sim.data)[:3, 3]` | `body_pose(session.sim, "left_dex1_base_link")[:3, 3]` |
| 右 | `ik_right.fk(...)` | `right_dex1_base_link` |

欧氏距离 `> pos_tol` → `raise SystemExit` 或让 `main` `return 1`。reason 里写清两侧坐标和差值。

比的是 Dex1 base，与 IK 层 `OP_FRAME` 同一点。不要拿 `wrist_yaw_link` 或两指 mesh 去比。本函数不进 `arm_ik.py`。

---

### `_first_segment(mug_body: str) -> list[Keypoint]`

只在本文件。三个点，`arm="left"`，`frame=mug_body`：

| 顺序 | `position`（米，相对杯子） | `gripper` |
| --- | --- | --- |
| 1 | 杯口附近占位，例如 `(0, 0, z_approach)` | `open` |
| 2 | 与 1 相同 | `close` |
| 3 | 抬离，例如 `(0, 0, z_approach + z_lift)` | `close` |

不要第四个「停住」点。不要相对盒子的点。

---

### 和各层的连接

```text
open_session / reset          加载（yaml 出生点 + pin）
_check_ee_agree               层外：Pinocchio fk vs body_pose(dex1_base)
body_pose                     仿真
ArmIK（Pinocchio + CasADi）   IK
LinearPosePath + compute      人为轨迹计算
Executor.step_action          运动执行
EpisodeBuffer.capture / save  记录
judge                         本轮不调用
hide_table / set_mug          本轮不调用
```

回放以后另写脚本：`run_commands(action.npy)`。不要塞进本文件的 `main`。

## 不做

- 不把关键点表和 `FK_POS_TOL` 塞进 `collect/`。
- 不改 Dual、不调世界模型。
- 不在这里实现 IK 或 PD。
