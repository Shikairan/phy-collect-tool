# collect/__init__.py

**层级：** 包入口，不属于七层中的任何一层。只做公开符号再导出，不放逻辑。

## 这个文件做什么

让层外脚本写：

```python
from collect import (
    open_session,
    reset,
    Session,
    body_pose,
    ArmIK,
    IkFailed,
    LinearPosePath,
    Keypoint,
    compute,
    Executor,
    EpisodeBuffer,
)
```

`judge` 的 `lifted` / `inside_opening` 本轮脚本不导入，但仍从包里能拿到，避免以后再改 `__init__`。

## 需要开发的内容

没有类、没有函数体。文件内容就是 import 再列入 `__all__`。

### 再导出清单

| 符号 | 来源 |
| --- | --- |
| `Session`, `open_session`, `reset` | `collect.session` |
| `body_pose`, `set_body_pos` | `collect.body_pose` |
| `ArmIK`, `IkFailed` | `collect.arm_ik` |
| `PosePath`, `LinearPosePath` | `collect.pose_path` |
| `Keypoint`, `compute` | `collect.trajectory` |
| `Executor` | `collect.execute` |
| `EpisodeBuffer` | `collect.record` |
| `Verdict`, `lifted`, `inside_opening` | `collect.judge` |

## 输入 / 输出

无。不接收参数，不创建 `SimEnv`。

## 和别的文件怎么接

被 `scripts/run_collect.py` 使用。本文件不得 `sys.path` 插入、不得读 yaml。路径处理放在 `open_session`。
