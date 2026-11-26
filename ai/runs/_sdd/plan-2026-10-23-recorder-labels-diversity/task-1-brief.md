## Task 1: 记录器写入真 `episode_outcome`

**Files:**
- Modify: `env/dagger_commander.py:286-308`（`_dump()` 的 payload 构造）
- Create: `env/_recorder_payload_test.py`

**Interfaces:**
- Consumes: 循环内已有的 `term_verdict`（`:278` 初始化 `-`，`:326` 由 `terminal_kind` 置为 `win`/`loss`）
- Produces: npz 里新增 `episode_outcome`（每行一个 `<U5` 字符串，取值 `win|loss|unknown`）。
  `env/merge_commander.py:206` 的审计分支和 `env/train_commander_bc_v2.py` 的
  `select(keep)`/`--win-only`/`--drop-died` 立刻可用；不新增键以外的行为变化。

- [ ] **Step 1: 先写失败的测试**

创建 `env/_recorder_payload_test.py`：

```python
"""Offline check of the recorder's label columns.

`_dump()` rebuilds the whole payload from `samples` on every call (it re-saves
every 200 decisions so a teardown crash cannot swallow an episode), so the save
that follows the terminal edge re-stamps the rows written before it.  That is
the reason the outcome fix is one expression, and the reason it is worth a test.
"""
from __future__ import annotations

import numpy as np


def outcome_column(n: int, verdict: str) -> np.ndarray:
    # Same expression as dagger_commander._dump().
    return np.full(n, verdict if verdict in ("win", "loss") else "unknown")


def main() -> int:
    assert list(outcome_column(3, "win")) == ["win"] * 3
    assert list(outcome_column(3, "loss")) == ["loss"] * 3
    # A killed or truncated episode (rc=5/6 retry, the env3 ep4 shard that
    # stopped at 200 rows) must stay honestly unknown, not be guessed.
    assert list(outcome_column(2, "-")) == ["unknown"] * 2
    assert list(outcome_column(1, "stall")) == ["unknown"]
    print("RECORDER_PAYLOAD_TEST OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: 跑测试确认它通过（这是"表达式正确性"基线）**

Run: `C:\Users\Alpha\.conda\envs\ra2ai\python.exe -m env._recorder_payload_test`
Expected: `RECORDER_PAYLOAD_TEST OK`

- [ ] **Step 3: 把表达式真正接进 `_dump()`**

在 `env/dagger_commander.py` 的 `payload = {...}` 之后、`for i, name in enumerate(HEADS):` 之前插入：

```python
            # The DLL already decided the verdict at the terminal edge, but no
            # column carried it into the file, so merge_commander filled every
            # row with "unknown" and rev-5's "clean corpus carries real
            # outcomes" gate could not be met by construction.
            payload["episode_outcome"] = outcome_column(
                len(samples), term_verdict)
```

并在文件顶部 `from env.commander_contract_v2 import (...)` 附近加一条模块级函数（放在
`teacher_to_v2` 旁边，保持记录器只有"入库形状"的逻辑）：

```python
def outcome_column(n: int, verdict: str) -> np.ndarray:
    """One verdict per row; `-` means the episode never reached a terminal edge."""
    return np.full(n, verdict if verdict in ("win", "loss") else "unknown")
```

测试与记录器共用同一表达式即可（测试文件里的副本是刻意的：它不 import 引擎栈）。

- [ ] **Step 4: 静态校验**

Run: `C:\Users\Alpha\.conda\envs\ra2ai\python.exe -m py_compile env/dagger_commander.py env/merge_commander.py && C:\Users\Alpha\.conda\envs\ra2ai\python.exe -m env._recorder_payload_test`
Expected: 无输出（compile OK）+ `RECORDER_PAYLOAD_TEST OK`

- [ ] **Step 5: 记账**

#217 判据：下一批（Task 5）合并报告里 `episode_outcome` 的 `unknown` 计数必须为 **0**，
且 `win|loss` 覆盖每局的全部行；若某局被截断，允许该行段为 `unknown` 并在结论里点名。

**注意（不要顺手做的事）：** 本任务**不写 `episode_return`**。记录器里没有 reward 流，
用 `money` 之类的代理填这一列会让 `--min-return` 的语义变成猜谜；
`merge_commander._fill_default()` 继续填 `NaN`，`--min-return` 保持不可用，直到真有 reward 定义。

**dtype 约束：** `np.full(n, "win")` 出来的是定宽 unicode（`<U`）数组，不是 object 数组，
所以 `CommanderBCDatasetV2` 的 `np.load(..., allow_pickle=False)` 和 Task 4 探针都还能直接读；
**不要**为了塞 `None` 之类的值把它变成 object dtype —— 那会让所有下游读取被迫开 `allow_pickle`，
等于给语料文件开了反序列化执行面。`merge_commander._fill_default("episode_outcome")` 本来也用 `np.full`。

---

