## Task 4（可选、限时 20 分钟）: bc3 的 cell 标签能否离线回填

**Files:**
- Create: `runs/_retrofit_probe.py`

**Interfaces:**
- Consumes: `runs/commander_bc3.npz` 的 `entities[:, :, 2:4]`（归一化坐标）、`mask_target_cell`、`label_target_slot`
- Produces: 一个二值结论 `RETROFIT-OK` / `RETROFIT-ABORT`，决定"要不要为 targeting 再采一批"

**为什么要单独一个任务：** Task 2 只保证**以后**有 cell。如果 bc3 能离线补出来，今天就能用 4090 条
训一个带定位能力的先验，省一整批引擎时间；补不出来就明确放弃，不要拖成第二次采集的隐性理由。

**关键障碍：** `entities[i][2] = row[3] / (map_w * 256.0)`（`commander_observation.encode:71-76`），
而 `map_w/map_h` **没有入库**，所以只能把每轴一个未知尺度当自由参数，用 `mask_target_cell` 来定标。

- [ ] **Step 1: 写探针**

```python
"""Can bc3's attack labels be given a cell after the fact?  No engine needed.

The corpus stores each object's coordinate normalised by the map extent, but the
extent itself was never saved, so the fine cell is recoverable only up to one
unknown scale per axis.  `mask_target_cell` is the second source: legal =
passable and known, so the known region bounds the candidate width.  Assume a
square map (if the true map is not square the best legality fraction will be
poor and the probe aborts, which is a valid answer).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

d = np.load(AI / "runs/commander_bc3.npz", allow_pickle=False)
ent = d["entities"].astype(np.float64)
slot = d["label_target_slot"]
rows = np.nonzero(slot >= 0)[0]
vis = d["entity_mask"][rows, slot[rows]]
nx = ent[rows, slot[rows], 2]
ny = ent[rows, slot[rows], 3]
print("RETROFIT rows=%d visible=%.3f nx=[%.3f,%.3f] ny=[%.3f,%.3f]"
      % (rows.size, float(vis.mean()), nx.min(), nx.max(),
         ny.min(), ny.max()), flush=True)

# 2164 x 262144 int8 (~570 MB) once, then the coarse view (~9 MB) is what the
# width sweep reads.
cm = (d["mask_target_cell"][rows].reshape(rows.size, 512, 512)
      .reshape(rows.size, 64, 8, 64, 8).any(axis=(1, 3))
      .reshape(rows.size, 4096).astype(bool))
del d, ent
best = (0, -1.0, 0)
for width in range(64, 513):
    cx = np.clip((nx * width).astype(np.int64) // 8, 0, 63)
    cy = np.clip((ny * width).astype(np.int64) // 8, 0, 63)
    idx = cy * 64 + cx
    ok = cm[np.arange(rows.size), idx]
    legality = float(ok.mean())
    distinct = int(np.unique(idx[ok]).size)
    if legality > best[1]:
        best = (width, legality, distinct)
    if width % 64 == 0:
        print("RETROFIT w=%d legality=%.3f distinct=%d"
              % (width, legality, distinct), flush=True)
width, legality, distinct = best
print("RETROFIT_BEST width=%d legality=%.3f distinct_coarse=%d"
      % (width, legality, distinct), flush=True)
print("RETROFIT-ABORT" if legality < 0.90 or distinct < 50 else "RETROFIT-OK",
      flush=True)
```

- [ ] **Step 2: 跑**

Run: `C:\Users\Alpha\.conda\envs\ra2ai\python.exe runs/_retrofit_probe.py`
Expected: 6 行 `RETROFIT w=…` + `RETROFIT_BEST` + 一个 `RETROFIT-OK`/`-ABORT`

- [ ] **Step 3: 按结论分叉（不要两边都做）**

* `RETROFIT-OK` → 写 `runs/_retrofit_apply.py`：用最优 width 生成 `label_target_cell` 覆盖列，
  产出 `runs/commander_bc3c.npz`（复制原 npz + 替换该列），并在 Task 6 用 **bc3c** 训；
  采集批照常带 Task 2 的修复（两个都要，因为 width 是估的）。
* `RETROFIT-ABORT` → 不修 bc3，写进结论：targeting 只能靠 Task 5 的新语料；
  若新语料仍不满足 #218，改用 `_passable_near(adapter, adapter._object_cell(slot))` 作备选（教师侧，另开任务，本计划不做）。

---

