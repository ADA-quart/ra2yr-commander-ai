# 观测与规则卡片改造 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让学习者第一次"看得见规则"（造价/射程/伤害/护甲/科技）并"学得会等待"（NOOP 标签），同时让公平性可以从语料张量本身复验——全部在下一次花引擎时间（#66 重采）之前落定。

**Architecture:** 三个互不重叠的面：(1) 记录器不再把 NOOP 当死标签（已完成，见 Task 0）；(2) 编码器/语料张量：`grid[1]` 改块内取最大，并新增一张精确的 `entity_flags` int32 数组，使"敌方行是否 discovered"可从 npz 直接复核；(3) 策略：把 `runs/type_features.npz` 的 29 维规则卡片作为 buffer 注入实体编码与 item 头，卡片索引由已入库的 `entities[...,5]` 在 `forward` 内反量化得到，因此**所有调用点签名不变**。

**Tech Stack:** Python 3.11 conda env `ra2ai`（唯一允许的解释器 `C:\Users\Alpha\.conda\envs\ra2ai\python.exe`）、numpy、torch、`env/` 包、py 原生 assert 测试（无 pytest 依赖）。

**Spec:** `ai/docs/route-2026.md`（2026-10-23 两节：#99 判定与 P7 两臂表）、`C:\Users\Alpha\.qoder-cn\projects\C--Projects-hsjj\memory\ra2-learner-rule-knowledge-gap.md`（规则缺口与"不必重采"判据）、`ai/docs/goal-2026-10-23-fair-lan-commander.md`。

## Global Constraints

- 只允许 `C:\Users\Alpha\.conda\envs\ra2ai\python.exe` 跑脚本；默认 `C:\Python314` 缺 `ra2yrproto`，会伪装成引擎故障。
- 语料 `runs/commander_bc3.npz` 只读，md5 `b4f8e6a31494c67931939811668356bb`；任何测试都不得写回它。
- 全程禁止 `allow_pickle=True`。
- 采集/验证/训练批运行期间 `env/*.py` 只读；开批前用 `runs/_instance_guard.py --instance envN` 取 `GUARD_FREE`。
- 新张量一律走 `OBS_VERSION` 递增，且 loader 必须保留旧版本分支（旧 checkpoint 与旧语料要能继续评估）。
- 公平性红线：卡片是任何 LAN 玩家都能从游戏数据读到的静态信息；不得把引擎私有/隐藏状态变成特征。`entity_flags` 只用于**离线复核**，不进策略输入。
- 每个 Task 结束都要：跑自己的离线测试 + `python -m py_compile` + 一次 git 风格提交点（本仓库非 git，改为在 ledger 追加 `Task N: complete` 行并附 md5）。
- 测试必须真有断言（不是 print-only）；离线测试脚本要能被开批脚本的 preflight 直接调用（非零退出即拦截）。

---

### Task 0: 采集端 NOOP 免于死标签过滤（已完成，记录在此供审阅）

**Files:**
- Modify: `env/dagger_commander.py`（新增 `is_dead_label`，替换原 `dead_label = (...)` 内联式）
- Test: `env/test_dagger_labels.py`

**Interfaces:**
- Produces: `is_dead_label(teacher_ok: bool, executed_by_teacher: bool, commands: int, mode: int) -> bool`

已测：`TEST_DAGGER_LABEL_OK n=8`，`py_compile` 通过。根因证据：bc3 中 NOOP 合法 4090/4090 行、标签 0 行；`runs/dagger_bc3_env1.out.log` step=2450 处 `samples=174 / dead=252`。

---

### Task 1: `grid[1]` 块内取最大 + `entity_flags` 精确入库

**Files:**
- Modify: `env/commander_observation.py`（新增 `_resize_map_max`；`grid[1]` 改用它；`encode` 返回值新增 `entity_flags`）
- Modify: `env/dagger_commander.py`（`_dump()` 写入 `entity_flags`；`OBS_VERSION` 递增）
- Modify: `env/merge_commander.py`（合并时拼接 `entity_flags`；缺列时补零并打印 `MERGE_FLAGS missing=N`）
- Create: `env/test_obs_fairness.py`
- Create: `runs/_fair_check_corpus.py`

**Interfaces:**
- Consumes: `CommanderObservationEncoder.encode(snapshot, map_grid, type_kinds, own_house) -> dict[str, np.ndarray]`
- Produces:
  - `_resize_map_max(array: np.ndarray, size: int) -> np.ndarray`（float32，块内取最大）
  - `encode(...)` 返回 dict 多一个键 `"entity_flags"`：`np.zeros((cfg.max_entities,), dtype=np.int32)`，第 i 项 = 该实体对象的原始 flags 字（`objects` 行的第 6 列）
  - `OBJECT_FLAGS_DISCOVERED = 1 << 8`（从 `env/native_commander_adapter.py` 复用常量，不得重新硬编码字面量）
  - `OBS_VERSION = 4`

- [ ] **Step 1: 写失败测试**

`env/test_obs_fairness.py`：

```python
"""grid[1] must be the OR of its fine cells, and flags must survive encoding."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from env.commander_observation import _resize_map, _resize_map_max


def main() -> int:
    known = np.zeros((512, 512), dtype=bool)
    known[3, 3] = True                      # centre of coarse block (0, 0)
    known[8 * 5 + 5, 8 * 7 + 4] = True      # inside coarse block (5, 7)
    centre = _resize_map(known, 64)
    block = _resize_map_max(known, 64)
    checks = [
        ("centre-sample-misses", float(centre[0, 0]), 0.0),
        ("block-max-finds-it", float(block[0, 0]), 1.0),
        ("block-max-offset", float(block[7, 5]), 1.0),
        ("no-spread", float(block.sum()), 2.0),
    ]
    bad = [n for n, got, want in checks if got != want]
    for n, got, want in checks:
        print("TEST_FAIRNESS %-22s got=%s want=%s %s"
              % (n, got, want, "ok" if got == want else "FAIL"))
    if bad:
        print("TEST_FAIRNESS_FAIL %s" % bad)
        return 1
    print("TEST_FAIRNESS_OK n=%d" % len(checks))
    return 0
```

再加第二个断言块（同一文件内）：构造 3 个对象的 `snapshot`，其中一个敌方对象的 flags 带 `1 << 8`、一个不带、一个 ptr=0，`encode` 后断言
`out["entity_flags"].dtype == np.int32`、`out["entity_flags"][alive_rows] == 传入的原始字`（逐位相等，不做归一化），并断言 keys 含 `"entity_flags"`。
若 `map_grid` 为 `None`（无地图）也必须返回全零 `entity_flags`，不得 KeyError。

- [ ] **Step 2: 跑到失败**

Run: `C:\Users\Alpha\.conda\envs\ra2ai\python.exe env/test_obs_fairness.py`
Expected: `ImportError: cannot import name '_resize_map_max'`

- [ ] **Step 3: 实现**

`env/commander_observation.py`：

```python
def _resize_map_max(array: np.ndarray, size: int) -> np.ndarray:
    """Block-max map resize: a coarse cell is known if ANY fine cell is known.

    Nearest-neighbour picks one fine cell per 8x8 block, so a single known
    pixel lands on the coarse grid with probability 1/64 -- which is why 90.8%
    of visible enemy entity rows sat on coarse cells whose known channel read 0.
    """
    h, w = array.shape
    if h == 0 or w == 0:
        return np.zeros((size, size), dtype=np.float32)
    yi = (np.arange(size) * h / size).astype(np.int64).clip(0, h - 1)
    xi = (np.arange(size) * w / size).astype(np.int64).clip(0, w - 1)
    block = np.maximum.reduceat(array.astype(np.float32, copy=False), yi, axis=0)
    block = np.maximum.reduceat(block, xi, axis=1)
    return block
```

`grid[1] = _resize_map_max(known, cfg.grid_size)`，其余三个通道保持 `_resize_map` 不动（`grid[0]` 是 MOVE 合法性来源，44/44 实测结论基于中心采样，改了会让掩码语义漂移；`grid[2]` 是矿量，块内取最大会把 8×8 的矿当一整格）。

同一文件里在实体循环外分配：

```python
entity_flags = np.zeros((cfg.max_entities,), dtype=np.int32)
```

循环内 `entity_mask[i] = True` 之后：

```python
entity_flags[i] = int(row[6])
```

返回 dict 增加 `"entity_flags": entity_flags`。

- [ ] **Step 4: 跑到通过**

Run: `python.exe env/test_obs_fairness.py` → `TEST_FAIRNESS_OK n=...`
再跑既有回归：`python.exe env/_commander_policy_v2_test.py`（不得因新键失败）。

- [ ] **Step 5: 记录器与合并接上**

`env/dagger_commander.py`：`OBS_VERSION` 从当前值 +1；`_dump()` 的 `np.savez` 关键字里加 `entity_flags=<int32 [n, max_entities]>`（与 `entities` 同一批堆叠，来源是编码器输出 dict 的同一键）。若编码器输出缺该键（旧路径），打印 `DAGGER_FLAGS_MISSING` 并写零，不要抛异常打断采集。
`env/merge_commander.py`：对各局 `entity_flags` 做 `np.concatenate(axis=0)`，缺列的源补 `np.zeros(..., np.int32)` 并打印 `MERGE_FLAGS missing=<count>`。

- [ ] **Step 6: 离线复核脚本**

`runs/_fair_check_corpus.py`（只读，接受 `--npz`）：

```python
FAIR_CHECK rows_enemy=<int> discovered_set=<int> leaked=<int> obs_version=<int>
```

`leaked` = 敌方行中 `(flags & OBJECT_FLAGS_DISCOVERED) == 0` 的条数；`rows_enemy` = `entities[...,1] == 0` 且 alive 的行数。旧语料（无 `entity_flags`）打印 `FAIR_CHECK_UNAVAILABLE npz=...` 并退出 0（不是失败：那是版本差异，不是泄漏）。

- [ ] **Step 7: 记 ledger + md5**

在 `ai/runs/_sdd/plan-2026-10-23-recorder-labels-diversity/progress.md` 追加 `Task 1: complete` + 两个改动文件的 md5 + 测试输出行。

---

### Task 2: 规则卡片进策略（#88）

**Files:**
- Modify: `env/commander_policy_v2.py`
- Modify: `env/train_commander_bc_v2.py`
- Modify: `env/eval_commander_v2.py`、`env/eval_commander_v2_harness.py`、`env/dagger_commander.py`、`env/_bc_parity_check.py`、`runs/_abl_eval.py`（构造模型时传卡片）
- Create: `env/test_rule_card.py`

**Interfaces:**
- Consumes: `runs/type_features.npz` — `feats [1024, 29] float32`、`known [1024] bool`、`names [1024] <U48`、`item_dim [] int64 = 29`、`scalars [18] <U24`
- Produces:
  - `RULE_CARD_DIM = 29`
  - `load_rule_card(path: str = "runs/type_features.npz") -> tuple[torch.Tensor, torch.Tensor]`（返回 `(feats[1024,29] float32, known[1024] bool)`）
  - `CommanderPolicyV2(global_dim=16, hidden=256, max_slots=4096, rule_card: torch.Tensor | None = None)`；有卡片时 `entity_encoder` 输入维度 `ENTITY_DIM + 29`，item 头为卡片分解式；无卡片时与本 Task 之前**逐参数同构**（旧 checkpoint 必须继续可加载）。
  - `forward(grid, entities, entity_mask, global_vec, scenario=None)` **签名不变**；卡片索引在函数内部由 `entities[..., 5]` 反量化。

- [ ] **Step 1: 写失败测试**

`env/test_rule_card.py`，四个断言组（全部 CPU、随机权重、不训练）：

1. **索引反量化无损**：对 `k ∈ {0, 7, 1023}`，构造 `entities[...,5] = k/1024`，`_type_index(entities)` 必须等于 `k`；并断言 `rint((550/1024)*1024) == 550`。
2. **卡片真的进图**：同 batch、同 `entity_mask`，只把某一实体的 item_id 从"造价 200 的条目"换成"造价 800 的条目"（用 `feats` 里 cost 列区分），`logits["item_id"]` 至少有一个位置变化超过 `1e-6`；再断言 `rule_card` 不在梯度路径外的 buffer 上（`model.state_dict()` 含 `"rule_card"` 且 `known_buffers` 形状 `(1024,)`）。
3. **无卡片同构**：`CommanderPolicyV2(global_dim=16)` 的 `state_dict()` 键集合与改造前记录在测试里的 20 个键完全一致（防止顺手改架构）。
4. **checkpoint 往返**：`torch.save({"model": ..., "global_dim": 16, "rule_card": feats, "rule_card_known": known})` → `save_model`/重建路径（用 `env/eval_commander_v2.py` 里实际加载函数）→ 卡片张量逐位相等。

- [ ] **Step 2: 跑到失败**

Expected: `ImportError: cannot import name 'load_rule_card'`

- [ ] **Step 3: 实现策略**

`env/commander_policy_v2.py`：

```python
RULE_CARD_DIM = 29


def _type_index(entities: torch.Tensor, max_type_id: int = 1024) -> torch.Tensor:
    """Recover the integer item_id from the dequantised type column.

    entities[..., 5] was written as min(item_id / max_type_id, 1.0) in float32;
    every corpus id round-trips losslessly, so the card needs no new tensor and
    no new call-site argument.
    """
    return (entities[..., 5] * float(max_type_id)).round().long().clamp_(
        0, max_type_id - 1)
```

`__init__` 里：

```python
        self.rule_dim = int(RULE_CARD_DIM) if rule_card is not None else 0
        if rule_card is not None:
            card = rule_card.detach().float()
            if tuple(card.shape) != (1024, RULE_CARD_DIM):
                raise ValueError("rule card shape mismatch")
            self.register_buffer("rule_card", card)
        self.entity_encoder = nn.Sequential(
            nn.Linear(ENTITY_DIM + self.rule_dim, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 64), nn.ReLU(inplace=True),
        )
```

item 头：当 `self.rule_dim` 时，用分解式打分（保留一个 `item_bias` 承接记忆能力）：

```python
        if self.rule_dim:
            self.item_ctx = nn.Linear(hidden, RULE_CARD_DIM)
            self.item_bias = nn.Parameter(torch.zeros(ACTION_HEADS["item_id"]))
            del self.heads["item_id"]
```

`forward` 内，实体编码之前：

```python
        if self.rule_dim:
            card = self.rule_card[_type_index(entities)]
            e = self.entity_encoder(torch.cat((entities, card), dim=-1))
        else:
            e = self.entity_encoder(entities)
```

`logits` 组装处：

```python
        for name, head in self.heads.items():
            logits[name] = head(h)
        if self.rule_dim:
            logits["item_id"] = self.item_ctx(h) @ self.rule_card.T + self.item_bias
```

- [ ] **Step 4: 训练器接卡片**

`env/train_commander_bc_v2.py`：新增 `--rule-card`（默认 `runs/type_features.npz`，传 `none` 关闭），`load_rule_card()` 得到 `(feats, known)`；构造 `CommanderPolicyV2(..., rule_card=feats)`；保存 checkpoint 时写入 `rule_card=feats`、`rule_card_known=known`、`rule_card_dim=29`。`obs_version < 3` 的旧分支不动（它仍然用无卡片模型）。
每个调用点在构造模型处补 `rule_card=ckpt.get("rule_card")`（旧 ckpt 无该键 → `None` → 同构旧架构）。

- [ ] **Step 5: 跑到通过 + 冒烟训练**

Run: `python.exe env/test_rule_card.py` → `TEST_RULE_CARD_OK`
Run: 用现有 bc3 语料跑 200 step 冒烟 BC（`--no-balance --max-steps 200 --out runs/_smoke_card.pt`），断言：loss 单调下降（首尾差 > 0），且 `mode` 头 top-1 ≥ 0.5；打印 `SMOKE_CARD loss0=… loss1=… top1_mode=… item_top1=…`。

- [ ] **Step 6: 判据（不达标就停，不开重采批）**

冒烟模型在 `runs/_abl_eval.py` 的 in-corpus 档上必须把 `pred PRODUCE` 从 0.102 抬到 ≥ 0.18（标签 0.262），且 `item_id` top-1 ≥ 0.62（不低于 P5）。达不到就报"卡片未产生可测收益"，回到设计而不是重采。

- [ ] **Step 7: 记 ledger**

`Task 2: complete` + md5 + 冒烟与 `_abl_eval` 输出行。

---

### Task 3: 训练器 `--seed` 与重复臂（#97）

**Files:**
- Modify: `env/train_commander_bc_v2.py`
- Test: `env/test_bc_seed.py`

**Interfaces:**
- Produces: `--seed INT`（默认 `0`）；同一 seed 两次运行的最终 in-corpus `top1_mode` 与 `item_id` top-1 必须逐位一致；不同 seed 允许不同。
- Consumes: 现有 `--out`、`--no-balance`、DataLoader 构造点。

- [ ] **Step 1: 写失败测试**

`env/test_bc_seed.py`：以子进程方式（`subprocess.run([sys.executable, "env/train_commander_bc_v2.py", ...])`）跑两次同 seed 的 60-step 冒烟到 `runs/_seed_a.pt` / `runs/_seed_b.pt`，比较两者 `model` state_dict 的 `heads.mode.weight` 是否逐位相等；再跑一次 seed+1 断言**不**相等（否则说明 seed 根本没接上）。打印 `TEST_SEED same=… diff=… ok=…`。

- [ ] **Step 2: 失败→实现**

`random.seed / np.random.seed / torch.manual_seed / torch.cuda.manual_seed_all`，并把 `torch.Generator` 传给 DataLoader 的 `shuffle` sampler（DataLoader 的随机性来自 generator，不是全局 seed——只设全局 seed 是常见假复现）。`--seed` 写进 checkpoint 与报告 json。

- [ ] **Step 3: 通过 + 记 ledger**

`Task 3: complete`。

---

## 批前门禁（全部 Task 完成后才允许开 #66 重采）

1. `env/test_dagger_labels.py`、`env/test_obs_fairness.py`、`env/test_rule_card.py`、`env/test_bc_seed.py` 四个离线测试全绿，并钉进 `runs/_collect_bc3.sh` 后继脚本的 preflight。
2. `runs/_instance_guard.py --instance envN` 对每个采集臂返回 `GUARD_FREE`。
3. 各臂 `libra2yrcpp.dll` md5 == `406943897aba300b8f0ad354eca653e3`。
4. 重采后合并报告必须先打印：`label_mode` 直方图（NOOP 必须 > 0，预期 20–40%）、`PRODUCE` 占比、`FAIR_CHECK ... leaked=0`、`episode_outcome` 非 unknown 计数。任一条不满足 → 这批语料不进训练。
