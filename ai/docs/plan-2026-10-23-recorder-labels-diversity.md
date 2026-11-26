# 记录器标签修复 + 多样性归因 实施计划（2026-10-23）

> **For agentic workers:** REQUIRED SUB-SKILL: use `superpowers:subagent-driven-development`
> (recommended) or `superpowers:executing-plans` to run this plan task by task.
> 每一步用 checkbox（`- [ ]`）跟踪。

**Goal:** 把"目标位置根本没有标签、结局根本没有入库"这两个结构性缺欠在**下一次花引擎时间之前**修掉，
然后用一批 2 图 × 2 难度的小消融回答"我们缺的是数据量还是多样性"，并把 BC 先验按去掉均衡化的配方重训成可用的 P5 先验。

**Architecture:** 三件事解耦开：(1) 记录器（`env/dagger_commander.py` + `env/commander_contract_v2.py`
的纯函数）负责让**新语料**带上 `episode_outcome` 与 ATTACK 的 `target_cell`；(2) 离线度量工具
（`runs/_abl_eval.py`）负责把"标签覆盖率 / 不同值个数 / 掩码内 top-k"变成能打印的数字，这样塌陷
不会再被 top-1 平均掉；(3) `runs/_ablation.sh` Phase B/C 负责唯一需要引擎的那一小时。
标签永远只在"掩码合法"时写入，且不碰执行动作与采样身份。

**Tech Stack:** Python（conda `ra2ai`：`C:\Users\Alpha\.conda\envs\ra2ai\python.exe`）、PyTorch、NumPy、
Git Bash 驱动的 4 实例原生 RA2/YR 采集、`env/tensor_rules.full.json`。

**Spec:** [ai/docs/route-2026.md](C:\Projects\hsjj\ai\docs\route-2026.md) — rev 5 硬门禁序列。
本计划直接服务其中三条门禁：**Clean corpus**（要真 `episode_outcome`）、
**Evidence standard / Three-tier validation**（三档数字分开报）、以及 #88 之前的数据采集顺序。

**Global Constraints（每个任务都隐含遵守）：**

* 解释器只用 conda `ra2ai` 的 python；默认 `C:\Python314` 缺 `ra2yrproto`，会秒退伪装成引擎问题。
* 起局前固定动作：各实例 `libra2yrcpp.dll` md5 == `406943897aba300b8f0ad354eca653e3`，
  且 `gamemd-spawn-ra2yrcpp` 残留进程数为 0。
* **一个批在跑的时候不得编辑 `env/*.py`**（本轮已违反过一次，教训见下）。
* 采集/训练可直接开，但必须先写清判据与预计耗时；用户说"暂停/停止"后不得自行重开。
* 判据编号 **#203–216 已被 `runs/_ablation.sh` 与 `runs/_abl3_recipe.sh` 占用**，本计划从 **#217** 起。
* `C:\Projects\hsjj` **不是 git 仓库**（已核实 `.git` 不存在），所以本计划**没有 commit 步骤**：
  每个任务的收尾用"离线测试通过 + 结论写进对应 `runs/*.log`"代替。
* 吞吐预算：原生 1500 决策 ≈ 241 s/实例（≈6.22 决策/s），4 实例并行；
  `--sample-every 8` 下每局约产出 185–445 条标签。

---

## 复盘：本计划建立在哪些实测结论上

**结论 1 — BC 配方塌了，不是模型笨。** 部署时的动作选择是**掩码内 argmax**
（`logits + NEG*(~legal)`，`NEG = -1e30`），而旧训练同时做了两件事：按 `mode` 逆频率
`WeightedRandomSampler` 重采样 + `mode/group/queue/repeat` 的逆频率类权重。
在 bc3 的 in-corpus 验证集（episode 分组切分，n=456）上：

| 配方 | masked TOP1 (mode) | CE (mode) | 预测模式塌缩度 |
|---|---|---|---|
| 均衡（旧默认） | 0.000 / 0.002 / 0.193 | 1.945 / 2.633 / 2.457 | 1.000（恒定 ATTACK） |
| `--no-balance` | 0.550 / 0.550 / 0.550 | 1.016 / 1.046 / 0.989 | 1.000（恒定 ATTACK） |

恒定 ATTACK 时的 CE 恰等于标签熵 ≈1.018 —— 实测 0.989，说明模型只是学会了多数类，
而均衡化把稀有模式（SCOUT/DEPLOY/BUILD）在掩码里合法的时候顶成了 argmax。
欠训练对照：e3=0.550 → e20/lr3e-4=0.651，`target_cell` 仍是 0.000。

**结论 2 — "数据量曲线是平的"不再等于"数据没用"。** 多样性固定为 2 图 × 1 难度 × 1 开局时，
500→4090 条的平坦曲线是 per-env demo 数的预期形状（scaling-law 文献），
不能归因成"模仿到顶"。所以真正该测的轴是**多样性**，不是再采 8 局。

**结论 3 — 目标头不是"学得差"，是**没有监督**。本轮实测（`runs/commander_bc3.npz`，4090 条）：

```
mode         labelled=4090  legal_cols=10.5
group        labelled=4090  legal_cols=4.0
unit_slot    labelled= 146  legal_cols=28.1
target_slot  labelled=2164  legal_cols=74.8
target_cell  labelled= 145  legal_cols=1338.6   <-- 145 条全部是同一个值 7231
item_id      labelled=1780  legal_cols=22.7
queue        labelled=4090  legal_cols=3.3
repeat       labelled=4090  legal_cols=4.0
episode_outcome: key absent（merge 用 "unknown" 填了 4090 条）
mix: ATTACK .529 / PRODUCE .262 / BUILD .173 / SCOUT .035 / DEPLOY 0
```

三个新钉死的事实：

1. `label_target_cell` 在整库只有 **1 个不同值**（7231 = fine (x=7, y=14)），
   且 145 条的 `reason` 全是 `dagger:scout-visible-map` —— 即 `_first_passable_target` 的
   "第一个合法格"，侦察标签是一个固定坐标。`label_target_slot >= 0` 与 `label_target_cell >= 0`
   的**交集为 0**。
2. 根因在记录器而不是教师：`teacher_to_v2()`
   [env/dagger_commander.py:57-69](C:\Projects\hsjj\ai\env\dagger_commander.py#L57) 只在
   `target_x/target_y >= 0` 时写 `target_cell`，而 ATTACK 分支
   [env/commander_teacher.py:1696](C:\Projects\hsjj\ai\env\commander_teacher.py#L1696)、
   [:1740](C:\Projects\hsjj\ai\env\commander_teacher.py#L1740)、
   [:1749](C:\Projects\hsjj\ai\env\commander_teacher.py#L1749) 只带 `target_slot`。
   执行层本来就能从 slot 解出格（`_attack()` 在
   [env/native_commander_adapter.py:834](C:\Projects\hsjj\ai\env\native_commander_adapter.py#L834)
   就是这么做的），**只有标签没带**。
3. `episode_outcome` 从未写入 npz：`term_verdict` 在
   [env/dagger_commander.py:326](C:\Projects\hsjj\ai\env\dagger_commander.py#L326) 已由 DLL 的
   `terminal_kind` 判定，但 `_dump()` 的 payload（`:289-306`）没有这一列，
   `merge_commander.DEFAULT_FILLS`（[env/merge_commander.py:35](C:\Projects\hsjj\ai\env/merge_commander.py#L35)）
   就把 4090 行全填成 `unknown`。**rev-5 的"干净语料要带真结局"门禁（#92）至今物理上不可能过。**

**结论 4（操作教训）—— 批在跑的时候改 `env/*.py`。** 上一轮在 bc3 采集期间编辑了
`env/train_commander_bc_v2.py`。事后核查：bc3 只 import `dagger_commander` /
`native_commander_adapter` / `commander_teacher` / `merge_commander`，四者 md5 与 preflight 一致，
且无在跑进程 import 训练器 → 本批结论未被污染。但这是运气，不是流程：
所以 Task 1/2 的代码改动**必须在 Task 5 开批之前落定并跑过离线测试**，批期间 `env/*.py` 只读。

---

## 文献锚点：每个任务对应哪篇（撤回的也留名）

完整列表与原文引句在 [ai/docs/route-2026.md](C:\Projects\hsjj\ai\docs\route-2026.md) 的
*Literature anchors — imitation learning (external, 2026-10-23)*；这里只留与本计划绑定的映射。
**规则：论文引用必须先按 id 向 arXiv 取到标题/摘要才能进文档；只拿到标题的必须标"正文未读"，
不得作为任何任务的依据。** 本计划里被撤回的三条已写进文档，不靠"下次注意"。

| 锚点 | 改了本计划的哪一步 |
|---|---|
| [arXiv 2410.18647](https://arxiv.org/abs/2410.18647) Data Scaling Laws in IL for Robotic Manipulation（Lin et al. 2024） | **结论 2** 的归因改写 → Task 5 的 **#220** 判据写成 div1 / div3 在 held-out 上的 TOP1 差，而不是"这批改集后赢了几局"；也决定了 Task 4 只做 20 分钟探针，不变成第二次采集 |
| [arXiv 2407.15007](https://arxiv.org/abs/2407.15007) Is Behavior Cloning All You Need? Understanding Horizon in IL（Foster / Block / Misra） | 不生成任务；它是 Task 6 Step 4 那句"不在 P5 之前恢复 #60 PPO"的理由——验收 horizon 是 6000+ 决策，BC 误差随 horizon 放大 |
| [arXiv 2112.00950](https://arxiv.org/abs/2112.00950) Quantile Filtered IL（Brandfonbrener et al.），摘要原话 *"The choice of quantile provides a natural hyperparameter to trade off bias and variance of the improvement step."* | **Task 1 的边界**：`episode_outcome` 只写不筛。bc3 现在 15/15 全败，过滤没有可平衡的方差；等真有胜局再谈 `--win-only` / `--min-return` |
| [arXiv 1710.06542](https://arxiv.org/abs/1710.06542) / [2208.02376](https://arxiv.org/abs/2208.02376) / [2501.19116](https://arxiv.org/abs/2501.19116) 非对称 actor-critic | **标题命中，正文未读**。只对应"不在本计划里"那条 #60 前置核对，不支撑本计划任何一步 |

**撤回记录（不进任务，但留在文档里）：** "Pol et al., *Minding the Gaps*" 与
"Sanketi et al., *Filtered Behavior Cloning* (ICML 2025)" 四源零命中，
2026-10-23 再按 `ti:"Minding the Gap"` 扫 arXiv，15 条命中无一是模仿学习；
另有一条本轮新倒：称 IBRL（[arXiv 2311.02198](https://arxiv.org/abs/2311.02198)）
"证明优势过滤会掉模式覆盖"，对其摘要逐句问询的结果是**摘要无此句** → 该论断作废。

**明确采纳失败的一条：** pointer / 候选集动作头（把 `target_slot`/`target_cell` 做成对合法候选集合打分，
取代 4096 路 one-hot）。不换，理由是 `label_target_cell` 全库 distinct=1（见结论 3），
换头也学不出来 —— 先按 Task 2 修标签，再用 Task 3 的"掩码内 top-5 + distinct 计数"区分
"没监督"和"排序不对"。不确定性加权采样同理推迟。

---

## 文件结构（谁负责什么）

| 文件 | 本计划里的职责 |
|---|---|
| `env/commander_contract_v2.py` | 新增**纯函数** `label_with_target_cell()`：契约级"标签合法化"逻辑，零引擎依赖，可离线测 |
| `env/dagger_commander.py` | 记录器：payload 加 `episode_outcome`；存标签时调用 `label_with_target_cell`（只改入库 tuple） |
| `env/_recorder_payload_test.py`（新） | 上面两处的离线测试套件，`python -m env._recorder_payload_test` |
| `runs/_abl_eval.py` | 三档打分器：新增 per-head 覆盖率（labelled / distinct / 平均合法列数）与掩码内 top-5 |
| `runs/_retrofit_probe.py`（新） | 一次性可行性探针：bc3 的 ATTACK 标签能否事后补出 cell（不需要引擎） |
| `runs/_ablation.sh` | 多样性批（Phase B 采集 / Phase C 切片+训练+三档评估），本计划给它加两条判据与 preflight |
| `env/train_commander_bc_v2.py` | 只使用，不改（`--no-balance` 已在上一轮落地） |
| `env/eval_commander_v2.py` | 只使用，不改（`COMMANDER_V2_EVAL_RESULT modes=` 已经打印按模式的按压直方图，`:293-300`） |

---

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

## Task 2: ATTACK 标签补上 `target_cell`（掩码守卫，不碰执行与采样身份）

**Files:**
- Modify: `env/commander_contract_v2.py:13-14`（import 补 `replace`）、`:118` 之后新增函数
- Modify: `env/dagger_commander.py:22-25`（import）、`:431-441`（`samples.append`）
- Modify: `env/_recorder_payload_test.py`（新增 3 个用例）

**Interfaces:**
- Consumes: `mask["target_cell"]`（`native_commander_adapter.py:376` 构造，长度 `512*512`，
  合法 = passable ∧ known）、`adapter._object_cell(slot)`（`:483`，返回 fine cell 的 `(x, y)`）、
  `CommanderActionV2` 是 frozen dataclass
- Produces: `label_with_target_cell(correction, mask, object_cell) -> CommanderActionV2`；
  入库的 `action` tuple 第 5 位在"slot 可解且格合法"时变成 fine cell index，其余情况返回原对象。
  **`execute`、`teacher_ok`、`held`/`sample_every` 的身份比较一律继续用未增强的 `correction.tuple()`。**

- [ ] **Step 1: 先写失败的测试**

在 `env/_recorder_payload_test.py` 追加：

```python
from env.commander_contract_v2 import (MAP_CELLS, CommanderActionV2,
                                       label_with_target_cell,
                                       masked_valid_v2)


def cell_mask(legal: set[int]) -> dict:
    m = np.zeros(MAP_CELLS, dtype=np.int8)
    for c in legal:
        m[c] = 1
    return {"target_cell": m}


def test_object_target_gets_its_cell() -> None:
    # (x=3, y=7) -> fine cell 7*512+3.  The teacher only carries target_slot,
    # so this is the whole point of the helper.
    legal = {7 * 512 + 3}
    mask = cell_mask(legal)
    action = CommanderActionV2(mode=1, group=0, target_slot=11)
    got = label_with_target_cell(action, mask, lambda slot: (3, 7))
    assert got.target_cell == 7 * 512 + 3
    assert got.target_slot == 11
    assert masked_valid_v2(mask, got)


def test_illegal_cell_leaves_the_label_unchanged() -> None:
    # An enemy standing on unexplored or impassable ground would make the cell
    # head teach a press the executor rejects.  `teacher_ok` is computed with
    # masked_valid_v2() BEFORE this helper runs, so an unguarded write would
    # silently drop the label and fall the executed action back to NOOP.
    mask = cell_mask(set())
    action = CommanderActionV2(mode=1, group=0, target_slot=11)
    got = label_with_target_cell(action, mask, lambda slot: (3, 7))
    assert got.target_cell == -1
    assert got.tuple() == action.tuple()


def test_unresolvable_slot_does_not_raise() -> None:
    def boom(slot: int):
        raise IndexError(slot)
    action = CommanderActionV2(mode=1, group=0, target_slot=999)
    got = label_with_target_cell(action, cell_mask(set()), boom)
    assert got.target_cell == -1


def test_existing_cell_is_never_overwritten() -> None:
    action = CommanderActionV2(mode=1, group=0, target_slot=11, target_cell=42)
    got = label_with_target_cell(action, cell_mask({7 * 512 + 3}),
                                 lambda slot: (3, 7))
    assert got.target_cell == 42
```

并把 `main()` 改成调用这四个函数后再打印 `RECORDER_PAYLOAD_TEST OK`。

- [ ] **Step 2: 跑测试确认失败**

Run: `C:\Users\Alpha\.conda\envs\ra2ai\python.exe -m env._recorder_payload_test`
Expected: `ImportError: cannot import name 'label_with_target_cell'`

- [ ] **Step 3: 实现纯函数（放在契约模块，零引擎依赖）**

`env/commander_contract_v2.py` 第 9 行改为：

```python
from dataclasses import asdict, replace
```

在 `masked_valid_v2()` 之后追加：

```python
def label_with_target_cell(action: CommanderActionV2, mask: dict[str, Any],
                           object_cell) -> CommanderActionV2:
    """Attach the fine map cell of an object target to a recorded label.

    The rule teacher presses ATTACK with `target_slot` only, and the recorder
    builds `target_cell` from `target_x`/`target_y` -- which no attack branch
    sets -- so `commander_bc3.npz` holds 2164 attack labels with no cell and
    145 cell labels that are all one constant.  The cell head therefore carries
    no information about where an army is sent, and the deployed actor cannot
    be scored on it.

    Only the stored label is enriched.  The caller keeps `execute`, its
    `masked_valid_v2` check and its hold-sampling identity on the un-enriched
    tuple, so the engine sees the same press and one decision is still one
    label.  A cell the mask does not allow is left out: the adapter resolves
    the object itself (`native_commander_adapter._attack` reads the slot and
    only falls back to a cell), so a slot-only label stays correct.
    """
    if action.target_cell >= 0 or action.target_slot < 0:
        return action
    try:
        x, y = object_cell(int(action.target_slot))
    except (IndexError, KeyError, TypeError, ValueError):
        return action
    x, y = int(x), int(y)
    if not (0 <= x < 512 and 0 <= y < 512):
        return action
    cell = y * 512 + x
    m = mask.get("target_cell")
    if m is not None:
        flat = m.reshape(-1) if hasattr(m, "reshape") else m
        if cell >= len(flat) or not int(flat[cell]):
            return action
    return replace(action, target_cell=cell)
```

- [ ] **Step 4: 只在入库处调用**

`env/dagger_commander.py` 的 import 块（`:23-25`，已 import `CommanderActionV2, RepeatBin`）加上
`label_with_target_cell`。然后在 `samples.append({...})`（`:437-446`）之前加一行、并替换 `"action"` 字段：

```python
            record = label_with_target_cell(correction, mask,
                                            adapter._object_cell)
            samples.append({
                **obs,
                "action": record.tuple(),
```

同一段里 `held = 0` / `last_label = correction.tuple()` / `reason` 一律**不动**。
（若在 `samples` 的 tuple 上直接更新 `last_label`，敌方单位每决策移动会改变 tuple，
`should_sample` 的第一条件恒真，去重守卫作废 —— 这是本任务唯一会 silently 撑爆语料的改法。）

- [ ] **Step 5: 跑测试 + 全套离线回归**

Run:
```
C:\Users\Alpha\.conda\envs\ra2ai\python.exe -m env._recorder_payload_test && \
C:\Users\Alpha\.conda\envs\ra2ai\python.exe -m env._commander_teacher_test && \
C:\Users\Alpha\.conda\envs\ra2ai\python.exe -m py_compile env/dagger_commander.py
```
Expected: `RECORDER_PAYLOAD_TEST OK`；教师套件全绿（它自己打印通过行数）；compile 静默

- [ ] **Step 6: 记账**

#218 判据：Task 5 采完后，每个条件 npz 里
`mean(label_target_cell >= 0) >= 0.9 * mean(label_target_slot >= 0)`，
且 `distinct(coarse_cell(label_target_cell)) >= 50`。达不到就说明 slot→cell 解析在真局里大面积被掩码挡掉，
处理方式见 Task 4 的 `_passable_near` 备选。

---

## Task 3: `_abl_eval.py` 增加覆盖率、不同值个数与掩码内 top-5

**Files:**
- Modify: `runs/_abl_eval.py:47-90`（`score()`）、`:129-137`（打印）

**Interfaces:**
- Consumes: `CommanderBCDatasetV2.labels[name]` / `.masks[name]`（已是 numpy，CPU）
- Produces: 返回 dict 多两个键 `top5`、`cov`；日志多两行前缀 `ABL_COV`，`ABL_EVAL` 行内加 `top5_*`

- [ ] **Step 1: 在 `score()` 里先算覆盖率（循环外，纯 numpy）**

```python
    cov = {}
    for name in HEADS:
        lab = np.asarray(ds.labels[name])
        legal = lab[lab >= 0]
        cov[name] = (int(legal.size), int(np.unique(legal).size),
                     int(np.asarray(ds.masks[name]).sum(1).mean()))
```

`distinct == 1` 正是 bc3 `target_cell` 的病形状；把它变成工具输出，下次不用再靠人肉发现。

- [ ] **Step 2: 加掩码内 top-5（只对大头部）**

`score()` 内 `top5 = {n: 0 for n in HEADS}`、`wide_n = {n: 5 if ds.masks[n].shape[1] >= 256 else 0 for n in HEADS}`，
在现有 `hit[name] += ...` 之后：

```python
            if wide_n[name]:
                picks = (logits[name] + NEG * (~msk)).topk(5, dim=1)[1]
                top5[name] += int((picks[ok] == lab[ok, None]).any(dim=1).sum())
```

返回 dict 增加 `"top5": {n: top5[n] / max(1, legal[n]) for n in HEADS if wide_n[n]}`。
（`unit_slot` 4096 / `target_slot` 4096 / `target_cell` 4096-coarse / `item_id` 1024 的 top-1
在 145–2164 条标签下几乎必为 0；没有 top-5 就无法区分"没监督"和"排序不对"。）

- [ ] **Step 3: 打印**

`ABL_EVAL` 那行改为同时输出 top1 与 top5；紧随其后新增一行：

```python
            print("ABL_COV model=%s tier=%s %s" % (name, tier, " ".join(
                "%s=%d/%d/leg%.0f" % (h, cov[h][0], cov[h][1], cov[h][2])
                for h in HEADS)), flush=True)
```

格式即 `head=labelled/distinct/平均合法列数`。

- [ ] **Step 4: 在既有工件上验一次（不需要引擎）**

Run（用已存在的 bc3 rfull 验证集与 checkpoint）:
```
C:\Users\Alpha\.conda\envs\ra2ai\python.exe runs/_abl_eval.py \
  --model nobal=runs/abl3/bc3_nobal_rfull.pt \
  --val incorpus=runs/abl3/val_bc3.npz
```
Expected: 出现 `ABL_COV ... target_cell=145/1/leg1339`（distinct=1 复现），
`target_slot=2164/...`，且 `top5_target_slot` 有值。若 `145/1` 没出现，说明验证集切片把列丢了，先修工具。

- [ ] **Step 5: 记账**

#219：此后任何进 `docs/route-2026.md` 的模型数字，必须同时带 `ABL_EVAL` + `ABL_COV` 两行（缺覆盖率＝数字不可解释）。

---

## Task 4（可选、限时 20 分钟）: bc3 的 cell 标签能否离线回填

**Files:**
- Create: `runs/_retrofit_probe.py`

**Interfaces:**
- Consumes: `runs/commander_bc3.npz` 的 `entities[:, :, 2:4]`（归一化坐标）、`mask_target_cell`、`label_target_slot`
- Produces: 一个二值结论 `RETROFIT-OK` / `RETROFIT-ABORT`，决定"要不要为 targeting 再采一批"

**为什么要单独一个任务：** Task 2 只保证**以后**有 cell。如果 bc3 能离线补出来，今天就能用 4090 条
训一个带定位能力的先验，省一整批引擎时间；补不出来就明确放弃，不要拖成第二次采集的隐性理由。

**关键障碍（2026-10-23 实测推翻）：** 这里原本假设 `entities[i][2] = row[3] / (map_w * 256.0)`
（`commander_observation.encode:71-76`）里的 `map_w/map_h` **没有入库**，所以只能把每轴一个未知尺度
当自由参数、用 `mask_target_cell` 定标。实际它们就在 **`global_[:,6:7]`**
（`env/commander_observation.py:131-133` 写入 `map_w/512`、`map_h/512`），于是
`entities[slot,2] * map_w` 精确等于 `_object_cell()` 的 x —— cell 是**可确定的**，不是估计的。
探针因此只回答一个问题：要不要为回填再花一次引擎时间。答案是不花，回填走离线（见下面的实测结论）。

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

**实测结论（2026-10-23 跑完）：** 按简报的单全局尺度扫得到
`RETROFIT_BEST width=125 legality=0.466 distinct_coarse=31` → `RETROFIT-ABORT`（125 是内部最优，
边界 64/512 分别 0.028/0.000，两个门各自独立失败）。但简报的探针本身有两处错：`any(axis=(1,3))`
应为 `(2,4)`（与 `train_commander_bc_v2.coarse_mask:75-79` 一致，简报那版直接崩），
以及上面刚推翻的尺度假设 —— 语料里有 122 与 238 两种地图尺度，一个全局宽度只能拟合其中一层。
按 `global_[:,6]` 的逐行精确尺度重算是 **legality 0.872 / distinct 57**，且 `masked_ce` 会把掩码外的
标签梯度置零，所以残差是**覆盖率**问题不是**教错**问题（2164 条里约 1886 条能拿到可用定位标签）。
因此：`RETROFIT-ABORT` 只保留为"**不为此再采一批**"的答案，其"回填不可行"的理由作废（R13）；
精确回填另开 **#96 `runs/_retrofit_apply.py` → `runs/commander_bc3c.npz`**（写 **fine** index
`y*512+x`，因为 loader 会在读入时 coarse 化；已有 cell 的 145 条不覆盖）。

---

## Task 5: 开多样性批（`runs/_ablation.sh` Phase B/C）

**Files:**
- Modify: `runs/_ablation.sh` 的 preflight 段与 header 判据段
- 其余（Phase B 采集臂、Phase C 切片与三档评估）已写好，**不动配方**

**Interfaces:**
- Consumes: Task 1/2 落定后的 `env/dagger_commander.py`
- Produces: `runs/abl/div{1,3}_{train,val}.npz`、`runs/abl/bc_div{1,3}.pt`、
  `runs/abl_diversity.log`（三档数字 + 覆盖率）

- [ ] **Step 1: preflight 加上新离线测试**

在 `runs/_ablation.sh` 现有的 `"$PY" -m env._commander_teacher_test` 同一位置后加：

```bash
"$PY" -m env._recorder_payload_test || { echo "RECORDER-TEST-FAILED-ABORT"; exit 1; }
```

并把 `py_compile` 列表补上 `env/commander_contract_v2.py`。

- [ ] **Step 2: header 追加本批判据**

```
#   217 结局入库: merge 报告里 episode_outcome 的 unknown == 0(截断局除外),
#       且 4 个条件各自 win/loss 可分。
#   218 定位有标签: label_target_cell>=0 的行数 >= 0.9 x label_target_slot>=0 的行数,
#       且 coarse 后不同值 >= 50。
#   219 数字带覆盖率: 每个进文档的 ABL_EVAL 行必须配 ABL_COV 行。
#   220 多样性归因: div3(3 条件) 在 held-out(c4 组合)上的 masked TOP1(mode) 相对
#       div1(单条件) 提升 >= 0.05, 且 in-corpus 档不回退超过 0.02 —— 才允许把
#       "加地图/难度"写进路线; 提升 < 0.02 视为"多样性也不是瓶颈", 转 #79/#48 经济线。
```

- [ ] **Step 3: 开批（无需逐次批准，判据已写明）**

预算：Phase B = 4 臂 × 2 局 × ≤4000 决策。快路（死局为主）约 22 分钟；
慢路（活到 4000）约 45 分钟。**监控按 AGENTS.md：每轮 ≤5 次检查，检查间 `Start-Sleep 300`，只读 `-Tail`。**

- [ ] **Step 4: 跑 Phase C 并读三档**

Phase C 已含 in-corpus / near-map / near-difficulty / held-out 四档评估；
按 #220 的阈值给结论，**不许把四档平均成一个数**（rev-5 门禁）。

---

## Task 6: 重训 P5 先验并按三档 + 原生回放核对

**Files:**
- 只产出工件：`runs/commander_p5.pt`（数据源 = `runs/commander_bc3.npz`，或 Task 4 判定后的 `commander_bc3c.npz`）

- [ ] **Step 1: 训练（GPU，判据：预测模式跟住标签模式）**

```
C:\Users\Alpha\.conda\envs\ra2ai\python.exe -u env/train_commander_bc_v2.py \
  --data runs/commander_bc3.npz --out runs/commander_p5.pt \
  --no-balance --epochs 20 --lr 3e-4
```

耗时参照上一轮同档（`runs/abl3/long.log`），预计 ≤25 分钟。

- [ ] **Step 2: 离线三档评估**

用 Task 3 后的 `_abl_eval.py`；`--val` 传 in-corpus / near / held-out（held-out 由 Task 5 的 c4 提供；
若 Task 5 尚未跑完，本步骤先只报 in-corpus + near-map，并把缺档写进结论）。
通过条件：`collapse < 0.75`，`ABL_MIX` 的预测模式直方图与标签直方图逐模式差 ≤ 0.10，
`ce_mode < 0.95`。

- [ ] **Step 3: 原生回放核对（300 决策，1 个实例）**

```
C:\Users\Alpha\.conda\envs\ra2ai\python.exe -u env/eval_commander_v2.py \
  --model runs/commander_p5.pt --instance env1 --steps 300 --scenario none
```

起局前照例 md5 + 残留进程校验。读 `COMMANDER_V2_EVAL_RESULT ... modes=`（`:298-300` 已按压模式直方图）：
判据 = **不是单一模式**、`rejected == 0`、无 stale target。
注意：`accepted/rejected/commands` 只是 in-corpus 机械检查，按 rev-5 **不得**当泛化证据引用。

- [ ] **Step 4: 更新门禁状态**

`docs/route-2026.md` 的 Implementation status 表：把"Clean corpus"标为
**部分完成**（`episode_outcome` 已通、`HARVEST`/`RETURN` 已 0、target_cell 覆盖率按 #218 实测填），
并把 #220 的多样性归因结论写进去。**不要在 P5 之前恢复 #60 PPO**。

---

## 排期里唯一的真实风险：#88（规则进观测）与再采一次的诱惑

route-2026 把"Rule knowledge in the tensor"列为 P5 之前的门禁，而本计划马上要采一批新语料 ——
看起来像"要采两次"。拆开看：Task 5 的语料是**测量用**（每条件 480 条的池子，回答归因问题），
不是 P5 的晋级语料；晋级语料确实要在 #88 之后采。
更关键的是：#88 大概率**不需要重采** —— npz 存的是 `entities/grid/global_` 原始数组，
规则特征（cost/range/damage/armour）可以在 loader 侧按 `type_id` 从 `env/tensor_rules.full.json`
查表追加，`obs_version` 递增即可。
所以 #88 开工前**先做一个判据**：若规则特征能全部由"已入库数组 + 静态表"推出（不依赖额外引擎状态），
则现有与后续语料都继续可用；若推不出（例如需要逐武器字段），才允许排一次重采。
本计划不含 #88 的实现，只把这条判据钉在这里。

## 不在本计划里

* #79 ARMY_CAP / 收入档位 A/B、#48 DEPLOY+MCV 重建 —— 经济与存活线，等 #220 的结论决定优先级。
* 不确定性加权采样（用模型自身 CE 代替逆频率）作为第三条消融臂 —— 文献给的方向，
  但在 `--no-balance` 已经把 mode TOP1 从 0.002 抬到 0.550 之后，它不是当前瓶颈，不预先加。
* 非对称 critic 的合法性核对（#60 前置）—— 单独一个小任务，等 P5 先验可用再做。

## 自查（写完对照 spec 的结果）

1. **门禁覆盖**：Clean corpus → Task 1+2；Evidence standard（落地阶梯）→ 未被本计划改动，
   Task 6 Step 3 显式声明 `accepted/rejected` 不算泛化证据；Three-tier → Task 3+5+6；
   多样性归因（GameScaling 两级需求）→ Task 5 #220。#88 与 PPO 明确留给下一份计划。
2. **占位符**：无 TBD；唯一"未核实"的点是 `merge_commander` 对 `episode_outcome` 的字符串列合并形状，
   已在 Task 1 Step 4 用 `py_compile` + 现有审计分支（`:206`）覆盖，若真局报错按 `np.full(n, "unknown")`
   的同种 dtype 传即可（不猜实现，跑一次看报告）。
3. **类型一致**：`label_with_target_cell(action, mask, object_cell)` 全程同一个签名；
   `outcome_column(n, verdict)` 测试与实现同式；`cov[head] = (labelled, distinct, legal_cols)`
   与打印格式 `labelled/distinct/leg%.0f` 对齐；fine cell 一律 `y*512+x`，coarse 一律
   `(y//8)*64+(x//8)`（与 `train_commander_bc_v2.coarse_cell:66-72` 一致）。
