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

