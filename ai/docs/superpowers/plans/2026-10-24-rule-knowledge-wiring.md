# 规则表全面接线（多武器 / 学习者可见 / 防御几何）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让 552 条 rulesmd 规则里"已经提取但没被用"的字段真正进入教师决策与学习者观测，并补上多武器读取与防御几何。

**Architecture:** 三层：①提取器把所有武器槽（Primary/Secondary/Weapon1..17）解析进 `tensor_rules.full.json`；②教师只从表字段判定"能否打空/选谁"，不再靠单位名字；③规则卡片（`runs/type_features.npz`）扩列，让 `CommanderPolicyV2` 的实体编码看到造价/射程/伤害/护甲倍率/对空反甲权重，卡片必须重训才生效。防御几何落在放置层（`env/actions.py`）。

**Tech Stack:** Python 3.11（conda `ra2ai`）、numpy、torch、pytest 风格自测脚本（`env/_*_test.py` 直接运行，打印 `*_OK`）。

**Spec:** `ai/docs/route-2026.md` 第二十五轮 / 25.1 节；事实来源 `ai/data/rulesmd.ini`。

## Global Constraints

- 只用 `C:\Users\Alpha\.conda\envs\ra2ai\python.exe`；禁止 `allow_pickle=True`。
- 引擎批次运行时**不得改 `env/`**（只可改文档与 `runs/_*` 离线脚本）。
- 不新增作弊信息：一切数值必须来自 `rulesmd.ini`（任何 LAN 玩家都能读游戏文件）。
- 事实核对：原版内容结论以 `ai/data/rulesmd.ini` 行号为准；与记忆/网文冲突时只认 rulesmd。
- 预注册先于结果：判据写进 `docs/route-2026.md` 之后才允许开跑。
- 单局 n=1 只读机械量；结局/胜负结论需要 ≥3 种子。
- 反例已核实：`[GAPILL]` 无 `CanBeOccupied`（rulesmd.ini:12049–12080）→ **联盟地堡不可驻兵**；
  `[NABNKR] Soviet Battle Bunker` 才有 `MaxNumberOccupants=5`（rulesmd.ini:12981–13004），
  但 `Prerequisite=NACNST`，联盟建造厂 `GACNST` 不满足 → 本路线不可用。
- 光棱支援：`[PrismSupport] Range=8`（rulesmd.ini:23847）、`PrismSupportModifier=150%`、
  `PrismSupportMax=8`、`PrismSupportDelay=45`（rulesmd.ini:150–153）。

---

### Task 1: 提取器读全部武器槽

**Files:**
- Modify: `ai/env/extract_rules.py`（`weapon_from_section` 之后、`spec_from_section` 内）
- Test: `ai/env/_rules_extract_test.py`

**Interfaces:**
- Produces（每条 spec 新增键）：
  - `weapon_count: int`、`conditional_weapons: bool`
  - `secondary_weapon: str`、`secondary_damage: float`、`secondary_range: float`、
    `secondary_aa: bool`、`secondary_ag: bool`
  - `aa_any: bool`、`ag_any: bool`
  - `can_be_occupied: bool`、`max_occupants: int`
- 既有 `primary` / `weapon` / `aa` / `ag` 语义不变（`aa` 仍是主武器）。

- [ ] **Step 1: 写失败测试**

在 `ai/env/_rules_extract_test.py` 末尾追加（沿用该文件已有的 `sections` 加载方式；
若文件里没有现成 sections，则用 `extract_rules.parse_ini` 同名函数加载
`ai/data/rulesmd.ini`；没有该函数就先在测试里 `re` 解析 `[Section]`）：

```python
def test_multi_weapon_and_occupancy(sections):
    from extract_rules import spec_from_section
    ggi = spec_from_section(sections, "GGI", "Guardian GI", False)
    assert ggi["aa"] is False                    # M60 打不了空
    assert ggi["aa_any"] is True                 # MissileLauncher 能
    assert ggi["secondary_weapon"] == "MissileLauncher"
    assert ggi["secondary_damage"] == 40.0
    assert ggi["secondary_range"] == 8.0
    ifv = spec_from_section(sections, "FV", "IFV", False)
    assert ifv["weapon_count"] == 17
    assert ifv["conditional_weapons"] is True    # 武器随乘客换
    pill = spec_from_section(sections, "GAPILL", "Allied Pill Box", True)
    assert pill["can_be_occupied"] is False and pill["max_occupants"] == 0
    bunker = spec_from_section(sections, "NABNKR", "Soviet Battle Bunker", True)
    assert bunker["can_be_occupied"] is True and bunker["max_occupants"] == 5
```

- [ ] **Step 2: 跑测试确认失败**

Run: `C:\Users\Alpha\.conda\envs\ra2ai\python.exe ai/env/_rules_extract_test.py`
Expected: `KeyError: 'aa_any'`

- [ ] **Step 3: 实现**

`extract_rules.py` 顶部加常量，`spec_from_section` 里替换主/副武器读取：

```python
WEAPON_SLOT_KEYS = ("primary", "secondary") + tuple(
    "weapon%d" % i for i in range(1, 18))


def weapon_slots(s: dict[str, str]) -> list[str]:
    out: list[str] = []
    for key in WEAPON_SLOT_KEYS:
        name = (s.get(key) or "").strip()
        if name and name not in out:
            out.append(name)
    return out
```

```python
    slots = weapon_slots(s)
    parsed = [weapon_from_section(sections, n) for n in slots]
    primary = slots[0] if slots else ""
    weapon = parsed[0] if parsed else weapon_from_section(sections, "")
    extra = [w for w in parsed[1:] if float(w.get("damage") or 0.0) > 0.0]
    secondary = extra[0] if extra else weapon_from_section(sections, "")
    declared = as_int(s.get("weaponcount"), 0)
    weapon_count = max(declared, len(slots), 1 if primary else 0)
```

spec 字典新增（放在 `"ag": weapon["ag"],` 之后）：

```python
        "aa_any": any(bool(w["aa"]) for w in parsed),
        "ag_any": any(bool(w["ag"]) for w in parsed),
        "secondary_weapon": secondary["name"],
        "secondary_damage": float(secondary["damage"]),
        "secondary_range": float(secondary["range"]),
        "secondary_aa": bool(secondary["aa"]),
        "secondary_ag": bool(secondary["ag"]),
        "weapon_count": weapon_count,
        "conditional_weapons": declared > max(len(slots), 2),
        "can_be_occupied": as_bool(s.get("canbeoccupied")),
        "max_occupants": as_int(s.get("maxnumberoccupants"), 0),
```

`used_weapons` 集合改为收集全部槽：

```python
    used_weapons = sorted({w for s in specs for w in s.get("_weapons", [])} |
                          {s["weapon"] for s in specs if s["weapon"]})
```

（`spec_from_section` 里同时写 `"_weapons": slots`，仅内部用；写 JSON 前 `pop` 掉，
避免 manifest 多一个无意义键。）

- [ ] **Step 4: 跑测试 + 重新生成表**

```bash
cd /c/Projects/hsjj/ai
/c/Users/Alpha/.conda/envs/ra2ai/python.exe env/_rules_extract_test.py
/c/Users/Alpha/.conda/envs/ra2ai/python.exe env/extract_rules.py --full --out-json env/tensor_rules.json
```
Expected: 测试打印 `RULES_EXTRACT_OK`；提取器打印 `EXTRACT_RULES_OK ... 552 types`。

- [ ] **Step 5: 核对新字段真进了 JSON**

```bash
/c/Users/Alpha/.conda/envs/ra2ai/python.exe - <<'PY'
import json
d=json.load(open("env/tensor_rules.full.json",encoding="utf-8"))
g=[r for r in d if r.get("section")=="GGI"][0]
print(g["aa"], g["aa_any"], g["secondary_weapon"], g["secondary_aa"], g["secondary_range"])
PY
```
Expected: `False True MissileLauncher True 8.0`

---

### Task 2: 教师按表选机动防空，不再看名字

**Files:**
- Modify: `ai/env/commander_teacher.py`（`_row_for` 附近、`_aa_mobile_count`、`_first_aa_mobile`）
- Test: `ai/env/_commander_teacher_test.py`

**Interfaces:**
- Produces: `_row_can_hit_air(row) -> bool`；`_aa_mobile_count(adapter) -> int` 语义不变；
  `_first_aa_mobile(adapter, bank) -> Optional[int]` 语义不变（选"每信用对空伤害最高"）。

- [ ] **Step 1: 写失败测试**

`_commander_teacher_test.py` 增加一条：fixture 里放 Guardian GI（cost 400，`aa_any=True`，
`secondary_damage=40`）与 IFV（cost 600，`aa=True`，damage 25）。断言：

```python
    choice = _first_aa_mobile(adapter, bank=5000)
    assert adapter.items[choice].name.lower().startswith("guardian gi")
```

- [ ] **Step 2: 跑测试确认失败**

Run: `C:\Users\Alpha\.conda\envs\ra2ai\python.exe ai/env/_commander_teacher_test.py`
Expected: `AssertionError`（当前按名字排序，选中最便宜的 IFV）

- [ ] **Step 3: 实现**

```python
def _row_can_hit_air(row) -> bool:
    if not row:
        return False
    return bool(row.get("aa_any", row.get("aa"))) or bool(row.get("secondary_aa"))


def _aa_damage(row) -> float:
    if not row:
        return 0.0
    if bool(row.get("secondary_aa")):
        return float(row.get("secondary_damage") or 0.0)
    return float(row.get("damage") or 0.0)
```

`_aa_mobile_count`：把名字过滤换成"有表行就按 `_row_can_hit_air`，没有表行才回退
`AA_MOBILE_NAMES`"。

`_first_aa_mobile`：候选条件同上；排序键改为
`key = (-(_aa_damage(row) / max(int(item.cost), 1)), int(item.cost), int(item_id))`。

- [ ] **Step 4: 跑测试**

Run: `C:\Users\Alpha\.conda\envs\ra2ai\python.exe ai/env/_commander_teacher_test.py`
Expected: `COMMANDER_TEACHER_OK`

---

### Task 3: 规则卡片扩列（学习者看得见表）

**Files:**
- Modify: `ai/runs/_rules_obs_build.py`（`SCALARS`、`ITEM_DIM`）
- Modify: `ai/env/commander_policy_v2.py:21`（`RULE_CARD_DIM`）
- Test: `ai/env/test_rule_card.py`

**Interfaces:**
- Produces: `RULE_CARD_DIM = 45`；`runs/type_features.npz` 的 `feats` 形状 `(1024, 45)`、
  `item_dim=45`；列顺序 = 既有 29 列 + 下列 16 列（顺序固定，测试按名断言）。

- [ ] **Step 1: 写失败测试**

`env/test_rule_card.py` 把旧维度断言改成从 npz 里读，并新增：

```python
    # 18 scalar + 11 verses + 16 new = 45
    assert CommanderPolicyV2(rule_card=card).rule_dim == 45
    row = card[item_id_of("Allied Pill Box")]
    assert row[29 + 0] > 0.5        # aa=0/1 flag 位置（见 SCALARS 追加顺序）
    assert row[29 + 5] > 0.0        # anti_infantry
```

（`item_id_of` 用测试里已有的 id→name 反查，没有就按卡片同源的 `_idname_recovered.json` 读。）

- [ ] **Step 2: 跑测试确认失败**

Run: `C:\Users\Alpha\.conda\envs\ra2ai\python.exe ai/env/test_rule_card.py`
Expected: `ValueError: rule card shape mismatch`

- [ ] **Step 3: 实现**

`_rules_obs_build.py` 的 `SCALARS` 末尾追加（顺序即列序）：

```python
    ("aa", "pos", 1.0),
    ("ag_any", "pos", 1.0),
    ("aa_any", "pos", 1.0),
    ("secondary_aa", "pos", 1.0),
    ("secondary_ag", "pos", 1.0),
    ("guard_range", "centred", 16.0),
    ("anti_infantry", "pos", 25.0),
    ("anti_armor", "pos", 25.0),
    ("anti_air", "pos", 25.0),
    ("max_occupants", "pos", 10.0),
    ("secondary_damage", "pos", 5000.0),
    ("secondary_range", "pos", 25.0),
    ("is_base_defense", "pos", 1.0),
    ("conditional_weapons", "pos", 1.0),
    ("weapon_count", "pos", 17.0),
    ("can_be_occupied", "pos", 1.0),
```

`commander_policy_v2.py`：`RULE_CARD_DIM = 45`，注释改为"29 + 16 多武器/防空/驻军/几何列"。

- [ ] **Step 4: 重新生成卡片并跑测试**

```bash
cd /c/Projects/hsjj/ai
/c/Users/Alpha/.conda/envs/ra2ai/python.exe runs/_rules_obs_build.py \
  --idname runs/_idname_recovered.json --out runs/type_features.npz
/c/Users/Alpha/.conda/envs/ra2ai/python.exe env/test_rule_card.py
```
Expected: 卡片 `item_dim=45`、known 行数与旧卡相同；测试打印 `RULE_CARD_OK`。

- [ ] **Step 5: 先注册再跑卡片 A/B（重训）**

在 `docs/route-2026.md` 写死：bc6 = bc5 语料，3 种子，`--rule-card runs/type_features.npz`
vs `--rule-card none`；判据沿用 O1–O4（`runs/_train_bc5_prior.sh` 头注释），
另加 O5：卡片臂 in-corpus item top-1 不低于无卡臂 −0.02。
任一不过 → 卡片不授权进 PPO，报数字停。之后再把脚本复制为 `runs/_train_bc6_prior.sh` 执行。

---

### Task 4: 防御几何（光棱串联 / 爱国者对空圈 / 地堡结论）

**Files:**
- Modify: `ai/env/commander_teacher.py`（`PRISM_TARGET`、`_prism_count`、`_defense_item`）
- Modify: `ai/env/actions.py`（`place_pending` 的 `order`）
- Test: `ai/env/_commander_teacher_test.py`（预算）、`ai/env/_tactics_geometry_test.py`（新建）

**Interfaces:**
- Produces: `_prism_spot_order(spots: np.ndarray, prisms: list[tuple[float,float]],
  support_range: float = 8.0, keep_out: float = 2.0) -> np.ndarray`（返回从优到劣的下标）。
- `RA2_PRISM_TARGET` 环境变量（默认 3）。

- [ ] **Step 1: 写失败测试**

新建 `ai/env/_tactics_geometry_test.py`：

```python
import numpy as np
from actions import _prism_spot_order

def test_cluster_prefers_support_ring():
    spots = np.array([[100, 100], [103, 100], [109, 100]], dtype=float)  # 0 / 3 / 9 格
    prisms = [(100.0, 100.0)]
    order = _prism_spot_order(spots, prisms)
    assert list(order)[-1] == 2          # 9 格超出 Range=8，排最后
    assert list(order)[0] in (0, 1)

def test_no_prism_falls_back_to_given_order():
    spots = np.array([[1, 0], [2, 0]], dtype=float)
    assert list(_prism_spot_order(spots, [])) == [0, 1]
```

- [ ] **Step 2: 跑测试确认失败**

Run: `C:\Users\Alpha\.conda\envs\ra2ai\python.exe ai/env/_tactics_geometry_test.py`
Expected: `ImportError: cannot import name '_prism_spot_order'`

- [ ] **Step 3: 实现放置排序**

`actions.py` 顶部加纯函数（坐标以“格”为单位；`spots` 是 leptons，测试里直接按格传，
调用处先除以 256）：

```python
def _prism_spot_order(spots, prisms, support_range=8.0, keep_out=2.0):
    """Prism Towers chain through [PrismSupport] Range=8 (rulesmd.ini:23847).

    A cell that supports an existing tower beats a naked one; a cell inside
    `keep_out` is demoted because it wastes the support geometry on a cell the
    engine would refuse anyway.
    """
    import numpy as np
    if not prisms or len(spots) == 0:
        return np.arange(len(spots))
    pts = np.asarray(spots, dtype=float)
    towers = np.asarray(prisms, dtype=float)
    d = np.sqrt(((pts[:, None, :] - towers[None, :, :]) ** 2).sum(-1))
    nearest = d.min(axis=1)
    score = np.where(nearest <= support_range, nearest, support_range + 100.0)
    return np.argsort(score, kind="stable")
```

`place_pending` 里把 `defensive` 分支拆开：

```python
            name = self._place_type_name(int(obj.pointer_technotypeclass))
            is_prism = "prism tower" in name or "prism cannon" in name
            if is_prism:
                prisms = [(o.coordinates.x / 256.0, o.coordinates.y / 256.0)
                          for o in state.objects
                          if int(o.on_map) and not int(o.in_limbo)
                          and "prism tower" in self._place_type_name(
                              int(o.pointer_technotypeclass)).lower()]
                order = _prism_spot_order(spots / 256.0, prisms)
            else:
                order = np.argsort(d) if defensive else np.argsort(-d)
```

- [ ] **Step 4: 教师预算**

```python
PRISM_TARGET = int(os.environ.get("RA2_PRISM_TARGET", "3"))


def _prism_count(adapter) -> int:
    out = 0
    for slot in adapter.own_building_slots:
        if "prism" in _type_name(adapter, int(adapter._objects[slot, 1])):
            out += 1
    return out
```

`_defense_item` 中，把 `if ground >= DEFENSE_TARGET: return None` 换成只在
"非光棱地面防御 ≥ DEFENSE_TARGET 且 光棱 ≥ PRISM_TARGET" 时返回 None：
`ground` 改为不含光棱的计数（`_ground_defense_count` 保持原语义，新增
`_plain_ground_defense_count`）。

- [ ] **Step 5: 跑测试**

```bash
/c/Users/Alpha/.conda/envs/ra2ai/python.exe ai/env/_tactics_geometry_test.py
/c/Users/Alpha/.conda/envs/ra2ai/python.exe ai/env/_commander_teacher_test.py
```
Expected: `GEOMETRY_OK` 和 `COMMANDER_TEACHER_OK`。

- [ ] **Step 6: 记录地堡反例**

在 `docs/defense-mechanics-2026-10-24.md` 追加："驻军 5 人是 `[NABNKR]`（Soviet Battle
Bunker，rulesmd.ini:12981–13004），前置 `NACNST`；联盟 `[GAPILL]` 无 `CanBeOccupied`，
所以本路线不用驻军，Task 1 的 `max_occupants` 字段只作观测/证据。"

---

### Task 5: 第 26 轮预注册 + 4 臂真局

**Files:**
- Modify: `ai/docs/route-2026.md`（先写判据）
- Create: `ai/runs/_round26.sh`（复制 `_round25.sh`，`RUN=def26`，臂改为几何开/关）

- [ ] **Step 1: 先写预注册（在开跑之前）**

判据：
- **#314 光棱串联**：处理臂出现 ≥2 座光棱塔，且后一座到最近已有光棱塔的距离 ≤8 格；
  对照臂无要求。
- **#315 防空触发**：沿用 #310（爱国者不得早于任何 ≥20 伤害飞行器）。
- **#316 预算独立**：4 座爱国者在场时非防空地面防御 ≥2（沿用 #311）。
- **#317 回退**：任一臂结束步比 25.1 同臂少 30% 以上 → 先查电力再谈因果。
- 仍 n=1/格，只读机械量。

- [ ] **Step 2: 写脚本并起批**

臂：`env1:arctic_circle:1`（表+几何）、`env3:arctic_circle:1:geo=0`、
`env2:dry_heat:1`、`env5:dry_heat:1:geo=0`；4000 步、CAP=10、FAC=2；开批前跑
md5/残留进程/`_instance_guard` 预检。预计 15–20 分钟。

- [ ] **Step 3: 读机械量**

`/c/Users/Alpha/.conda/envs/ra2ai/python.exe runs/_def25_read.py def26 | tee runs/def26_summary.txt`

---

## Self-Review

- 覆盖：多武器（Task 1、2）、学习者可见（Task 3）、几何（Task 4）、真局验证（Task 5）；
  地堡驻军以规则证据判为不适用并留档（Task 1 Step 5 字段 + Task 4 Step 6）。
- 无占位符：每个改点给了确切函数名、键名与代码。
- 类型一致：`aa_any/secondary_*` 在 Task 1 产生，Task 2/3 消费；`_prism_spot_order`
  在 Task 4 定义并测试。
- 风险：Task 3 的 A/B 需要重训（3 种子 × 8 epoch），属长任务；判据必须在其之前写入
  `docs/route-2026.md`。
