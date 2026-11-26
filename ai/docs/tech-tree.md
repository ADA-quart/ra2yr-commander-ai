# 红警 2 尤里的复仇 —— 建造体系与科技树

> 本文是 AI 训练用的"游戏机制参考"。数据来源：
> 1. **游戏本体**：`env/dump_types.py` 从运行的游戏中导出（402 个建筑类型，含 cost / tech_level / prerequisites），原始表见 `logs/tech_tree_dump.txt`
> 2. **ModEnc**（命令与征服 MOD 百科）对 `Prerequisite` 的定义
> 3. **CnCNet 论坛**职业玩家（XMaDTanKX aka T-90、Sam-I-am）的 build order 讨论
> 4. **实测**：`env/build_bot.py` 在本机跑通的建造序列

---

## 1. 核心机制：Prerequisite（前置建筑）

**ModEnc 原文**（`rules(md).ini` 的 `Prerequisite` 字段）：

> Specifies a list of structures that must be owned by the house before this
> object can be built. Repeating the same BuildingType multiple times does not
> require you to own multiple instances of said building.
> （列出"要建造该对象前，玩家必须拥有的建筑"。同一建筑重复列出并不要求拥有多座。）

**实际含义**：

- 每条 `Prerequisite` 是一个**建筑清单**，是"或"关系（拥有其中任意一个即可）
- 前置不满足时，游戏侧边栏里的图标**不会出现**（或灰掉）
- 这就是"建筑解锁兵种/防御"的机制本体

**在 ra2yrcpp 里**：服务端每次下单都会调用游戏的 `HouseClass::CanBuild()` 复核，
不满足就抛 `unbuildable` ——所以**必须按依赖顺序建造，不能跳步**。

---

## 2. 建筑的功能与解锁关系（盟军，实测）

| 建筑 | 成本 | 耗电 | 作用 / 解锁 |
|---|---|---|---|
| **Allied Construction Yard**（建造厂） | 3000 | 0 | 一切建造的前提；由基地车展开 |
| **Allied Power Plant**（电厂） | 800 | 0（发电 +200） | 提供电力；**电力不足会拖慢全部生产** |
| **Allied Ore Refinery**（矿场） | 2000 | 50 | 采矿车自动采矿；主要经济来源 |
| **Allied Barracks**（兵营） | 500 | 10 | **解锁步兵**（大兵、工程师、火箭兵…） |
| **Allied War Factory**（重工） | 2000 | 25 | **解锁车辆**（坦克、矿车、基地车…） |
| **Airforce Command HQ**（空军指挥部/雷达） | 1000 | 50 | **解锁地图视野**、飞机、部分高级单位 |
| **Battle Lab**（作战实验室） | 2000 | 100 | **解锁高级单位与超级武器**（需要雷达） |
| **Service Depot**（维修厂） | 800 | 25 | 修理车辆 |

（以上顺序即 `build_bot.py` 实测跑通的序列：电厂 → 矿场 → 兵营 → 电厂 → 重工 → 雷达）

---

## 3. 标准开局顺序（职业玩家共识）

**CnCNet 论坛 T-90（2024）**：
> a basic Soviet BO would be, **Power, Barracks, Refinery, War Factory, Trucks + More Refineries, More Warfactories, Radar - Lab...**
> 但取决于地图、起始资金、矿点分布、对手是否 rush

**同帖 Sam-I-am（2024）**：
> generally: **Power, barracks, refinery, power, war factory, battle lab, nuclear reactor, industrial plant, service depot**
> Running low on power will slow you down significantly, so always keep some
> green in your power bar（**电力条保持绿色，变黄就说明拖慢了**）

**归纳三条原则**：
1. **电力优先**：没电什么都慢，电厂是第一优先级
2. **经济其次**：矿场 + 采矿车决定能撑多久
3. **军事第三**：兵营/重工解锁进攻手段，雷达提供视野，实验室解锁高级货

---

## 4. 游戏 API 暴露的字段含义

`pyra2yr` 查到每个 `ObjectTypeClass` 时能看到：

| 字段 | 含义 |
|---|---|
| `name` | 内部名（如 `Allied Barracks`） |
| `cost` | 造价 |
| `tech_level` | 科技等级门槛（遭战里由游戏设置决定） |
| `prerequisites` | 前置建筑索引表（游戏内部索引，**不是** rules.ini 里的字符串名） |
| `power_drain` | 耗电量（负值为发电） |
| `owner_flags` | 允许建造的阵营位掩码 |
| `build_category` | 侧边栏分类：`BUILD_CATEGORY_Structure/Tech/Resoure/Combat/…` |
| `build_limit` | 全局数量上限（2147483647 = 不限） |
| `required_houses` / `forbidden_houses` | 阵营限制 |

> ⚠️ **注意**：`prerequisites` 数组里的数字是**游戏内部索引**，
> 在带了 Ares/Phobos 的客户端里与 `rules.ini` 的字符串名不能一一对应
> （我们实测时看到"电厂的前置是某个步兵名"这种错位）。
> **判断能不能造就直接下单试**（`HouseClass::CanBuild` 会给出终审），
> 不要依赖这个索引表。

---

## 5. 建造的完整调用链（AI 侧）

```python
# pyra2yr 封装（ExManager）
await M.deploy_mcv()                                  # 基地车 -> 建造厂
t = find_type(state, r"Allied\s+Power\s+Plant")       # 找到建筑类型
coords = coord2array(conyard.get().coordinates)       # 建造厂坐标（numpy!）
await M.produce_and_place(t, coords)                  # 下单 + 等完成 + 找位置 + 放置
```

**内部经过三条协议命令**：
1. `ProduceOrder`（`PRODUCE_ACTION_BEGIN`）—— 下单，服务端 `CanBuild` 复核
2. `PlaceQuery` —— 查询可放置的格子（避开建筑/水域/地形）
3. `PlaceBuilding` —— 落地

---

## 6. 生产单位（兵营/重工出东西）

同样走 `ProduceOrder`，但**不需要**放置：

```python
await M.start_production(infantry_type)      # 步兵：兵营自动出兵
await M.start_production(vehicle_type)       # 车辆：重工自动出车
```

（`produce_and_place` 只用于建筑；单位由工厂自动产出到集结点）

---

## 7. 阵营与副官名

- 本机实测：`spawn.ini` 里 `Side=1` → 游戏内 `faction='Alliance'`（**盟军**）
- `Side=6` → 苏联系（伊拉克 `Arabs`）
- 阵营决定了**可用建筑与单位的前缀**（`Allied ...` / `Soviet ...` / `Yuri ...`）
- AI 侧要做的是：**先读当前 faction，再按对应前缀查找类型**

---

## 8. 参考

- ModEnc — Prerequisite: <https://modenc.renegadeprojects.com/Prerequisite>
- ModEnc — BuildingTypes: <https://modenc.renegadeprojects.com/BuildingTypes>
- CnCNet 论坛 — Soviet build order 讨论: <https://forums.cncnet.org/topic/12733>
- 游戏内导出表：`ai/logs/tech_tree_dump.txt`
