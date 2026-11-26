# 基地防御机制全表（2026-10-24）

结论先行：

1. **射程一直读得到，但没进决策。** 六种带武器的基地防御射程是 5.5 / 8 / 12 格（表在下），
   而教师的空间门是三个硬编码常数：16（警戒圈）、30（交战圈）、7（攻城圈），没有一个等于真实射程。
   `GuardRange` 在 6 个防御段里 **0/6** 声明，rulesmd 自己的注释写明"缺省=用武器射程"。
2. **对空/对地不是"名字叫 Patriot"决定的，是弹药段 `AA=` / `AG=` 决定的。**
   教师用名字串 `("patriot",)` 认防空（[commander_teacher.py:88](file:///C:/Projects/hsjj/ai/env/commander_teacher.py#L88)），
   而真正的数据是：爱国者/高炮的弹药 `AG=no`（**只能打空**），光棱塔/磁暴线圈/地堡 `AG=yes`（**只能打地**）。
3. **三族"关系"完全没建模**：光棱塔串联支援、磁暴线圈充能超载、战斗碉堡驻兵射击。
   `extract_rules.py` 产出的类型表只有主武器的扁平字段，`Secondary`、`AA/AG`、`GuardRange`、
   `PrismSupport*`、`Overpowerable`、`CanBeOccupied` 一个都没有（末尾有核验输出）。
4. **断电会关掉 5/6 种防御**，只有地堡不吃电。parallel1 env3 三座电厂负载 -35、
   四座爱国者全程不响，与 Kirov 三连灭军时间线吻合——这条已经在第二十四轮用 `build-power` 修了。

复现命令（离线，只读 rulesmd）：

```bash
cd ai && /c/Users/Alpha/.conda/envs/ra2ai/python.exe runs/_defense_audit.py
```

---

## 1. 防御数值表（rulesmd 直读）

`hits` 列：`B`=能打地面，`A`=能打空中；由主武器弹药的 `AG=` / `AA=` 推出。

| 段 | 名称 | 造价 | 电力 | HP | 科技 | 邻接 | 视野 | 射程 | 单发 | ROF | DPS | hits | 木/钢/混凝土 | 副武器 | 原版 AI i/a/air |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GAPILL | Allied Pill Box | 500 | 0 | 400 | 1 | 4 | 7 | 5.5 | 50 | 26 | 19.2 | B | 75/50/25% | – | 25/10/0 |
| NASAM | Allied Patriot Missile | 1000 | -50 | 900 | 4 | 4 | 10 | 12.0 | 75 | 55 | 13.6 | A | 0/0/0% | – | 0/0/25 |
| ATESLA | Allied Prism Cannon | 1500 | -75 | 600 | 6 | 2 | 8 | 8.0 | 120 | 45 | 26.7 | B | 50/50/50% | PrismSupport | 25/25/0 |
| NALASR | Soviet Sentry Gun | 500 | 0 | 400 | 1 | 4 | 7 | 5.5 | 50 | 26 | 19.2 | B | 75/50/25% | – | 25/10/0 |
| NAFLAK | Soviet Flak Cannon | 1000 | -50 | 900 | 4 | 2 | 5 | 12.0 | 40 | 20 | 20.0 | A | 0/0/0% | – | 0/0/25 |
| TESLA | Soviet Tesla Coil | 1500 | -75 | 600 | 5 | 2 | 8 | 7.0 | 200 | 80 | 25.0 | B | 50/50/50% | OPCoilBolt | 25/25/0 |
| NABNKR | Soviet Battle Bunker | 500 | 0 | 600 | 1 | 2 | 6 | – | – | – | – | 驻兵 | – | 驻兵射击 | 25/10/0 |
| YAGGUN | Yuri Gattling Cannon | 1000 | -50 | 810 | 4 | 4 | 10 | 见下 | – | – | – | B+A | – | Weapon1..6 | 25/10/25 |

来源行：[GAPILL](file:///C:/Projects/hsjj/ai/data/rulesmd.ini#L12049)、[NASAM](file:///C:/Projects/hsjj/ai/data/rulesmd.ini#L12091)、
[ATESLA](file:///C:/Projects/hsjj/ai/data/rulesmd.ini#L12142)、[NALASR](file:///C:/Projects/hsjj/ai/data/rulesmd.ini#L12844)、
[NAFLAK](file:///C:/Projects/hsjj/ai/data/rulesmd.ini#L12886)、[TESLA](file:///C:/Projects/hsjj/ai/data/rulesmd.ini#L12934)、
[NABNKR](file:///C:/Projects/hsjj/ai/data/rulesmd.ini#L12979)、[YAGGUN](file:///C:/Projects/hsjj/ai/data/rulesmd.ini#L13590)。

**最有用的一列是"原版 AI i/a/air"**：Westwood 的 AI 自己就是按这三组抽象值选防御的
（`AntiInfantryValue/AntiArmorValue/AntiAirValue`，rulesmd 注释："just help the AI pick the right base defense"）。
它等于一份**官方先验**：地堡/哨戒炮=25/10/0，爱国者/高炮=0/0/25，光棱塔/磁暴线圈=25/25/0。
我们的教师可以直接拿它当"该盖哪种防御"的权重，而不是按价格或名字。

## 2. 射程：`GuardRange` 缺省 = 武器射程

rulesmd 在 [data/rulesmd.ini:3511](file:///C:/Projects/hsjj/ai/data/rulesmd.ini#L3511) 写明：

```
; GuardRange = distance to scan for enemies to attack (def=use weapon range)
```

6 个武装防御段 **全部没有** `GuardRange`，所以引擎用武器 `Range`：地堡/哨戒炮 5.5、
光棱塔 8、磁暴线圈 7（充能 8）、爱国者/高炮 12（仅对空）。
教师现在用 `BASE_THREAT_CELLS=16`（[commander_teacher.py:1042](file:///C:/Projects/hsjj/ai/env/commander_teacher.py#L1042)）、
`ENGAGE_CELLS=30`（[:1118](file:///C:/Projects/hsjj/ai/env/commander_teacher.py#L1118)）、
`STRUCTURE_CELLS=7`（[:1067](file:///C:/Projects/hsjj/ai/env/commander_teacher.py#L1067)），
数字看起来接近，但**方向和对象都不对**：16 格用来判"敌人威胁老家"，而真正该问的是
"这一波敌人是否落在**每一座已建成防御各自**的 `range` 覆盖内"。16 格既高估了地堡（5.5），
又低估了爱国者（12 格对空）。

## 3. 对空/对地：数据在弹药的 `AA=` / `AG=`

| 弹药 | AA | AG | 用途 |
|---|---|---|---|
| AAHeatSeeker | yes | **no** | 爱国者 RedEye2（[25663](file:///C:/Projects/hsjj/ai/data/rulesmd.ini#L25663)） |
| FlakProj | yes | **no** | 苏军高炮 FlakWeapon（[25820](file:///C:/Projects/hsjj/ai/data/rulesmd.ini#L25820)） |
| Invisible3 / Invisible2 | yes | yes | 加特林炮等两用 |
| Invisible4 / MedusaProjectile | yes | **no** | 纯对空 |

所以"爱国者是防空"不是名字，是 `AG=no`；地堡/光棱/磁暴/哨戒是 `AA` 不设 → 只能打地。
教师现在 `_is_aa_type` 按 `AA_NAMES=("patriot",)` 和 `AA_MOBILE_NAMES=("ifv","guardian gi")` 匹配
（[commander_teacher.py:88](file:///C:/Projects/hsjj/ai/env/commander_teacher.py#L88)、[:97](file:///C:/Projects/hsjj/ai/env/commander_teacher.py#L97)），
换阵营或换 mod 立刻失效；而表里已经有 `projectile` 字段，可以一次推到弹药段。

## 4. 断电：`Powered=yes` 决定谁变家具

| 段 | Powered | 后果 |
|---|---|---|
| GAPILL 地堡 | **no** | 断电照打 |
| NALASR 哨戒炮 | yes | 断电停火 |
| NASAM 爱国者 | yes | 断电停火 |
| ATESLA 光棱塔 | yes | 断电停火 |
| NAFLAK 高炮 | yes | 断电停火 |
| TESLA 磁暴线圈 | yes | 断电停火（除非驻 2 名磁暴步兵，见 §6） |

parallel1 env3 的三座电厂 +600、负载 -635 = **-35**，四座爱国者全部 `Powered=yes` →
Kirov 三连（army 35@1450 → 18@1750 → 0@2050）时一发未响。第二十四轮已加 `build-power`
（[commander_teacher.py:1636](file:///C:/Projects/hsjj/ai/env/commander_teacher.py#L1636) `_power_balance`，
`POWER_RESERVE=50` 在 [:129](file:///C:/Projects/hsjj/ai/env/commander_teacher.py#L129)）。
仍缺的是"**电量要覆盖现有负载 + 下一座防御的 -50/-75**"这条预算，现在只在余额低于 50 时补。

## 5. 光棱塔：串联/并联的真实数值

全局参数在 [data/rulesmd.ini:149-154](file:///C:/Projects/hsjj/ai/data/rulesmd.ini#L149)：

```
PrismType=ATESLA
PrismSupportModifier=150%   ; 每道支援束给发射束增加 150% 伤害
PrismSupportMax=8           ; 最多 8 道支援
PrismSupportDelay=45;60     ; 支援后该塔离线 45 帧
PrismSupportDuration=15     ; 支援光束可见 15 帧
```

光棱塔段 `Secondary=PrismSupport`（[23841](file:///C:/Projects/hsjj/ai/data/rulesmd.ini#L23841)，
`Damage=200, ROF=45, Range=8, Warhead=DummyWarhead`）。发射束 `PrismShot`
（[23794](file:///C:/Projects/hsjj/ai/data/rulesmd.ini#L23794)）是 120 伤害 / 8 格 / ROF 45。

**并联**（k 座塔在 8 格内支援一座发射塔）的合成伤害：

| k | 合成束 | 对钢甲 | 齐射 DPS |
|---|---|---|---|
| 0 | 120 | 60 | 13.3 |
| 1 | 300 | 150 | 33.3 |
| 2 | 480 | 240 | 53.3 |
| 3 | 660 | 330 | 73.3 |
| 4 | 840 | 420 | 93.3 |
| 8 | 1560 | 780 | 173.3 |

注意两点：
- **这是"一轮齐射"的口径**：支援塔被抽调后离线 45 帧，所以持续输出是每 45 帧一轮，
  不是每 tick 都有 k+1 道束。
- **原版只有一跳**。发布版里支援塔自己不接受支援；预发布截图那种"整条塔链传能量"被删掉了，
  多跳串联（`PrismForwarding.MaxChainLength`）是 Ares 扩展，不是 YR 原版。
  所以"串联"在原版里 = 塔与塔之间的**并联支援网**，不是一条可无限接长的链。

对教师的含义：`_defense_count` 只数数量（[commander_teacher.py:1503](file:///C:/Projects/hsjj/ai/env/commander_teacher.py#L1503)），
而 3 座光棱塔并排的价值是单座的 **5.5 倍**（660 vs 120），8 座是 13 倍。
反过来，把塔摆得互相超过 8 格，战力就退化成线性。这是一条**摆位规则**，不只是数量规则。

## 6. 磁暴线圈：充能超载

`[TESLA] Overpowerable=true`，主武器 `CoilBolt` 200 伤害 / 7 格 / ROF 80，
副武器 `OPCoilBolt` 300 伤害 / 8 格 / ROF 80（[23891](file:///C:/Projects/hsjj/ai/data/rulesmd.ini#L23891)、
[23904](file:///C:/Projects/hsjj/ai/data/rulesmd.ini#L23904)）。
磁暴步兵 `[SHK] Secondary=AssaultBolt`（10 伤害 / 1.83 格 / ROF 25）就是"充电线"。

原版规则（已联网核实）：
- 1 名磁暴步兵 → 线圈用超载弹（300 / 8 格）；
- 2 名 → 断电时仍能开火（普通弹）；
- 3 名 → 断电时仍能用超载弹；**超过 3 名不再叠加**；
- 充电中的步兵自己不能开火。

## 7. 战斗碉堡：驻兵射击

`[NABNKR]`（[12979](file:///C:/Projects/hsjj/ai/data/rulesmd.ini#L12979)）：
`CanBeOccupied=yes`、`MaxNumberOccupants=5`、`CanOccupyFire=yes`、`Powered=no`、500 块。
它的火力不是自己的，是**里面 5 个步兵的武器**——所以"碉堡 + 5 个 GI"是 2500 血当量的固定炮台，
而我们的教师只把它当一栋 600 血建筑。

## 8. 尤里加特林炮：多段武器

`[YAGGUN]` 没有 `Primary`，用 `WeaponCount=6` / `Weapon1..6` / `WeaponStages=3`
（[13590](file:///C:/Projects/hsjj/ai/data/rulesmd.ini#L13590)），三档转速切换武器，
第 1/3/5 把对地、第 2/4/6 把对空（`AGGattling*` / `AAGattCann*`）。
`extract_rules.py` 的 `weapon1` 兜底只会读到第一把，等于把两用塔当成纯对地。

## 9. 邻接：`Adjacent=` 是摆放连接半径

rulesmd 注释（[data/rulesmd.ini:3626](file:///C:/Projects/hsjj/ai/data/rulesmd.ini#L3626)）：

```
;    Adjacent = distance allowed to place from other buildings (def=1)
```

防御的邻接值是 2（爱国者/光棱/磁暴/高炮）或 4（地堡/哨戒炮/加特林）。
它决定的不是射程，而是**能不能贴着基地长出去**——基地被推平后重建防线时，
大 `Adjacent` 的塔能从更远处接回主基地。这条目前完全没进数据。

## 10. 数据管道缺口（实测）

`env/extract_rules.py` 的 `spec_from_section`（[:162](file:///C:/Projects/hsjj/ai/env/extract_rules.py#L162)）
只输出**主武器**的扁平字段；`Secondary` 只用于在 `Primary` 缺失时兜底
（[:174-176](file:///C:/Projects/hsjj/ai/env/extract_rules.py#L174)），从不作为副武器输出。

`tensor_rules.full.json` 的实测结果：

```
TABLE_HAS range          True
TABLE_HAS projectile     True
TABLE_HAS verses         True
TABLE_HAS power          True
TABLE_HAS tech_level     True
TABLE_HAS prerequisite   True
TABLE_HAS sight          True
TABLE_HAS secondary      False
TABLE_HAS aa             False
TABLE_HAS guard_range    False
```

也就是说：**类型表六种防御一个都不缺，缺的是关系和门控**。
八个 `IsBaseDefense=yes` 段都在表里（`DEFENSES MISSING ... none`），
但光棱塔和地堡在表里长得跟哨戒炮没区别。

## 11. 对教师的三条改写（按收益排序）

1. **覆盖圈替掉 16 格常数**：让每座已建成防御贡献自己的 `range`（对空/对地分开），
   `army_near` / 撤退判断改成"是否落在某座防御的覆盖内"，而不是统一的 16。
   Kirov 场景下爱国者 12 格、地堡 5.5 格，差 2 倍以上。
2. **防空按弹药判**，并把 `AA`/`AG` 写进类型表：一次修好阵营/名字漂移，
   同时让"地堡能不能打 Kirov"有正确答案（不能）。
3. **光棱塔按并联价值买/摆**：一座 1500 块只值 13.3 DPS（对钢甲），三座并排值 73.3。
   摆位约束（互相 ≤8 格）和购买决策必须一起做，否则买了也不值。
   磁暴线圈的充能（3 名磁暴步兵）和碉堡驻兵（5 人）同理，是"防御 + 配兵"的组合资产。

---

## 来源

本地权威：`ai/data/rulesmd.ini`（从 `expandmd01.mix` 抽出，sha256 记录在
`env/tensor_rules.full.manifest.json`），上文所有数字都可在给出的行号直接核对。

联网核实（AGENTS.md §4）：

- [Tesla trooper (Red Alert 2) — Command & Conquer Wiki](https://cnc.fandom.com/wiki/Tesla_trooper_(Red_Alert_2))：
  充电叠加至 3 次，之后断电仍可运作；充电时步兵不能开火。
- [Tesla trooper — CNC Central Wiki](https://cnc-central.fandom.com/wiki/Tesla_trooper_(Red_Alert_2))：
  2 名步兵让线圈在断电时启动，3 名给射程/火力加成。
- [磁暴线圈 — 百度百科](https://baike.baidu.com/item/%E7%A3%81%E6%9A%B4%E7%BA%BF%E5%9C%88/5247471)：
  1 名加强火力射程、2 名断电可打、3 名断电仍加强；更多无差别。数值 200/300、射程 7/8。
- [Prism tower (Red Alert 2) — Command & Conquer Wiki](https://cnc.fandom.com/wiki/Prism_tower_(Red_Alert_2))：
  120 伤害 / 8 格 / ROF 45 / -75 电 / 科技 6。
- [Ares 3.0 说明书：棱镜转发](https://www.bilibili.com/read/mobile?id=33615962)：
  `MaxChainLength` 默认 1；原版预发布截图里的整链传递在发布版中被移除，多跳是 Ares 扩展。
- [红警2 DIY 教程：建筑（防御类）](https://m.bilibili.com/opus/111710316957937856)：
  `PrismSupport*` 六项全局参数的逐条解释（与原文件注释一致）。

## 驻军结论（2026-10-24 补，规则核对）

“可驻 5 个兵”的是 **`[NABNKR] Soviet Battle Bunker`**：600 HP / 500 造价 /
`CanBeOccupied=yes` / `MaxNumberOccupants=5` / `Prerequisite=NACNST`
（`ai/data/rulesmd.ini:12981-13004`），前置是**苏联**建造厂，联盟（GACNST）玩家
根本造不了。联盟自己的 `[GAPILL] Allied Pill Box` 400 HP / 500 造价，
**没有** `CanBeOccupied`（`rulesmd.ini:12049-12080`）。

因此：本路线的联盟防线不走驻军；提取器里新增的 `can_be_occupied` / `max_occupants`
两列只作为观测与证据（教师侧也据此不会给 Pill Box 派驻军命令）。
