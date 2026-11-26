# 原版 AI 先验表（`rulesmd.ini` 的 `AI*` 全局系数）

> 用途：给规则老师（`ai/env/commander_teacher.py`）当"西木自己怎么权衡"的先验，
> 给分档陪练当**原版语义**的难度旋钮。
> 数据来源只有一条：`ai/data/rulesmd.ini`（尤复 1.001 文件，743,217 B）。
> 标签：**[本地]** = 该行就在文件里，可直接复现；**[未核实]** = 键值确认了但引擎运行时
> 是否读、读的作用域多大，尚未在反汇编或真局里确认。

## 0. 先把口径钉死（避免"144 个键"那种误传）

`AI*` 开头的赋值行共 **144 行**，但其中 **104 行是逐单位的脚本标记**：
`AIBasePlanningSide` 53 行、`AIBuildThis` 51 行。真正的全局/半全局旋钮只有 **40 行**
（`grep` 排除那两个脚本标记后的计数），不同键名 41 个。

```bash
# 复现本表的全部数字（在 ai/data 下）
grep -c -E '^[[:space:]]*AI[A-Za-z]+=' rulesmd.ini                    # 144
grep -E '^[[:space:]]*AI[A-Za-z]+=' rulesmd.ini | wc -l                # 144
grep -E '^[[:space:]]*AI[A-Za-z]+=' rulesmd.ini \
  | grep -v -E 'AIBasePlanningSide|AIBuildThis' | wc -l                # 40
# 开发痕迹注释行数（关键字集决定结果，必须连同命令一起引用）
grep -c -i -E ';[^;]*\b(was|changed|note|fix|cut)\b' rulesmd.ini        # 97
grep -c -i -E ';[^;]*\b(was|changed|note|fix|cut|flaw|obsolete)\b' rulesmd.ini  # 105
```

## 1. 三档（h,m,e）旋钮 —— 陪练难度档就该动这些

注释里写 `h,m,e` 的即 hard/medium/easy 三档。这是"原版怎么拉开难度"的**显式答案**，
不需要我们自己发明行为差异。**[本地]**

| 行号 | 键 | 取值 (h,m,e) | 官方注释原文（截断处用 …） | 难度语义 |
|---|---|---|---|---|
| 81 | `AIHateDelays` | 30,50,70 | "delay in frames before the computer chooses an enemy, by difficulty level" | 选定进攻目标的帧延迟：越高越迟钝 |
| 89 | `AIVirtualPurifiers` | 4,2,0 | "Normally at 25% each, this controls harvested money bonus except in Campaign (8,4,2)" | 额外"虚拟矿车"= 采集加成，简单档为 0 |
| 90 | `AISlaveMinerNumber` | 4,3,2 | "can't use harvestersperrefinery since no refineries (changed from 3,2,1 per Todd)" | 尤里阵营的矿奴数量，括号里是旧值 3,2,1 |
| 92 | `AIExtraRefineries` | 2,1,0 | "Again, formerly hardcoded. Does not apply to SlaveMiner" | 额外精炼厂，"以前是硬编码" |
| 298 | `AIPickWallDefensePercent` | 50,25,10 | "…percent chance he will override picking a gun type with picking a wall…" | 补墙 vs 补炮塔的概率；**本 build 失效**（`AIBuildsWalls=no` + 三局 `enemy_wall=0`） |
| 308 | `AIAutoDeployFrameDelay` | 15,25,100 | "The number of frames that the AI will wait to deploy his GI's that are in Guard mode so that they don't bounce up and down" | **GI 自动部署等待帧**（见第 4 节，与 #21 直接相关） |
| 320 | `AISuperDefenseProbability` | 90,50,10 | "When a super is targeted AISDDistance cells away, this is the percent chance to use ForceShield" | 用铁幕/力盾拦截超武的概率 |
| 3087 | `AIForcePredictionFudge`（`[AI]`） | 5,25,80 | 无注释 | 兵力预测的容差；**[未核实]** 方向（越大越保守？） |

三档以外的基础防守规模也在同一处，注释直接保留了**被废弃的旧公式** **[本地]**：

```
295: AlliedBaseDefenseCounts=25,20,6 ;gs h,m,e explicit number of base defenses
296: SovietBaseDefenseCounts=25,22,6 ;gs … the numbers the old arcane formula used to come up with
                                     ((TotalBaseCost-2000)/1500 * GDIBaseDefenseCoefficient) + 3*(Level-1)
3098: GDIBaseDefenseCoefficient=1.5 ;gs Obsolete.  Use explicit AlliedBaseDefenseCounts
```

`3*(Level-1)` 说明旧公式本身就是**按难度等级线性加防守建筑数**，
现在的 `25,20,6` 是它的手写替代 —— 这条是"原版难度分档=显式系数"的最强证据。

## 2. 单档全局系数（不分难度，但能改 AI 行为）

| 行号 | 键 | 取值 | 注释 | 用法 |
|---|---|---|---|---|
| 82 | `AIAlternateProductionCreditCutoff` | 1000 | "When to start whimping out on spending money" | 攒钱阈值 |
| 85 | `AIBuildsWalls` | no | — | 本文件里 AI 不造墙 → 298 的补墙概率直接失效（三局实测 `enemy_wall=0`，**[本地实测]**） |
| 291 | `AISafeDistance` | 20 | "cell distance the AI will consider in Gathering outside enemy base" | 集结点离敌方基地的安全格距 |
| 292 | `AIMinorSuperReadyPercent` | .7 | "When a Curtain or Sphere is this charged, the AI will consider it in its AITriggers" | 小超武使用阈值 |
| 299 | `AIRestrictReplaceTime` | 400 | "After a computer takes damage to a building, …frames to restrict the replacement …to only walls and base defenses and power" | 受损后 400 帧内只补墙/防守/电 |
| 306 | `AINavalYardAdjacency` | 20 | "distance in cells the Computer can place his Naval Yard from his Con Yard" | 船坞摆放约束 |
| 3132 | `AIBaseSpacing`（`[AI]`） | 1 | "spacing between buildings when AI is building a base" | 基地排布间距 |
| 321 | `AISuperDefenseFrames` | 50 | "how long the alert lasts, in case Force Shield is not quite ready" | 拦截警戒时长 |
| 322 | `AISuperDefenseDistance` | 12 | "number of cells from 'Center' of base will trigger my considering Force Shield" | 拦截触发半径 |
| 333 | `AICaptureLowMoneyMark` | 2000 | "How low is 'low' for above consideration" | 占矿判定的"没钱"下限 |
| 334 | `AICaptureWoundedMark` | .25 | "And how wounded is 'wounded'" | 占矿判定的"残血"比例 |
| 440/441/442 | `AITriggerSuccessWeightDelta` / `FailureWeightDelta` / `TrackRecordCoefficient` | 20 / -50 / 1 | 行尾 `;5` `; -20` 是旧值 **[本地]** | 脚本触发权重学习率：成功 +20、失败 −50 |

## 3. 只表达"优先级"、不分难度的两组

- **离子炮目标打分**（115–124，四元组并非难度而是各目标类型权重）**[本地]**：
  `ConYard/WarFactory/TechCenter/BaseDefense = 100,100,100 / 100,100,100 / 100,100,100 / 35,35,35`，
  `Power=60,100,100`（简单档更不打电），工程师/小偷/矿车/MCV/APC 全 `1,1,1`。
  → 可直接当作"超武该劈谁"的先验，与我们老师的 focus-fire 逻辑同构。
- **工兵占领判定权重**（327–330，四元组 = 四种情形下各目标的选择权重，语义**[未核实]**，
  注释缺失）：`AICaptureNormal=75,5,5,15`、`AICaptureWounded=15,40,40,5`、
  `AICaptureLowPower=15,5,75,5`、`AICaptureLowMoney=15,75,5,5`。
  → 唯一能反推"残血/缺电/缺钱时 AI 会改抢什么"的表，但必须先用反汇编确认四元组含义再进老师。

## 4. 对当前两条待办的直接影响

1. **#21 步兵部署：2026-10-20 的"三条路径全负"作废，因为观测位是死的（2026-10-21 更正）**
   `AIAutoDeployFrameDelay` 的注释写明：AI 会让**处于 Guard 模式**的 GI 自动部署，
   且目的是"别上下抖"。我们据此在真局（env4）用 `CMD_OP_UNIT_MISSION` 把一只存活 GI
   的 mission 设成 `Mission_Area_Guard(11)` 与 `Mission_Guard(5)`，两次都
   `state=2/code=0`（命令环受理），约 2000 帧后 `deployed` 位仍是 0——
   但**步兵的 `deployed` 位当时不可能变**：`ClassParser::Infantry()` 从不写这个字段
   （只有 `Unit()` 写 `UnitClass::Deployed`），所以对 GI 而言它恒为 0，
   用它判"没生效"是同义反复。同理，opcode 1 点击式 DEPLOY、先 SELECT、先给 mission
   这些负例也全部不成立，只有"opcode 4 在本 build 的 `unit_action()` 里没有 case
   → `code=90`"是确定的事实。
   2026-10-21 已在本地 `gamemd.exe` 上反汇编定位 `TechnoClass::IsDeployed(0x6EF9E0)`
   （纯字段读、未被派生 vtable 覆盖）与 `Deploy(0x7393C0)`（虚表槽 197 门控、
   操作 FootClass 层字段），并补了 `UNIT_ACTION_TRY_TO_DEPLOY` 入口。
   **`IsDeployed()` 随后被 census 否掉**：按它上报后开局步兵读到 `inf=55/55`（恒 1），
   所以它不是部署状态，步兵上报已回退为不报。同一轮 `_deploy_native_probe.py`
   还选中了一只 `health=0` 的 GI，整串结果作废。
   现在的方法是不再猜地址：用只读 `FASTCMD_OP_FIELD_PROBE` 在部署/复位/驻守窗口间
   对步兵对象逐字差分（`ai/env/_deploy_field_diff.py`），量出真正的部署位再谈结论。
   **真局 #2 已经量出来了**：`InfantryClass+0x6C4 = SequenceAnim` 在 opcode 1
   （Ctrl+D `NETWORK_EVENT_Deploy`）之后 `0 → 28`，YRpp `enum class Sequence`
   里 `Deploy=27 / Deployed=28 / DeployedFire=29 / DeployedIdle=30 / Undeploy=31`。
   结论：**GI 收 opcode 1 会真的部署**，`ClassParser::Infantry()` 已按序列上报
   `deployed/deploying/undeploying`，DEPLOY 掩码也从 `transform_deploy_names()`
   放宽到 `deploy_names()`；部署后 DPS≈0.75→1.67、射程 4→5（`[M60]` vs `[Para]`）
   的先验可以按原计划用。上面那句"重测前不要再引用驻守路径已排除"升级为：
   **不要再引用任何步兵部署负例**，它已被实测推翻。
   详见 `docs/ml-engine.md` M2l 真局 #2、`docs/rules-reverse.md`。
   附带口径教训仍有效：探测对象若中途阵亡，`state=3/code=90` 与"命令不支持"完全同形，
   必须每次下发前重新锁定存活单位（`rebind()`）；开局选目标同样要先过存活过滤。
2. **分档陪练的实现顺序**
   先做"改 ini 系数"的档位（第 1 节那 8 个三档键 + `AlliedBaseDefenseCounts`），
   这是原版语义；`AIDifficulty`（行 3027）与 `AIPlayers`（行 3028）是
   `[MultiplayerDialogSettings]` 里我们 spawn.ini 已经在写的对局设置键，**不是**先验表内容。
   `MultiplayerAICM=400,0,0` 的注释 `;was 400,300,200` **[本地]** 说明那两个 `0` 是
   西木主动清零的，不像"0 当 1× 用"的写法；但其引擎语义仍未在反汇编里确认，
   **不要按"没有资金加成"建模**（同 `westwood-dev-notes.md` 第 3.2 节的 `[未核实]`）。

3. **`AIDifficulty` 整数 ↔ 难度档：已定档（任务 #24，2026-10-20 env4 三局）**

   一手出处就在本文件里 —— `[MultiplayerDialogSettings]` 的西木自述文档块：

   ```
   3000: ; AIDifficulty = starting AI difficulty. (def=1)  (0=easy, 1=normal, 2=hard)
   ```

   联网第二源一致：ModEnc 的 AIDifficulty 页写作 0 (Easy) / 1 (Medium) / 2 (Brutal)
   （https://modenc.renegadeprojects.com/AIDifficulty **[联网]**）。
   所以**数值序是 e,m,h，而第 1 节列表的标签序是 h,m,e**：两者要同时成立，引擎必然是
   反向取列（hard→第 0 个值）。证据是行 295 自己打架：`25,20,6 ;gs h,m,e` 后面接的
   散文却写 "…that easy, normal, and hard level will plan on making" ——
   若按散文读，easy 要修 25 座防御、hard 只修 6 座，不可能是原版意图。**以 `;gs h,m,e` 标签为准。**

   被动策略（开局后 NOOP）三局实测，`ai/env/_ai_tier_probe.py`，各档 1 局：

   | 档 | 6000 | 10000 | 14000 | 18000 帧 敌方防御建筑 | 终局 enemy_defense | 终局 enemy_units | 结局 |
   |---|---|---|---|---|---|---|---|
   | `AIDifficulty=0` | 5 | 8 | 9 | 11 | 16 | 40 | **loss** @26019 |
   | `=1` | 5 | 9 | 15 | 15 | 17 | 110 | timeout @26686 |
   | `=2` | 3 | 11 | 14 | 18 | 19 | 130 | timeout @26845 |

   读法：**建军规模随档号单调上升**（防御 16<17<19、部队 40<110<130），与"2=hard"同向；
   唯一反常是 0 档反而把我们打死 —— 但三局都在 26～27k 帧同一堵墙收场，且
   `ShortGame=True` 下"最后一座建筑被拆=淘汰"，被动策略既不动也不修，被小股骚扰带走
   属于个体运气。**每档 1 局、无重复种子，这套数据不足以做行为学定档**，
   只能用作"档号方向没错"的旁证。防御数 16 也超过 easy 档 6 的目标值，
   说明 RV 的 AI 并不严格照 `*BaseDefenseCounts` 收口 —— **不要用防御建筑数量当难度代理指标**。

   → 陪练默认档取 `AIDifficulty=2`；要拉开差距仍应改第 1 节的 h,m,e 系数，
   并把 `enemy_units`/`my_hp` 这类存活指标换成 3 种子以上再谈标定。

## 5. 不在 `AI*` 前缀里、但同样只管 AI 的键（本表第 0 节的口径会漏掉它们）

```
304: GuardAreaTargetingDelay=36 ;gs 注释原文见 305
305: NormalTargetingDelay=27    ; "These provide explicit control of targeting rates in frames.
                                   Guard Area is lower since it scans twice as far, but 27,36
                                   are just the defaults from TS"
3084-3086 ([AI]): AlliedBaseDefenses=GAPILL,ATESLA,NASAM
                  SovietBaseDefenses=NALASR,NABNKR,TESLA,NAFLAK
                  ThirdBaseDefenses=YAGGUN,YAPSYT,NATBNK
3100: ComputerBaseDefenseResponse=3 ; "how much does the computer overrespond to attacks on its base"
 57: BaseDefenseDelay=.25            ; "minutes delay between sending response teams to deal with base threat"
```

`GuardAreaTargetingDelay=36 > NormalTargetingDelay=27`（**[本地]**，注释还点明"区域警戒扫得更远"）
对任务 #21 有直接含义：如果靠 `Mission_Area_Guard` 让 GI 部署，代价是**索敌更慢**（36 帧 vs 27 帧），
所以"驻守换部署增益"不是免费午餐，落地时要在老师条令里按情形选（防守点用 AreaGuard，推进时用 Guard）。
`[AI]` 的三个 `*BaseDefenses` 列表是任务 #24 难度档标定的计量口径（`ai/env/_ai_tier_probe.py` 直接解析它们）；
标定结果与该口径的局限见第 4 节第 3 条 —— 防御建筑数随档号上升，但**不能当难度代理指标**用。

## 6. 尚未做的验证

- ~~`AIDifficulty` 整数对应哪一档~~ → 已由行 3000 一手注释 + ModEnc 定档（见第 4 节第 3 条）；
  仍未做的是**行为学标定**（每档 ≥3 种子），因为单局数据无法区分档差。
- spawn.ini `[Settings] AIDifficulty` 与地图 `[MultiplayerDialogSettings] AIDifficulty`
  是否走同一个读取路径 —— ra2diy 的中文整理里把后者标注为"TS 残留废弃，RA2 已允许按 house
  单独设置"（https://wiki.ra2diy.com/index.php?title=4.%E5%85%A8%E5%B1%80%E4%BB%A3%E7%A0%81%E8%A7%A3%E9%87%8A
  **[联网，二手]**）。这与"三局建军规模确实随档号变化"不矛盾，但**没在反汇编里确认**，
  所以分档陪练上线前要做一次静态核对（找读该字段的调用点）。
- 这些键在本 build 运行时是否真被读取（改值 A/B 对局），以及作用域是全球还是按 house。
- `[AI] AIForcePredictionFudge` 与第 3 节两组四元组的语义（需要反汇编 AI 代码路径）。
- 署名缩写 `gs / SJM / DB / GEF / HY / Todd` 对应哪位开发者 —— 查不到就不写（见
  `westwood-dev-notes.md` 第 3 节，已标 `[未核实]`）。
