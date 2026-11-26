# 西木开发期资料留存调查（RA2 / YR）

> 调查日期：2026-10-20。规则来源：AGENTS.md 第 4 节——凡涉及"原版内容/出处"的分类必须联网核实。
> 本文所有结论标注证据等级：**[一手]** = 西木/EA 官方产出物；**[本地]** = 能在我们的原版工件里复核；
> **[二手]** = 社区整理或媒体稿；**[未核实]** = 查不到可靠出处，不当事实用。

## 0. 结论（三段）

**进度**：西木当年**没有**为 RA2 做过"开发日志/开发者日记"栏目——那是 EALA 时代（C&C3《凯恩之怒》前后
的 Designer Diary、Tiberium Blog）才出现的形式，网上把两个时代混着写的稿子要剔除。但开发期一手材料
还剩 4 类，其中 2 类已经拿到并存档进仓库。

**异常/坑**：社区 wiki（C&C Wiki / TCRF）整理的"补丁数值"**与我们的原版 INI 不一致**（见第 2 节，
两处对不上）。所以"考古"能给我们的是**设计意图方向**，数值一律仍以 `ai/data/rulesmd.ini` 为准，
不能把 wiki 数字喂进规则老师。

**下一步**：第 3 节的 `AI*` 内联注释是这次最值钱的发现——原版 AI 的难度分档是**显式可调系数**
（144 行 `AI*` 赋值，扣掉 104 行逐单位脚本标记后**剩 40 行三档/全局旋钮** + 被替换掉的旧公式），
这直接可用于分档陪练与课程学习。已整理成 → **`ai/docs/ai-prior-table.md`**。

---

## 1. 官方补丁说明全文（[一手]，已存档）

西木亲笔的 release notes，含平衡改动逐条说明。原文已落盘（去掉站点导航，正文未改写）：

- `ai/docs/raw/ra2-patch-1001-1006.txt` —— RA2 1.001(2000-10-27) / 1.002(2000-11-14) /
  1.003(2000-12-22) / 1.004(2001-02-14) / 1.005(2001-06-06) / 1.006(2001-06-07)
- `ai/docs/raw/yr-patch-1001.txt` —— 尤里的复仇 1.001(2001-12-03)
- 来源：[CNCNZ Service Depot: RA2 Patch History](https://cncnz.com/features/technical-support-help-guides/red-alert-2-v1001-v1006-patch-history/)、
  [YR Patch 1.001](https://cncnz.com/features/technical-support-help-guides/red-alert-2-yuris-revenge-patch-version-1001/)
  （2026-10-20 抓取，HTTP 200）

### 1.004 的 `UNIT BALANCE CHANGES`（原文 7 条，逐字）

```
Unit Balance: IFV + Chrono Legionaire now destroys things more slowly.
Unit Balance: Tesla Tank will shoot a little slower.
Unit Balance: Demo Truck speed reduced.
Unit Balance: Demo Truck damage was reduced.
Unit Balance: IFV+Tesla Trooper will shoot a little slower.
Unit Balance: IFV+Terrorist damage reduced.
Unit Balance: Terrorist hit points are increased
```

同一版还有两条与机制相关、值得注意的官方措辞（原文）：`Dreadnaughts can now break bridges with missiles.`
与 `Now players can destroy a unit flying over an Iron Curtained building.`；
以及 `If the player has a Cloning Vat, an Engineer, 2 infantry units, and a Tech Hospital he will no
longer get a complimentary unit out of his Cloning Vat for every unit healed.`（白嫖兵 bug 级机制被砍）。

意图读法：7 条里有 **3 条针对 IFV 载员组合**（时空军团兵 / 磁暴步兵 / 恐怖分子）、**2 条针对拆迁车**、
1 条磁暴坦克射速、1 条给恐怖分子补血量——西木 1.004 的假想敌是"IFV Composition + 拆迁车偷家"，
这与今天社区公认的 1.004 转折点一致（该判断属 **[二手]** 共识，仅方向性引用）。

### 尤复 1.001 里可直接当"官方定调"用的数值句（原文摘录）

`The Soviet's Spy Plane and MiGs have been made more durable.` /
`The Rhino Tank's build speed has been slightly decreased.` /
`The Siege Chopper's cost has been slightly decreased.` /
`The Slave Miner's cost has been slightly increased.` /
`The Chaos Drone now costs slightly more, builds and shoots slightly slower.` /
`The Gatling Cannon's ground-target attack range has been slightly increased.` /
`An elite Magnetron's firing range was a bit shorter than a standard Magnetron. It now has the same range.` /
`When a vehicle carrying additional units was sent into a Grinder, the player would receive money only for
that vehicle. Now, the player will receive money for all units it's carrying, too, including Terror Drones.`

同一版还有一条官方自述的 AI 行为修正：`The AI-controlled Yuri Prime would never sell off the captured
buildings. Now, the AI-controlled Yuri Prime will sell off any building it captures.`（[一手]，
说明西木自己也知道 AI 拿到俘虏建筑后不套现，是补的洞）。

---

## 2. 官方补丁措辞 ↔ 落地数值（[一手]+[本地] 交叉验证）

把第 1 节的补丁原文，逐条对到 `ai/data/rulesmd.ini`
（YR，1,478 段，来自 `game_ai1\expandmd01.mix`，见 `ai/docs/rules-reverse.md`）里的实际键值与
西木留在行尾的改值注释。这是本次调查对本项目最实用的产出：**官方意图 + 落地数值同时拿到**。

| 1.004 / 尤复 1.001 官方原文 | 落地位置（行号） | 本地实测值 | 判定 |
|---|---|---|---|
| "Demo Truck speed reduced" | `8393` `[DTRUCK] Speed` | `5 ;changed on 11/29 from 6 to 5` | **印证**（6→5） |
| "Demo Truck damage was reduced" | `[Demobomb] Damage` | `300 ;was 400, changed 11/30` | **印证**（400→300） |
| "Tesla Tank will shoot a little slower" | `23870` `[TankBolt] ROF` | `75 ;changed on 11/29 from 60 to 75` | **印证**（ROF 越大越慢） |
| "Terrorist hit points are increased" | `4778` `[TERROR] Strength` | `75 ;changed on 11/29 from 50 to 75` | **印证**（50→75） |
| "IFV+Terrorist damage reduced" | `[TerrorBomb] Damage` | `225`（无 `was` 注释） | 方向可取，**旧值未知** |
| "IFV+Tesla Trooper will shoot a little slower" | `[SHK] Name=Shock Trooper` → `[ElectricBolt]` | `Damage=50, ROF=60, Range=3` | 磁暴步兵内部名是 **`SHK`/"Shock Trooper"**；旧值未知 |
| 尤复 "Rhino Tank's build speed has been slightly decreased" | `[DTNK]`（犀牛）生产时间键 | 未逐键定位 | **待核** |
| 尤复 "Grinder 回收全部载员（含恐怖机器人）" | `[GRINDER]`/`[GAKFILL?]` 相关 | 未定位 | **待核** |

**注意 `changed on 11/29` / `changed 11/30` 是尤复时期的调参日期**（我们这份文件来自 `expandmd01.mix`），
它们与 RA2 1.004（2001-02-14）是同一方向的连续调参，但**不能声称"11/29 就是 1.004 那次改动"**。

社区 wiki（C&C Wiki 的 IFV 条目 Changelog）另给三条"1.004 数值级"改动，与本地**对不上**：

| 维基声称（[二手]） | 本地实测（[本地]） | 判定 |
|---|---|---|
| 时空军团兵伤害 10 → 5 | `[CLEG] Primary=[NeutronRifle] Damage=8, ROF=120, Range=5` | **对不上** |
| 恐怖分子爆炸伤害 600 → 200 | `[TERROR] Primary=[TerrorBomb] Damage=225, ROF=10, Range=1.5` | **对不上** |
| 磁暴(特斯拉)步兵 ROF 30 → 45 | `[SHK]→[ElectricBolt] ROF=60` | **对不上** |

结论：维基数字可能是 RA2 原版（非尤复）或某 mod 口径，**不要把 wiki 数字当规则**；
唯一权威仍是我们这份 `rulesmd.ini`，补丁说明只用来判断"官方想要哪个方向"。

---

## 3. INI 内联开发者注释 —— 现存最接近"开发日志"的东西（[一手]，就在我们手上）

`ai/data/rulesmd.ini` 里有 **97 行**带 `was / changed / note / fix / cut` 的开发痕迹注释
（加上 `flaw / obsolete` 是 105 行；复现命令见 `ai-prior-table.md` 第 0 节，引用这个数字必须连命令一起给），
外加 **144 行** `AI*` 赋值 —— 但其中 104 行是逐单位的 `AIBasePlanningSide`(53) 与
`AIBuildThis`(51) 脚本标记，**真正的全球/半全球 AI 旋钮只有 40 行 / 41 个键名**，
已单独整理成 → **`ai/docs/ai-prior-table.md`**。行号即该文件行号。

### 3.1 平衡改值史（带日期/旧值）

```
  88: MultiplayerAICM=400,0,0 ;Multiplayer AI Coefficient of Money (Genius, Smart, Easy) ;was 400,300,200
 829: IvanDamage=450 ;400 ;gs and since Weapons don't have own life damage is needed seperately ;was 400   [CombatDamage]
4778: Strength=75 ;changed on 11/29 from 50 to 75                              [TERROR] Terrorist
8393: Speed=5 ;changed on 11/29 from 6 to 5                                    [DTRUCK] Demolitions Truck
23870: ROF=75 ;changed on 11/29 from 60 to 75                                  [TankBolt]（磁暴坦克主炮）
8557: ROT=10 ;was 5                                                            [YTNK]
22402: Damage=15 ; was 20            22405: Range=5 ; was 4
23398: Damage=150 ;was 135            23423: ROF=10 ; was 1            23971: Range=40 ; was 30
 432: VeinholeGrowthRate=300 ; was 3000          433: VeinholeShrinkRate=100 ; was 500
 577: WobblesPerSecond=.15 ; was .25             578: WobbleDeviation=40 ; was 40
17240: TechLevel=-1 ; changed from 12
23147/23188: Projectile=AAHeatSeeker2 ; was HeatSeeker
23158/23168/23178: Projectile=AirToGroundMissile ;GEF was AAHeatSeeker2 ; was HeatSeeker
```

`changed on 11/29` 这批属于**尤复后期调参**（我们这份是尤复文件），不要当成 RA2 1.004 的改动。

### 3.2 原版 AI 是怎么被调出来的（对我们最有用的部分）

西木把 AI 行为逐条写成了显式系数，并在注释里说明语义，甚至保留了**被替换掉的旧公式**：

```
 81: AIHateDelays=30,50,70        ; delay in frames before the computer chooses an enemy, by difficulty level
295: AlliedBaseDefenseCounts=25,20,6 ;gs h,m,e explicit number of base defenses easy/normal/hard
296: SovietBaseDefenseCounts=25,22,6 ;gs these defaults are the numbers the old arcane formula used to come up with
                                     ((TotalBaseCost-2000)/1500 * GDIBaseDefenseCoefficient) + 3*(Level-1)
 89: AIVirtualPurifiers=4,2,0 ; h,m,e gs Normally at 25% each, this controls harvested money bonus except in Campaign
 90: AISlaveMinerNumber=4,3,2 ;gs ... (changed from 3,2,1 per Todd)
 91: HarvestersPerRefinery=2,2,1 ;gs this used to hard coded. If it is here then design has control
 92: AIExtraRefineries=2,1,0 ;gs Again, formerly hardcoded. Does not apply to SlaveMiner
291: AISafeDistance=20         ; cell distance the AI will consider in Gathering outside enemy base
292: AIMinorSuperReadyPercent=.7 ; Curtain/Sphere charged to this, AI starts considering it in AITriggers
298: AIPickWallDefensePercent=50,25,10 ; h,m,e chance to pick wall instead of gun type for base defense
299: AIRestrictReplaceTime=400  ; frames after a building takes damage to restrict replacement to walls/defenses/power
308: AIAutoDeployFrameDelay=15,25,100 ; h,m,e frames the AI waits before deploying Guard-mode GIs
320: AISuperDefenseProbability=90,50,10 ; chance to use ForceShield when a super is targeted nearby
322: AISuperDefenseDistance=12  ; cells from base center that triggers the Force Shield consideration
 294: ChronoHarvTooFarDistance=50 ; keep chrono harvesters on their side of the map instead of teleporting far
```

用途（可执行）：

1. **难度分档不是黑盒**。`h,m,e` 三档数组是显式的，做陪练/课程学习时，可以直接按原版语义拉开难度，
   而不是自己发明"简单/普通/困难"的行为差异。
2. **多人局 AI 资金倍率被改成 `400,0,0`**（原 `400,300,200`）。方向是"只有 Genius 档保留资金倍率"，
   但 `0` 的引擎语义（=1× 还是 =禁用）我没在反汇编里确认，**[未核实]**，不要按"没有加成"直接建模。
3. `AIHateDelays` 给出"选敌人目标的帧延迟"、`AIRestrictReplaceTime` 给出"被打后只补墙/防御/电厂"的
   400 帧窗口——这两条能解释我们对局里看到的原版 AI"先修墙再反攻"的节奏，可写进规则老师的先验。
4. **`AIAutoDeployFrameDelay`（行 308）改写任务 #21 的做法**：注释说 AI 会让**处于 Guard 模式**的 GI
   自动部署（`15,25,100` 帧按 h,m,e），即 GI 部署在引擎里是"AI 的 Guard 逻辑 + 帧延迟"驱动的，
   不是只有点击一条路。我们已证实的是点击式 opcode 1 与 `Mission_Deploy` 都不翻转 `deployed` 位
   （`docs/ml-engine.md` M2l 更正），**还没试过把部队 mission 设成 Guard 类并等 ≥15 帧**。
   先验证这条（若可行则完全不必动 DLL）；注意它可能只在 AI 阵营 house 逻辑里生效，
   玩家单位是否走同一路径 **[未核实]**。

### 3.3 其他开发期信息（杂项，带出处行号）

```
 832: CanDetonateDeathBomb=no ; ... obsolete now that deathbombs cut      → 自爆炸弹是主动砍掉的功能
6637/6903/7606/7771/8364/8799: ;MovementZone=Normal ;gs FLAW needs to be changed to this when The Flaw is fixed
        → 官方自认的引擎缺陷（"The Flaw"）到发版仍未修，注释里留了预期改法
7784: ;MobileFire=false ; SJM: Looks like this was meant for the V3, but let's not enable it until we know we need it.
8691: [DISK];gs changed to K, as per the Master Name Doc → 存在内部命名规范文档《Master Name Doc》，未见流出
1940: ;206=GAGATE_A ;gs WHAT!?!?!? This was moved from building to Overlay ... This is so purely wrong!!! Argh!!!!!
13369: AIBuildThis=no ;took it out at HY's request -DB To fool the player -- it's not like it's necessary.
13454: AIBuildThis=no ;taken out to remove useless building - DB
```

署名缩写 `gs / SJM / DB / GEF / HY / Todd` 对应到具体哪几位开发者，**[未核实]**（不猜）。

---

## 4. 其余开发期材料清单（附可达性）

| 材料 | 内容 | 出处 | 状态 |
|---|---|---|---|
| 收藏版特典 DVD | "the DVD includes a professionally edited documentary of the making of Red Alert 2" + 未公开原画/幕后 | [GameSpot 2000 公告](https://www.gamespot.com/articles/command-and-conquer-red-alert-2-becomes-collectible/1100-2624296/) | 正文 403，原句取自搜索索引 **[二手]**；镜像有人提取并做了 [B站 Unity 重建版](https://page.sm.cn/blm/video-page-710/video?h=www.bilibili.com&id=26_3c640387a6b6ef76d0156c80d09c6135)（UP 主称含制作人采访、125→247 张原画）**[二手]** |
| 官方规则技术文档 | 署名 Westwood Studios 的 `rules.ini`/`art.ini` 参数说明，2000-10-25 提交 | [PlanetCnC 文件库](https://planetcnc.gamespy.com/Viewa76a.html?view=RedAlert2.Detail&id=61) | 老站，正文未抓取 **[未核实]** |
| 官方原站残片 | `westwood.ea.com/games/ccuniverse/redalert2/…`（2000-10-19 快照） | 由 [C&C Wiki RA2 条目](https://cnc.fandom.com/wiki/Command_%26_Conquer:_Red_Alert_2) 引用列表给出 | 本机 **无法访问 archive.org**（TLS 握手失败），快照未逐页读过 |
| Westwood 官方分发文件 | `ra2fansitekit.zip`、`ra2faq10.txt`、FinalAlert2 beta、官方地图包 | [Bachsau 档案目录](https://files.bachsau.com/Archives/Westwood/redalert2/) | 目录可达 **[一手]**，文件内容未下载核对 |
| 当年媒体探班稿 | 拉斯维加斯工作室实地试玩 + AI/平衡设计口述 | [新浪 2000-10-23](http://games.sina.com.cn/newgames/0010/10232842.shtml) | 在线 **[二手]** |
| 开发者排期自述 | Skaggs：开发到 6 月，之后进入 balancing and debugging；10 人团队 | [GameSpot 尤复 Preview](https://www.gamespot.com/articles/command-and-conquer-yuris-revenge-preview/1100-2707579/) | 在线 **[二手]** |
| 中文最佳综述 | TS 引擎复用、开发周期 3 年砍到 1 年、Westwood Pacific 缺 RTS 经验 | [触乐 2020-06-22](https://www.chuapp.com/mobile/287287.html) | 在线，编译综述 **[二手]** |
| 删减/预发布痕迹 | IFV 履带底盘的 alpha/beta 设计、未用 IFV 炮塔、磁暴步兵 cut 台词 | [TCRF RA2](https://tcrf.net/Command_%26_Conquer:_Red_Alert_2)、[C&C Wiki IFV](https://cnc.fandom.com/wiki/Infantry_Fighting_Vehicle) | TCRF 被 Cloudflare 拦（curl 403 / 浏览器卡验证）；IFV 条目经浏览器正文读取 **[二手]** |

---

## 5. 引擎源码与工具现状

- EA 官方开源：2020 年 [CnC_Remastered_Collection](https://github.com/electronicarts/CnC_Remastered_Collection)
  只有 `TiberianDawn.dll` / `RedAlert.dll`（红警 1）；2025-02-28 恢复 Perforce 存档后又放出
  Tiberian Dawn / Red Alert / Renegade / Generals-ZH。我实际翻了
  [CnC_Modding_Support](https://github.com/electronicarts/CnC_Modding_Support) 目录：Generals、Zero Hour、
  Renegade、Tiberium Wars、Kane's Wrath、RA3、Uprising、Tiberian Twilight 都在，**没有 RA2/TS 任何一项**。
- "EA 把 RA2/TS 源码弄丢了"在 HN、Reddit 与多家媒体反复转述，但我**没找到 EA 的书面确认** → **[未核实]**，
  表述时用"从未公开"而不是"已丢失"。
- 真实增量：2024-03 EA 与 Matthias Wagner、Luke "CCHyper" Feenan、Olaf van der Spek 把 TS/RA2 的地图编辑器
  **FinalSun / FinalAlert 2 升到 2.0 并首次以 GPL-3 放出 C++ 源码** ——
  [C&C Labs](https://www.cnclabs.com/maps/redalert2/finalalert2/)、[GamingOnLinux](https://www.gamingonlinux.com/2024/03/command-conquer-the-ultimate-collection-launched-on-steam-and-other-classics/)。
  这是制图工具链，不是引擎，对本项目的运行时注入没有直接帮助。
- 本项目已在用的替代路径不变：逆向 `gamemd.exe` + `rulesmd.ini`（见 `ai/docs/rules-reverse.md`）。

---

## 6. 明确未核实

1. 特典 DVD 影像是否有公开高清流出；B 站那版是民间 Unity 重建，非官方发布物。
2. PC Gamer / Retro Gamer / Edge 是否有 RA2 专版"Making of"——**未找到**，不等于没有（纸刊未数字化部分查不到）。
3. RA2 官方站是否存在类似红警 1"Research Archives"的单位设计页——未核实（archive.org 本机不可达）。
4. `MultiplayerAICM` 里 `0` 的引擎语义；`The Flaw` 具体指哪个寻路/移动缺陷。
5. 注释署名缩写与真人对应关系；《Master Name Doc》是否存世。

---

## 7. 可选的下一步（等你点头再做，不自动开工）

1. ~~把 3.2 的 `AI*` 键做一张"原版 AI 先验表"~~ **已做（2026-10-20）→ `ai/docs/ai-prior-table.md`**
   （键名 / 三档取值 / 官方注释原文 / 行号 / 用法，并纠正了"144 个全局键"的口径：144 是行数，
   去掉 104 行逐单位脚本标记后真正的旋钮是 40 行 / 41 个键名）。
2. 逐条扫完 91 行开发注释，挑出"被砍掉的机制"（deathbomb、V3 MobileFire 等），
   判断哪些在 RV/mod 里被复活——避免我们拿 mod 行为当原版。
3. 顺手把 wiki 与本地 `rulesmd.ini` 的数值冲突做成一张"可信度表"，防止后续 agent 再引用维基数字。
