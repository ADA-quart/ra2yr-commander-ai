# RA2 ML-native engine（不是 OpenRA 复刻）

> 2026-10-19 方向定稿。目标不是做一个能玩的 OpenRA 克隆，而是把 RA2/YR 的规则变成
> **可批量、可并行、可验证、可进 GPU 的机器学习环境**。OpenRA 只作为架构参考，不作为
> 实现目标或依赖。

## 1. 两条轨道

### A. Native Oracle（高保真参照）
原版 `gamemd` + `ra2yrcpp` + fast-bridge，作为规则真值和数据源：

- 共享内存状态快照（已有 Phase 1）
- 共享内存命令环（已有 Phase 2c）
- `RA2YRCPP_FASTLOOP=1` 去掉帧等待（已实现，待真局验证）
- 隐藏/无头、固定地图/阵营/难度、换局快照

它的职责不是承担最终大规模训练，而是：

1. 产生高质量轨迹；
2. 给 Tensor Core 做逐规则对拍；
3. 在 Tensor Core 不确定时做 oracle rollout。

### B. Tensor Core（最终训练引擎）
纯张量、无窗口、无 DirectDraw、无 Python 对象级循环的批量模拟器：

```text
state:  [B, N, F] entities + [B, P, G] players + [B, H, W, C] map
action: [B, N] entity actions + [B, P] player actions
step:   fixed-order tensor kernels (命令→移动→战斗→生产→经济→胜负)
```

第一版可以只覆盖 `basic` 课程需要的子集（电厂/矿场/兵营/重工、步兵/坦克/矿车、
移动/攻击、资金/电力/建造队列），再按课程逐步扩规则。未覆盖规则必须显式拒绝，
不能静默近似。

## 2. ML 特化原则

1. **批量优先**：任何状态和动作都先设计 batch 维度；禁止先写单局 Python 再靠多进程凑吞吐。
2. **固定步长**：引擎步与墙钟解耦；RL step 是确定性的 tick 数/动作窗口。
3. **确定性**：显式 RNG seed、稳定的实体排序、无隐式浮点/线程顺序依赖。
4. **稀疏到稠密**：实体表用 padded tensor + mask；地图用稀疏 tile / 网格 tensor。
5. **动作可掩码**：每个动作有 tensor mask，非法动作不进入策略分布。
6. **无渲染**：训练引擎不创建窗口、不调用 DDraw；可视化作为离线 replay。
7. **快重置**：reset 是 tensor 级清零/指针交换，不重建进程。
8. **Oracle 可对拍**：每个规则 kernel 必须能用 Native Oracle 的同状态片段验证。

## 3. 状态/动作 schema（第一版）

实体 `[B, N, F]`：

| 字段 | 含义 |
|---|---|
| `type_id` | 规则表索引 |
| `owner` | player id |
| `x,y` | cell 坐标（浮点/整数 leptons 均可，统一一种） |
| `hp, max_hp` | 生命 |
| `armor_id` | 装甲类型 |
| `mission` | idle/move/attack/harvest/build |
| `target_id` | 目标实体索引 |
| `cooldown` | 武器剩余 tick |
| `flags` | on_map/deployed/limbo/cloak |

玩家 `[B, P, G]`：资金、电力产出/消耗、建造队列、科技位图、胜负。

动作：

- `entity_action [B,N]`：NOOP / MOVE / ATTACK / STOP / HARVEST / RETURN
- `entity_target [B,N]`：目标 cell 或实体索引
- `player_action [B,P]`：生产类型、建造/放置、维修/出售
- `action_mask [B,N,A]`：由规则和当前状态即时计算

## 4. 规则 kernel 顺序（固定）

1. 应用命令（把动作写入实体/玩家状态）
2. 移动/寻路（先网格流场或 A*，后续可换 GPU 流场）
3. 目标选择与武器冷却
4. 伤害/死亡/残骸
5. 生产/建造/放置/经济
6. 胜负/超时/reset

顺序固定后，才能做跨 batch 的一致训练和 replay。

## 5. 里程碑

- **M0 ✅**：Native Oracle 命令环 + fastloop + 离线 ABI 测试；真局单实例 smoke 已完成（见 M2l）。
- **M1 ✅（原型）**：`ai/env/tensor_core.py` 已把移动、攻击、生产、经济、胜负、mask、网格观测写成 batch tensor kernel；`_tensor_core_test.py` 在 V100 上通过（batch=64，20 步，无 NaN/越界）。
- **M2 ✅（原型性能）**：Tensor Core 在 CUDA 上：8 类 basic 表 batch 2048≈114.6k；127 类 playable 表 batch 2048≈**84.2k env-step/s**（V100，微规则原型；不代表完整 RA2，下一步必须扩规则并做 oracle 对拍）。
- **M2b ✅（batch env 接口）**：`ai/env/tensor_core_env.py` 提供 `reset/step`、张量奖励、终局行自动重置；`_tensor_core_env_test.py` batch=32、60 步通过（96 次行级 reset）。
- **M2c ✅（数据驱动规则接口）**：`EntityTypeSpec` / `load_type_specs()` + `ai/env/tensor_rules.json`，先支持从 JSON 装载单位表；`sample_actions(mask)` 只采样合法动作。
- **M2d ✅（Native → Tensor 数据桥）**：`ai/env/tensor_snapshot.py` 把 FastState 快照按显式 `type_map/house_to_player` 转成 TensorState，支持单快照和 batch；`_tensor_snapshot_test.py` 通过（4 entities / batch=2）。
- **M2e ✅（原版规则提取）**：`ai/env/mix_reader.py` 直接读取原始 `expandmd01.mix`（含加密 MIX 分支），`ai/env/extract_rules.py` 抽取出 `ai/data/rulesmd.ini`（743,217 B / 1,477 sections，sha256 `b910b4b15c86d4f8…`）；默认生成 8 类 basic `tensor_rules.json`，`--playable` 生成 **127 类** `tensor_rules.playable.json`，`--full` 生成 **552 类** `tensor_rules.full.json`。
- **M2f ✅（Native/Tensor 观测对拍）**：`ai/env/tensor_parity.py` 用原始 FastState 数组独立重建观测；使用真实规则表对拍 `grid_max_abs≈1.5e-8`、`glob_max_abs≈7.5e-9`。
- **M2g ✅（真实 armor / Verses）**：从 `rulesmd.ini` 解析 11 项 armor
  顺序和每个 warhead 的 `Verses`，`Tensor Core` 已按
  `Damage × Verses[target.armor]` 结算单体命中；已验证
  GI/M60/SA 对 heavy 的 25% 和 Grizzly/105mm/AP 对 none 的 25%。
  manifest 同时保留 `CellSpread`、`PercentAtMax`、`ProneDamage`、
  `MinimumRange`，但范围伤害和 prone 状态尚未接入。
- **M2h ✅（战斗/生产子系统）**：加入逐发 `Burst` 调度（`burst_left` /
  `burst_timer`）、按 weapon `Speed` 的弹道飞行延迟、`CellSpread` +
  `PercentAtMax` 范围伤害、整数截断/最低 1 点伤害、`passable[B,H,W]`
  地形阻挡和局部八方向 steering、按 `Prerequisite` 的生产科技门控。
  新增 `_tensor_systems_test.py`，验证弹道延迟、溅射衰减、Burst 分次命中、
  barracks 解锁 GI、阻挡格不可进入。当前仍是局部避障，不是全局 A*；
  建筑放置、工厂分类和电力惩罚尚未接入。当前 playable batch=2048
  吞吐约 80k env-step/s（相比早期纯微规则 110k 的下降来自真实战斗/路径/
  科技 kernel）。
- **M2j ✅（矩形地图 / 真实 cell 网格）**：`TensorCoreConfig` 拆为
  `map_width/map_height`，`passable` 统一为 `[B,H,W]`；观测仍为
  `[B,9,64,64]`，但 X/Y 分别按真实边长缩放。新增 `ai/env/ra2_map.py`
  纯 Python 解析 `.map/.yrm` 的 `[Map]`、`[IsoMapPack5]`、
  `[OverlayPack]` / `[OverlayDataPack]`（LZO1X + Westwood LCW）。
  `faststate.py` 新增 `read_map_grid()`；DLL 在 map 变化时发布
  `CellClass` 的 `Passability`、`QuickPassable`、LandType、Height/Level、
  Overlay 原始网格。`NativeTensorAdapter` 只在 `map_seq` 变化时读取并安装
  真实阻挡，热换图自动重载；无 DLL 时用地图文件的矩形尺寸和
  outside-map 洞作兜底。
- **M2k ✅（离线验收）**：真实 `2_across_the_frost.map` 解出 `90×240`
  地图、21,480 tile 记录、21,175 个有效格、1,021 个 overlay 单元，
  0 重复 cell；LZO 与官方 minilzo、LCW 与 OpenRA 参考解码器逐块对照。
  `_ra2_map_test.py`、`_fastcmd_abi_test.py`、`_native_adapter_test.py`
  均通过。LZO/LCW/map reader 测试不启动游戏。
- **M2l ✅（Native Oracle smoke，2026-10-19）**：env127 隐藏单实例实测
  `map_seq=1`、原生 cell 网格 `238×238`、`QuickPassable=25509`、
  blocked `138`；通过命令环完成 DEPLOY、MOVE、ATTACK、STOP、PRODUCE，
  五条命令均 `state=OK/code=0`，`errors=0`，观测窗口内 `map_seq` 稳定。
  测试后已停游戏/隧道并恢复 env127 旧 DLL。
- **M2l 更正（2026-10-20，env4 真局 `_deploy_native_probe.py`）→ 该更正本身被 2026-10-21 推翻**：
  `state=OK/code=0` 只证明命令环受理并执行了回调，不等于单位真的展开——这一条仍然成立。
  但当时"GI 收 opcode 1 后 deployed 位 1400+ 帧始终为 0"不构成证据：
  状态解析器 `ClassParser::Infantry()` 根本不写 `deployed` 字段（只有
  `Unit()` 写 `UnitClass::Deployed`），步兵的该位是**恒 0 的死观测**，
  所以基于它得出的步兵展开负例（含 SELECT 后补发、mission 后补发、
  `Mission_Guard`/`Mission_Area_Guard` 驻守路线）全部作废。
  opcode 4 `TRY_TO_DEPLOY` 当时确实没有分支，落 `default: throw` → `code=90`。
- **M2l 重开（2026-10-21，离线反汇编 + DLL 重编 + 真局 census）**：`ai/env/_deploy_re.py`
  在本地 `gamemd.exe` 上确认 `TechnoClass::IsDeployed(0x6EF9E0)` 是纯字段读、
  未被任何派生 vtable 覆盖；`Deploy(0x7393C0)` 经虚表槽 197 门控、
  读写 FootClass 层字段，不是 `DeploysInto` 专用。
  **但 census 把它否掉了**：按 `IsDeployed()` 上报后，开局自身步兵读到
  `inf=55/55`（恒 1），所以 `0x6EF9E0` 不是部署状态，`ClassParser::Infantry()`
  的上报已回退为"不报"（报常量比不报更坏）。同一轮还暴露第二个坑：
  探针选中的 GI `health=0`，导致 `ACCEPTED_NOT_VISIBLE / row=None / errors=116 /
  PROBE_EXIT=5` 整串结果无意义 —— 目标选择现在与 rebind 同样要求
  `on_map && health > 0`。
  DLL 现存的两项改动保留：`UNIT_ACTION_TRY_TO_DEPLOY → DeployObject`，
  以及只读 `FASTCMD_OP_FIELD_PROBE`(op 8，任意对象字：u32/u8/WhatAmI/
  current_mission/IsDeployed，绝不改对局状态)，env4 md5
  `3126b1ace31c3f28401e1d7142b3b683`（旧 DLL 备份
  `ai/runs/libra2yrcpp.dll.bak_pre_infdeploy`）。
  下一步不再猜地址：`ai/env/_deploy_field_diff.py` 用 field probe 在
  「opcode1 部署 / MOVE 复位 / (opcode4 部署) / MOVE 复位 / Guard 驻守」窗口里对
  步兵对象 0x700 字节逐字差分，只留"同状态内恒定、跨状态翻转"的字，回答"哪个字段
  是部署位"和"哪个触发器能置它"。
- **M2l 真局 #1（2026-10-21，env4，field-diff）——采到两条硬事实后作废**：
  目标是一只存活 GI（`health=125`、`on_map=1`），A0/B0/A1 三个窗口全部采到
  （`none_words=0`），随后 **发出 opcode 4 的那一刻引擎就再也不出帧**：
  `Couldn't fetch result` 刷屏、命令环不再排空、`enqueue` 返回 `seq=0`，
  进程还活着（143 MB）但对局已死。结论：`DeployObject(0x7393C0)` 裸调用会卡死
  游戏线程，DLL 侧现在用 `HasDeployFlags(0x746DB0)` 门控（拒绝返回 `code=94`），
  脚本侧改成 `--allow-try-to-deploy` 才发。另一个观测：开局闲置步兵的
  `current_mission` **本来就是 5(Guard)**、`byte[0x90]=1`、`dword[0x6C]=自身血量`，
  这正好解释 `IsDeployed()` 为何恒 1——它是"站着能开火"的判据而不是部署状态，
  所以"设 Guard 促部署"从来就不是一个独立的触发器。
  这场的数据只存在内存里，随进程一起丢了，于是加了三条保险：每个窗口采样后
  **立即写 `ai/runs/fielddiff.samples.json`**（可 `--analyze-only` 离线重放）、
  **帧号不推进即判定引擎卡死并停止后续下发**、**spawn.ini 首次改动前存
  `spawn.ini.orig` sidecar**（被 kill 的那场没走到 `finally`，AIDifficulty 已手工复原）。
  DEPLOY 掩码仍收紧在 `Capabilities.transform_deploy_names`。
- **M2l 真局 #2（2026-10-21，env4，field-diff）✅ 部署确认生效、字段已定位**：
  默认序列（不发 opcode 4）五个窗口全部采到并落盘
  `ai/runs/fielddiff.samples.json`（A0/B0/A1/A2/B2 × 448 字，目标 GI
  `ptr=0x112e37c8`，全程同一只 GI：`d6c=125, whatami=15, mission=5`）。
  opcode1 窗口里翻转的字是 `0x10C(4→1) 0x50C 0x640(0→4338) 0x644 0x668(0→4338)
  0x66C 0x670(0→60) 0x6C4(0→28) 0x6F0 0x6F8 0x6FC`——其余是计时器/指针，或超出
  `sizeof(InfantryClass)=0x6F0` 的邻字；**只有 `0x6C4` 在 YRpp 里声明为
  `Sequence SequenceAnim`，且它的值 28 恰是 `Sequence::Deployed`**
  （`FIELDDIFF_TRACE off=0x6c4 win=opcode1_deploy A0=0 B0=28`）。
  YRpp `GeneralDefinitions.h:1225` 的 `enum class Sequence` 给出语义：
  `Deploy=27, Deployed=28, DeployedFire=29, DeployedIdle=30, Undeploy=31`。
  这次 `FIELDDIFF_CANDIDATES`（n=9）反而漏了 0x6C4：过滤器把 A1/A2 当"未部署基线"，
  而中间那次**近距离 MOVE 并没有真的让 GI 挪窝**，它们其实已是部署态——这就是 TRACE
  全量打印的价值，也说明 **Undeploy 分支尚未被验证**。
  三条旧结论同时作废：① "步兵部署不了"——opcode 1（Ctrl+D
  `NETWORK_EVENT_Deploy`）对 GI 有效；② 需要 `FootClass::Try_To_Deploy`——
  0x7393C0 其实是 **`UnitClass::TryToDeploy`**（YRpp `UnitClass.h`），
  对步兵裸调用正是真局 #1 卡死引擎的原因；③ Guard 驻守路线——开局闲置
  GI 的 `current_mission` 本来就是 5(Guard)，它不是独立触发器。
  **接入**：`ClassParser::Infantry()` 现按 `SequenceAnim` 写
  `deployed(28/29/30)/deploying(27)/undeploying(31)`；env4 DLL md5
  `81f42d6ced858a4c6d0f6138ab5d661c`（存档 `ai/runs/libra2yrcpp.deployobs.dll`）。
  **连带修正（重要）**：`deployed` 一直被下游当"是不是建筑"用，而
  `Building()` 从不写这个字段（只有 `Unit()`/`Infantry()` 写），所以它在两个
  方向上都是错的。fastbridge 对象行 flags 因此新增 **bit 9 `is_building`**
  （直接取 proto `object_type`，旧 DLL 留 0 = 复现旧行为），奖励
  `_side_value_fast`/`_side_value`、`observation.encode*/`、eval harness、
  adapter 的 `_is_building()` 全部改用它；否则 GI 一部署就被记成等额自身战损，
  还被计入建筑数。奖励口径变化：own-HP 从此只算战场对象（含已部署步兵），
  建筑价值改由 `n_bld`/建筑奖励项承担（long1 用的
  `RA2_REWARD_BUILD_BONUS=0` 覆盖仍有效），**与 long1 基线的奖励数值不再直接可比**。
  **动作空间**：DEPLOY 掩码由 `transform_deploy_names()` 放宽为
  `deploy_names()`（10 个），`transform_deploy_names` 已删除。
  **真局验证 #3~#6（2026-10-21，env4，`_deploy_native_probe.py`，exit=0）**：
  ① 部署可观测——开局 census `inf=0/29`，发 adapter 的 DEPLOY 后
  `flags 1→3`、`inf=1/29`、`DEPLOY_PROBE_VERDICT PASS`、环 `state=2/code=0`。
  ② **解除部署只能再按一次 DEPLOY**：opcode 1 是开关，两场独立复现
  `flags 11→9`、`deployed→0`，且都在 ~10 帧内翻转；而部署态下
  MOVE / ATTACK_MOVE / SELECT+MOVE / STOP+MOVE 四种发法一律无效
  （对象行 destination `w[7]/w[8]` 根本不写，mission 也不变；
  STOP 预置那次 mission 确实变成 13，可见命令落到了对象上）。
  ③ 对照组证明命令通道没问题：同一只 GI **未部署**时发 MOVE，真局 #5
  `mission 5→2` 且起步（`x 18624→18694`），环里 `x=22656,y=52864`
  正是目标格中心，坐标序列化没错。
  **接入（与原设计相反）**：`_deploy_slots` 现在包含"可部署且当前已部署"的
  对象，DEPLOY 模式改走这个池（`_select_units(action, pool)`）；
  `mobile_slots` 排除一切带 deployed 位的对象——引擎不听它的移动命令，
  留在池里只会让策略发无效动作。`unit_slot` 头表达不了
  (mode, slot) 联合合法性，所以已部署格仍出现在 `unit_slot` 里，
  对它的 MOVE 会在 `translate()` 记一次 `no selected units` 拒绝：
  可见的拒绝好过被引擎静默吞掉。`_deploy()` 文档已改成"切换部署态"。
  **仍未解决（新头号风险，与部署无关）**：真局 #6 的对照 MOVE 把
  destination 写进去了，但士兵 1250 帧没挪、mission 一直是 5；
  同一段代码两场一动一不动，差别在目标格**实际**能否寻路到达。
  adapter 的 `_passable` 取 `CellClass::QuickPassable()`
  （`hooks_yr.cpp:317`）只是粗判，不等于步兵可走。移动可靠性要单独立项，
  它比部署更直接地卡"能跟用户下棋"这条线。
  **探针已加对照组**（`_deploy_native_probe.py`，待下一场授权对局）：
  进 DEPLOY 阶梯之前先用 `candidate_cells()` 按 16/10/6/3 格由远及近发 MOVE，
  把"未部署态确实走过去的那一格"记成 `reach`；拿不到就打印
  `DEPLOY_CALIB no_reachable_cell -- undo result is void`，对照组之后目标死亡
  则 `reach` 作废并换活对象——从此不会再把寻路失败读成命令失败。
  **真局 #7（2026-10-21，env4，conda `ra2ai` 解释器，exit=0）**：对照组第一次
  真的跑通并**证实了可达性假设**——同一只 GI、同一半径 16 的三个候选格，
  `(52,206)`/`(68,190)` 两格 destination 写进对象行却 1200 帧不动、`mission` 一直 5，
  `(84,222)` 那格 `mission 5→2` 且起步 ⇒ `QuickPassable` 确实会把走不到的格
  放进来，#5/#6 的"MOVE 对部署态无效"里混着寻路失败。
  **但 #7 的 undo 结论作废**：受试 GI 在 DEPLOY 之后阵亡，原生指针被别的对象回收
  （slot `36→121`、type 变了、`health 125→400`），之后所有 `cleared=1` 读的都是
  冒牌货。三处修正已落地：① `live_row()` 用 type 校验受试身份，指针复用即判
  `DEPLOY_UNDO_VOID`；② undo 阶梯改**直接发命令环**——adapter 现在会主动拦掉
  部署态 MOVE，走 `translate()` 等于在测自己的掩码而不是引擎；③ 阶梯末尾加
  DEPLOY toggle 作为**阳性对照**（没有一条已知能清位的路，"什么都没清"不可证伪）；
  ④ `candidate_cells` 在同一半径内优先朝基地方向排，降低受试对象半路阵亡的概率。
  **真局 #8（决定性，全程同一只活 GI，`valid=1` 且 type 不变）**：
  对照组 `control-move=1`（半径 16 朝基地方向第一格就走通，`mission 5→2`、起步）；
  部署之后**五条移动路全部无效**——`move-to-reach`/`move-to-here`/
  `select-then-move`/`stop-then-move`/`attack-move` 全 0，且 destination 确实写进
  对象行（`(14464,52864)`）、`mission` 一直 5、人不挪，STOP 只把 destination 清成
  `(0,0)`；阶梯末尾阳性对照 `toggle-undeploy=1`（`flags 11→9`，12 帧），
  之后 `mobile-after-undeploy=1`。⇒ **解除部署只有 DEPLOY 开关这一条路**，
  #5/#6 的结论在有活对照 + 阳性对照之下复现成立。
  **真局 #9**：受试 GI 半路阵亡，新 `live_row()` 判出原生指针被回收，
  打印 `DEPLOY_UNDO_VOID` + `undo-ran-on-live-subject=0` 并拒绝下结论——保护有效。
  **#8 顺带查出两个真 bug，已修**：
  ① `_build_mask()` 的 `group[INFANTRY]`/`group[VEHICLES]` 过去只看 `mobile_slots`，
  而"步兵接敌后全体部署"正是最常见的实战态——group 头被掩掉之后
  **再没有任何合法动作能把他们叫起来**，整支永久冻在沙袋上。现在 group 头按
  "可下令集合"（`mobile_slots ∪ _deploy_slots`）计算，回归用例在
  `_native_commander_adapter_test.py`（slot 0 变成部署态 GI 后
  `deploy_slots=[0,3,4,5]`、`DEPLOY+INFANTRY` 落到 `[0x1000, 0x1003]`）。
  ② 教师只有"接敌时部署"却没有"脱离接触时起身"，已加 `stand-up-no-contact`
  （`down and not ready and not near_enemy` 才发，混合组不碰，避免抖动）。
  **可达性证据（#9）**：走通的那格 `passability=0, quick=1, land_type=5, level=1,
  overlay_type=102`；可下令集合里 `quick` 按定义恒为 1，所以能区分"接受/拒绝"的
  只可能是 `passability`（全图 255 未知、0/4/7/3/5）、`land_type`、`overlay_type`。
  朝基地方向排序后校准第一次就成功，反而采不到"拒绝样本"——负样本要专门跑一趟
  采样（移动可靠性专项）。
  另记：真局脚本必须用 `C:\Users\Alpha\.conda\envs\ra2ai\python.exe`，
  默认 `C:\Python314` 没有 `ra2yrproto`，会秒退伪装成引擎故障。
- **M2m ✅（伤害 Oracle，2026-10-19）**：命令环新增只读
  `TOTAL_DAMAGE_PROBE`；真实环境采样确认 `GetTotalDamage` 使用
  lepton 距离、`CellSpread`/`PercentAtMax` 线性和最终 floor。
  `AP` 在 `CellSpread=.3, PercentAtMax=.5, damage=100, heavy` 下，
  lepton 距离 `0/1/2/5/10` 返回 `100/99/98/96/93`；`SA` 的
  `CellSpread=0` 返回恒定值。Tensor Core 的 cell 距离公式与之一致。
- **M2n ✅（工厂/建筑/电力数据）**：`extract_rules.py` 从
  `Factory=` + `Prerequisite=` 推导单位所需工厂；Tensor Core 增加
  `power_out/power_drain/power_ratio`、工厂门控和显式建筑放置坐标。
  已由 `_tensor_core_test.py` 与 `_tensor_systems_test.py` 验证。
- **M2o ✅（Burst 相位探针 / 路径采样 / 低电力倍率，2026-10-19）**：
  `_phase_oracle.py` 在 env127 隐藏单实例中采样 FastState 的
  `currentBurstCount/currentBurstIndex/reloadTimer/ammo/weaponSlot`，
  并确认 `FireWeapon` 的 burst phase 实际位于对象 `+0x3B8`；MTNK
  路径采样已记录逐帧 lepton 坐标和转向。`TensorState.burst_index`
  已接入 0/1 原生相位；生产速度按原版
  `MinLowPowerProductionSpeed/MaxLowPowerProductionSpeed/`
  `LowPowerPenaltyModifier/MultipleFactory` 公式实现，规则值写入
  manifest 的 `power_rules`。`_tensor_systems_test.py` 已覆盖
  Burst 相位翻转、低电力 `.5/.8` 边界和双工厂 `1/.8` 倍率。
  **仍未完成**：真实战斗目标的弹道命中帧/BurstDelay 帧间隔、
  `FootClass::ProcessMovement` 的全路径等价、以及 `Powered=` 防御
  建筑的停火语义。
- **下一步**：在有射程内目标的 Oracle 场景中记录发射帧、Burst 子发
  帧、目标 HP 变化帧和 BulletClass 生命周期；再把路径预测接入
  `MapClass::PathfindingFind` 的轨迹对拍。完成这些前，Tensor Core
  的路径仍是局部 steering，不能当成原版全局寻路。
- **M2p ✅（完整状态/动作 schema，2026-10-19）**：实体动作扩为
  `NOOP/MOVE/ATTACK/STOP/HARVEST/RETURN` 六类；`TensorState` 增加
  `path_x/path_y/cargo/ore/ammo`，全局观测扩到 19 维并纳入双方
  power ratio、矿车货仓、矿车/精炼厂数量、生产 active/timer、
  平均 ammo/reload。Native FastState 新增对象扩展表：
  `TechnoClass+0x33C` 的 `StorageClass[4]`、UnitClass
  `Unloading/IsHarvesting`；house padding 发布精确
  `GetPowerRatio`；factory padding 发布队首生产类型；12 B cell
  记录发布 `CellClass::GetContainedTiberiumValue`。命令环新增
  `UNIT_MISSION`，直接下发 `Mission_Harvest=10` /
  `Mission_Return=12`。未知 native type 不再回退到 type 0。
  **边界**：Native 侧的 Harvest/Return 已做真局对拍，但矿价深度、
  矿田再生与 Tensor Core 的 `ore_value=1.0`、`harvest_rate=1.0`
  仍是占位参数。
  **真局补测（15:0x）**：env127 隐藏单实例完成
  `ECONOMY_ORACLE_OK`；Harvest 使 cargo `0→20`，自动卸矿 money
  `16100→16600`；显式 Return 再使 cargo 清零、money 到 `17600`，
  command ring `errors=0`。因此 Harvest/Return 路径已验证，
  仅 Tensor Core 的经济数值仍未与其对齐。
- **M2q ✅（通行性掩码标定，2026-10-21）——`quick` 这一列整个不该参与**：
  `quick == 1` 曾被当成可行走掩码用在三处：`native_commander_adapter._refresh_map`、
  `native_adapter._mask_from_native_grid`、`commander_observation` 的 grid 通道 0。
  源码级事实：`CellClass::QuickPassable`@0x487950 就是
  `Cell::IsPassable(x*256+128, y*256+128, Isometric::InitTables(...))`，
  即在格心做一次**等轴斜坡进入**判定——它既不是"开阔平地恒读 0"，
  也不是可行走掩码（"过近似""严重低估"两种说法都不必成立，它两头都错）。
  **最终口径 `faststate.passable_mask()`：只有 `passability ∈ {0 Passable,
  1 Crushable, 5 HasFreeSpots}` 可下地面命令，`{2 Destroyable, 3 Beach, 4 Water,
  6 Impassable, 7 OutsideMap, 0xFF 未写}` 一律不可走；`quick` 不再读。**
  标定 = 44 发分类靶单兵 MOVE 探针（`env/_passable_class_probe.py` →
  `ai/runs/passable_class{1,2,3}.out.log` 在 env127 的 arctic_circle 238×238、
  `passable_class_dryheat{,2}.out.log` 在 dry_heat 122×122），每发之前都等受试 GI
  **站定**（`Mission == Guard`）——这条门是证据能不能用的关键：更早那批 20 发
  （`deploy_ctx4_reach`）没有 idle 门，`Mission='Move'` 完全可能是**上一单还在走**，
  它那两条"Beach/Water 被接受"就是这么来的。判据 = `Mission` 变 Move **且**与目标格
  切比雪夫距离缩小；`--chase` 会先把兵走到目标**隔壁一格**再下单，
  于是拒绝就只能是"这格进不去"而不是"这条路走不通"。
  引擎裁决（`(passability, quick)`）：接受 (0,0)×5、(0,1)×7、(5,0)×2；
  拒绝 (2,1)×7、(3,0)×2、(3,1)×6、(4,1)×6、**(6,1)×3**、(7,1)×6——
  **九个类内部零分裂**（同一类没有一次既进得去又进不去），其中 18 发在 `d0=1`
  （已贴到目标隔壁）下单，7 接受 / 11 拒绝，`p=6` 的 3 发全部是紧邻被拒。
  ⇒ `quick == 1` 只对 **9/44**，本规则 **44/44**。
  顺带全图 census（`env/_passable_census.py`，已包成可换图的
  `env/_passable_map_census.py` → `ai/runs/passable_map_census.out.log`）：
  arctic_circle `quick==1` 判可走 25308 格、本规则 13239 格（0.447 → 0.234），
  剔掉水 6327 + OutsideMap 4233 + 树墙 479 + 海滩 1319、加回 `q=0` 的 p=0/p=5 共 289 格；
  dry_heat 7014 → 5294（0.471 → 0.356），剔掉 Impassable 554 + OutsideMap 1520 + 树 10。
  另有 55% 的格 `passability=255`（表没写），两套规则都拒。
  **图的来源**：本机地图池 = pyra2yr 自带两张明文 `.map`（arctic_circle / dry_heat）
  + `game` 根目录 7 张 `.mmx`（EB1-5、amazon、invasion；**是 MIX 容器不是明文 INI**，
  首字节 `\0\0\03\0`，只能让引擎按文件名加载，不能复制成 `spawnmap.ini`）
  + `MAPSMD03.MIX`（4.4 MB，未拆，要 Blowfish 的 mix reader）。换图已验证：
  覆盖实例的 `spawnmap.ini` 就够，`Scenario` 不用动。`p=6` 就是靠换到 dry_heat 才测到的
  ——arctic_circle 上这类**一个格都没有**。
  **遗留**：只剩 `p=1 Crushable` 零格、从未被测（它本来就是"车辆碾压"语义，与步兵不同）；
  单兵种（GI）；n=44、两张图、两种 theater；车辆/坦克要另开一轮。
  **后果（已量化，#33）**：掩码是在**录制时就写死**进数据的——
  `commander_observation.py:98`（grid 通道 0）和 `native_commander_adapter.py:410`
  （动作合法目标掩码 `mask_target_cell`）都在录的时候调用 `passable_mask()`，
  npz 里只存 `grid (4,64,64)`，**没有保留原始 `passability`/`quick` 平面**，
  所以旧数据无法离线重算，教师当年被打断的 MOVE 标签同样是旧掩码筛过的。
  arctic_circle 上合法地面目标从 25308 格缩到 13239 格（0.447 → 0.234，≈0.52×），
  `runs/commander_bc_v2_r2.pt`、`commander_ppo_v2_long1.pt` 这些 checkpoint 与
  `p0_d2_*`/`v2_*` 数据集都带着错的通行平面，跟当前代码做 parity 必然漂移。
  **结论：要往下走只能重采 + 重评，不存在"修补旧数据"这条路。**
- **M2r ✅（部署—起身闭环 + 起局守卫，2026-10-21）**：env4 真局
  `_deploy_context_probe4` 显示 DEPLOY 在"行走中""走停后"都落得下
  （`deployed=True flags=3 seq='Deployed'`），再按一次即解除
  （`deployed=False flags=1`）；DAgger `dagger_ctxfix1` 里 `down`
  从 0→10 并稳定保持到 step 350、教师随后切 DEFEND，
  `DEPLOY_SETTLE_FRAMES=40` 的 dwell 门确实挡住了"自己撤销自己"。
  顺带清掉两处会误导后人读日志的测量缺陷：DAgger 曾在任何游戏 tick 之前
  读命令环，永远打印 `ring=0/0`（现在每按一次只打一行 `DAGGER_DEPLOY`，
  看下一条 `DAGGER_STATE` 的 `down` 才能区分"没落"与"互相抵消"）；
  `_deploy_context_probe2.py` 在受试对象已 `gone` 时抛 `KeyError`。
  `game_manager.bridge_dll_stale()` 在 `start_game` 里比对实例
  `libra2yrcpp.dll` 与 `game_ai1` 规范构建的 md5，不一致打
  `BRIDGE_DLL_STALE`（**只警告不致命**，`_phase_oracle.py` 一类脚本会故意换
  实验 DLL）。背景：env127 曾带着 10-19 的旧 DLL 跑了一整轮负探针，
  那个版本的类解析根本不写 `deployed` 位。farm 现状 129 实例全部匹配。
- **M2s ✅（教师自评 A/B：通行掩码修正到底改变了什么，2026-10-21）**：
  `eval_commander_v2_harness.py` 新增三个开关——`--policy teacher`（规则教师
  直接驱动整局，测的是教师本身而不是它的 BC 克隆）、`--map <name>`（用
  pyra2yr 的明文地图覆盖实例 `spawnmap.ini`，退出还原，于是同一协议能换图跑）、
  `--legacy-mask`（只把 `passable_mask` 换回标定前的 `quick == 1`，其余全同，
  作为掩码改动的对照臂）。协议与旧基线一致：units 8、AI 1 家、
  `AIDifficulty=0`、handicap 0、`scenario none`、GameSpeed 1、每局进程重启、
  1500 决策上限、trainer 之外的同一 observe→act→step 次序。
  **结果（每格 = 存活决策数 / 结局）**：
  新掩码 arctic_circle 1472 / 1323 / 1243 **全是 loss（`my_hp=0`）**，
  模式 94–95% ATTACK、HARVEST 与 PRODUCE **恒 0**、`money≈300`、`buildings=0`；
  新掩码 dry_heat 1016 / 741 同样 loss，但模式完全不同
  （PRODUCE 266 / BUILD 138 / HARVEST 24，探索 9% vs arctic 的 1.4%）；
  **旧掩码对照 arctic 两局都打满 1500 且 `outcome=timeout` 没死**
  （`my_hp` 12073 / 1454，`units` 41 / 12，`buildings=3`，
  敌方 HP 39515 / **46460 = 全部六局里最高**）。
  **⇒ 掩码修正没有提高教师强度，它只是让命令真的执行**：旧掩码下 arctic
  25308 个"合法"地面目标里约 48% 是水上/树墙/海滩/图外，教师那个
  "挑离基地最远的合法格"的启发式有一半概率把部队往引擎会静默丢弃的格上指，
  于是**"不动"被计成"存活"**——旧掩码那两局敌方长到 4 万 HP 以上、
  己方还留着 3 座建筑，正是没打仗的样子。
  **口径后果（读任何旧数字都要知道）**：`decision_steps`/存活在
  `quick == 1` 与 `passable_mask` 之间**不可比且方向相反**，
  BC ~476、p0b ~1025、long1 ~754 这批参考点里的高存活含有"命令没落地"的成分，
  long1 的"龟缩"结论因此多了一层测量污染。以后评进度只看
  **敌方 HP 下降量 + 首胜有无**，不再拿存活数当能力。
  **对 #36 的影响**：全量重采的定位从"解锁胜利"降级为**数据卫生**
  （标签与观测通道 0 现在诚实、教师不再被静默拒绝污染），
  重采本身不会带来胜局；真正的天花板是教师不会运营——
  arctic 三局零经济裸攻，这一条要单独修。
- **M3**：basic 课程全规则覆盖；用 Tensor Core 起 PPO，Native Oracle 只做周期校验。
- **M4**：mid/hard 规则扩展、地图池、阵营/难度课程；GPU 端训练成为主路径。

## 6. 当前代码落点

- `ai/env/faststate.py`：共享内存状态 + 命令环客户端
- `ai/env/actions.py`：命令环优先的动作执行器
- `ai/env/ra2_env.py`：Native Oracle 环境
- `ai/env/observation.py`：现有 numpy 观测（后续迁到 tensor batch）
- `ai/env/tensor_core.py`：ML-native micro-simulator（M1/M2 原型）
- `ai/env/tensor_core_env.py`：batch gym-like 适配器（自动 reset）
- `ai/env/tensor_snapshot.py`：Native FastState → TensorState 转换/批量适配
- `ai/env/native_adapter.py`：Tensor Core 观测/动作 ↔ ra2yrcpp 命令环的 Native Adapter
- `ai/env/ra2_map.py`：原版 `.map/.yrm` 读取器（矩形尺寸、IsoMapPack5、LZO1X、LCW、overlay）
- `ai/env/tensor_parity.py`：Native 快照与 Tensor Core 观测对拍
- `ai/env/mix_reader.py` / `extract_rules.py`：原始 MIX → rulesmd / 规则 JSON
- `ai/env/tensor_rules*.manifest.json`：类型 + weapon + warhead + armor 顺序的完整数据入口
- `ai/env/_tensor_core_test.py`：Tensor Core 正确性/吞吐测试
- `ai/env/_tensor_combat_rules_test.py`：真实 Verses × armor 对拍
- `ai/env/_tensor_systems_test.py`：弹道、Burst、溅射、科技门控、阻挡格测试
- `ai/env/_native_adapter_test.py`：Native 快照/对象指针 → 命令环离线测试
- `ai/env/_ra2_map_test.py`：真实地图解包与矩形 cell 网格测试
- `ai/env/_native_oracle_smoke.py`：单实例隐藏 Native Oracle smoke（不在训练循环中使用）
- `ai/env/_passable_census.py`：全图 `passability×quick` 直方图与新旧掩码分歧（一次性，开一局读一次表）
- `ai/env/_passable_class_probe.py`：按 `(passability, quick)` 类下单兵 MOVE 标定可达性（`--chase` 贴到隔壁再下单）
- `ai/env/_tensor_snapshot_test.py`：Native/Tensor 状态转换测试
- `ai/docs/fast-bridge.md`：Native Oracle 桥细节
- `~/ra2yrcpp/src/fastcmd.hpp` / `hooks_yr.cpp` / `commands_game.cpp`：DLL 侧命令环与快循环

## 7. 明确不做

- 不把 OpenRA 作为运行时依赖；
- 不先做“能玩的克隆”再考虑 ML；
- 不为每个单位/建筑写 Python 对象循环；
- 不把渲染窗口隐藏当成“无渲染”；
- 不用未对拍的近似规则直接开始长训。
