# RA2/YR 真实规则逆向笔记

本文只记录能从本地原版工件复核的事实，以及 Tensor Core 当前采用的
最小实现。未验证的内容单独列为 unknown，不把近似值冒充原版规则。

## 1. 工件与基本身份

- 原版可执行文件：`C:\Projects\hsjj\ai\game_ai1\gamemd.exe`
  - SHA-256：`7b8a068535d6af06845edf95ae829b113d00c02909330e16f197426cd7db94b6`
  - PE32，默认装载基址 `0x400000`
- 规则文件：`C:\Projects\hsjj\ai\data\rulesmd.ini`
  - 来源：`game_ai1\expandmd01.mix`
  - SHA-256：`b910b4b15c86d4f85bc2961ef245adf9c9d9f0e9f52ad8e0d93d851a45f7949c`
  - 1,477 个 section，743,217 bytes
- 参考逆向源码：`C:\Projects\hsjj\ai\vendor\RA2YR_ReSource`
  - `src/type/warhead_type.hpp`
  - `src/type/weapon_type.hpp`
  - `src/core/enums.hpp`

## 2. Warhead 的真实内存布局

`gamemd.exe` 的 `WarheadTypeClass` 构造函数位于 `0x75CEC0`，`ReadINI`
位于 `0x75D3A0`。反汇编可以确认：

- `+0x98`：`double Deform`
- `+0xA0`：`double Verses[11]`
- `+0xF8`：`double ProneDamage`
- `+0x100`：`int DeformThreshold`
- `+0x104`：`AnimList` 的内嵌 `DynamicVectorClass`

`ReadINI` 在 `0x75DE06` 执行 `lea ebx,[esi+0xA0]`，随后以 `0xB`
（11）为循环次数解析 `Verses` 的每个百分比，将结果以 8-byte double
写回 `[ebx]`。因此 `Verses` 不是近似表，也不是 float，而是原版引擎
实际使用的 11 个 double。

## 3. Armor 的真实顺序

原版 `.rdata` 的字符串指针表位于 `0x7E5210`。按索引读取这 11 个
`char*` 指针，顺序为：

```
none
flak
plate
light
medium
heavy
wood
steel
concrete
special_1
special_2
```

`0x772A50` 是原版字符串到 armor index 的查表函数：它从 `0x7E5210`
开始，每次加 4 bytes，直到 `0x7E523C`，返回字符串匹配的索引。
这与 `Verses[armor]` 的 11 项一一对应。

## 4. Weapon 的真实字段

`WeaponTypeClass` 的关键字段（`src/type/weapon_type.hpp`）包括：

```text
Damage, ROF, Range, MinimumRange, Burst, Speed,
Projectile, Warhead, AmbientDamage
```

`rulesmd.ini` 中的 `Range` 是格数口径；引擎内部将它换算成 leptons
（1 cell = 256 leptons）。当前 Tensor Core 的 cell 坐标直接保留
`Range` 格数，不把 lepton 内部表示暴露给策略。

已从原版 rules 复核的代表性数值：

| Section | 类型 | Strength | Cost | Primary | Damage | ROF | Range | Warhead |
|---|---|---:|---:|---|---:|---:|---:|---|
| E1 | GI | 125 | 200 | M60 | 15 | 20 | 4 | SA |
| MTNK | Grizzly | 300 | 700 | 105mm | 65 | 60 | 5 | AP |
| GAPOWR | Power Plant | 750 | 800 | - | 0 | - | - | - |
| GAREFN | Refinery | 1000 | 2000 | - | 0 | - | - | - |
| GAPILE | Barracks | 500 | 500 | - | 0 | - | - | - |
| GAWEAP | War Factory | 1000 | 2000 | - | 0 | - | - | - |

`SA` 和 `AP` 的真实 11 项 `Verses`：

```text
SA = 100%, 80%, 80%, 50%, 25%, 25%, 75%, 50%, 25%, 100%, 100%
AP = 25%, 25%, 15%, 75%, 100%, 100%, 65%, 45%, 60%, 60%, 100%
```

## 5. 伤害规则（当前实现）

对单体直接命中，Tensor Core 现在使用：

```text
hit_damage =
    weapon.Damage
    * warhead.Verses[target.armor_id]
    * burst
```

这对应原版的基本 `Damage x Verses` 规则：

- 对 `Armor=heavy` 的 Grizzly，GI 的 M60/SA 每发是
  `15 * 0.25 = 3.75`。
- 对 `Armor=none` 的 GI，Grizzly 的 105mm/AP 每发是
  `65 * 0.25 = 16.25`。
- `Verses=0%` 不造成伤害；`1%`/`2%` 的 acquisition 语义在后续
  目标选择扩展中处理。
- `Burst` 当前作为每个 fire event 的总发数乘以单发伤害；真实引擎的
  burst 子帧间隔已以 `burst_left` / `burst_timer` 调度为独立 shot，
  但精确到逻辑帧的相位仍需 Native Oracle 对拍。
- `CellSpread` / `PercentAtMax` 已进入战斗 kernel：主目标满伤，范围内
  目标按线性衰减；最终伤害使用整数截断，并对正伤害至少保留 1 点。
- `ProneDamage` 已进入 manifest，但当前 kernel 还没有“步兵 prone”
  状态位，所以尚未应用。
- 移动使用 `passable[B,H,W]` 与八个方向的局部合法步进，能避开阻挡格，
  但还不是全局 A*/流场寻路。
- 地图读取器将原版等距地图转换为 `H = 2 * Size.Bottom`、`W = Size.Right`
  的 cell 网格；`IsoMapPack5` 每块是
  `uint16 compressed_len + uint16 uncompressed_len + LZO1X`，
  每瓦片 11 bytes；`OverlayPack/OverlayDataPack` 是分块 LCW。
  这不等于可通行性：真实 cliffs/water/overlay/bridge 仍以原生
  `CellClass::Passability` / `QuickPassable` 为准。

2026-10-19 的 env127 隐藏 smoke 已实测 `238×238` 原生 cell 网格，
`QuickPassable` 25509 / blocked 138；DEPLOY/MOVE/ATTACK/STOP/PRODUCE
五条命令全部 `code=0`，命令环 `errors=0`。这一步验证的是桥接与状态口径，
不等价于逐条规则对拍。

2026-10-20 补测（env4 真局）当时得到的"GI 部署无效"结论**作废**：
`code=0` 的 DEPLOY 之后 deployed 位不翻转，但反汇编状态解析器发现
`ClassParser::Infantry()` 从来没有写过 `deployed`（只有 `Unit()` 写
`UnitClass::Deployed`），所以步兵的 deployed 位恒为 0——那是**观测缺口**，
不是引擎限制。同批次的 SELECT 后补发、先发任务再补发、`Mission_Guard(5)`、
`Mission_Area_Guard(11)` 以及驻守后再 DEPLOY，五个"负例"全部因此不成立，
`TRY_TO_DEPLOY`(opcode 4) 当时也只是本 build `unit_action()` 里没有 case、
落到 `default: throw` 返回 `code=90`。

2026-10-21 离线定位（本地 `gamemd.exe` + capstone，脚本
`ai/env/_deploy_re.py`）：`TechnoClass::IsDeployed = 0x6EF9E0` 体是
`this->byte[0x90] && this->dword[0x6C] && (global_0xA8E7AC || !this->byte[0x81])`，
纯字段读、内部无调用，且**没有出现在 Infantry/Unit/Foot 任一张 vtable 里**
（即未被派生类覆盖），因此可以对任意 TechnoClass 直接 cdecl 调用；
`Deploy = 0x7393C0` 的入口用 `call [vtable+0x314]`（槽 197）做门控、随后读写
`[this+0x5a4]`/`[this+0x674]` 这类 FootClass 层字段，不是 `DeploysInto` 专用路径。
曾据此把 DLL 改成步兵用 `IsDeployed()` 上报 `deployed`，但 2026-10-21 真局 census
读出 `inf=55/55`——所有存活步兵一律为 1，所以 `0x6EF9E0` **不是部署状态**，该上报已
回退（宁可不报也不报常量）。同一轮重测还有第二个坑：探针选中的 GI `health=0`，
死人接单不做事，因此那一轮的 `ACCEPTED_NOT_VISIBLE / errors=116 / exit=5` 全部作废；
目标选择现在与 rebind 一样要求 `on_map && health > 0`。DLL 保留的是
`UNIT_ACTION_TRY_TO_DEPLOY → ABIGameMD::DeployObject`，并新增只读
`FASTCMD_OP_FIELD_PROBE`(op 8)；下一步用 `ai/env/_deploy_field_diff.py` 在
部署→移动→部署→驻守四个窗口里对整块对象内存做差分，**量出**哪个字才是部署位，
而不是再猜第三个地址（脚本已离线自测，只差一场授权对局）。**2026-10-21 真局 #1
的收获**：A0/B0/A1 采样正常，但发出 opcode 4 `TRY_TO_DEPLOY`（裸调
`Deploy(0x7393C0)`）的瞬间引擎停止出帧、命令环不再排空——该入口会把对局卡死，
已加 `HasDeployFlags(0x746DB0)` 门控并在脚本里改为可选；同时看到开局闲置步兵的
`current_mission` 本来就是 `5(Guard)`，所以"设 Guard 促部署"不是独立触发器。
详见 `docs/ml-engine.md` M2l 真局 #1。`rulesmd.ini` 行 308
`AIAutoDeployFrameDelay=15,25,100` 那条"驻守→自动部署"是否也本来就成立，
同样要在这次量测之后重新判定。
**2026-10-21 真局 #2（field-diff）量到了**：opcode 1 部署窗口里翻转的偏移有
`0x10C/0x50C/0x640/0x644/0x668/0x66C/0x670/0x6C4/0x6F0/0x6F8/0x6FC`，其中只有
`0x6C4` 在 YRpp 里是 `Sequence InfantryClass::SequenceAnim`，值从 `0` 变 `28`，
而 `enum class Sequence`（`GeneralDefinitions.h:1225`）定义
`Deploy=27, Deployed=28, DeployedFire=29, DeployedIdle=30, Undeploy=31`。
所以步兵的部署状态就是当前播放的动画序列，`ClassParser::Infantry()` 已按它上报，
"三条路径全负"整批作废。`0x7393C0` 是 **`UnitClass::TryToDeploy`**
（YRpp `UnitClass.h`，`JMP_THIS(0x7393C0)`），对步兵裸调它才是真局 #1 卡死引擎的
原因。`AIAutoDeployFrameDelay` 那条改成看序列号判定，不要看 `deployed` 位。
所以"命令被受理"与"规则生效"必须分两次验证，见 `docs/ml-engine.md` 的 M2l 更正；
而"规则没生效"还必须再问一次"这个状态到底有没有被观测到"，以及"这个观测是不是恒值"。

GI 部署的 ini 侧账目（`[E1]`，**[本地]** 可复现）：`Deployer=yes`、`DeployFire=yes`、
`Armor=none`、`Strength=125`；未部署 `[M60] Damage=15 ROF=20 Range=4 Warhead=SA`，
部署后 `[Para] Damage=25;23 ROF=15 Range=5 Warhead=SSA` —— DPS 约 0.75 → 1.67/帧
（≈2.2×），射程 4 → 5。注意 `[E1]` **没有** `DeployFireWeapon` 键，且两种状态下
`Armor` 都是 `none`，所以"部署后防御提高"不是 ini 里的属性变化，
而是引擎对 `deployed` 状态的额外减免（倍数尚未在反汇编里确认，**[未核实]**）。

同日的 `TOTAL_DAMAGE_PROBE` 直接调用 `MapClass::GetTotalDamage`
（`0x489180`），确认距离参数是 lepton，范围为 `CellSpread * 256`。
对 `AP`（`CellSpread=.3`、`PercentAtMax=.5`、heavy 100%）
输入 damage 100、armor heavy，距离 `0/1/2/5/10` 返回
`100/99/98/96/93`；对 `SA`（`CellSpread=0`）返回恒定值。
因此当前范围伤害 kernel 的 cell 公式
`1 - (1-p) * (cell_distance / CellSpread)` 与引擎一致，
最终正伤害在 `GetTotalDamage` 内按 floor 落地；最低 1 点是后续
ApplyDamage 层的行为，不能混入该函数。

`rulesmd.ini` 的 `Factory=` 在建筑上标明生产类别
（如 GAPILE=`InfantryType`、GAWEAP=`UnitType`），单位自身的
`Prerequisite=` 可用来推导其所需工厂；`Power=` 对发电建筑为正，
对消耗建筑为负。当前 Tensor Core 已保留这两组字段，低电力倍率
仍未做原版对拍，故暂不施加近似减速。

范围伤害的公开规则口径是：距离 `d <= CellSpread` 时，

```text
falloff(d) = 1 - (1 - PercentAtMax) * (d / CellSpread)
```

见 [PercentAtMax](https://modenc2.markjfox.net/PercentAtMax)。Tensor Core
已采用该线性插值；原版对整数格中心、边界和非同格距离的处理仍需对拍。

注意：这不是最终伤害模型。原版还会叠加老兵/精英倍率、距离衰减、
地形、特殊 warhead 标志和随机/散布；这些字段已保留，未静默近似。

## 6. Tensor Core 数据入口

`ai/env/extract_rules.py` 现在生成三种 manifest：

- `ai/env/tensor_rules.manifest.json`：8 类 basic
- `ai/env/tensor_rules.playable.manifest.json`：127 类 playable
- `ai/env/tensor_rules.full.manifest.json`：552 类 full

manifest 包含：

- `armor_order`：11 项 armor 名称
- `types`：每个类型的 `armor_id`、`verses`、`burst`、`minimum_range`
- `weapons`：真实 weapon 字段
- `warheads`：真实 warhead 字段

旧的 `tensor_rules*.json` 列表格式保留，`load_type_specs()` 同时接受
list 和 manifest。

## 7. 尚未解决的逆向项

以下项目已明确标成未验证，不能拿来做“逐帧等价”结论：

1. `Verses` 乘积后的整数截断/舍入和最小伤害的原版精确规则。
2. `Burst` 子发间隔、ROF 与逻辑帧的精确相位。
3. `CellSpread` 范围伤害的整数格中心、边界和 `PercentAtMax` 的实际插值。
4. `DriveLocomotionClass::ProcessMove` 的加速度、转向和 `MovementSpeed`
   与 `Speed`/256 的精确换算。
5. 生产队列的工厂分类、建筑放置、电力惩罚和完整科技树。

第 1、3 项的整数伤害/`CellSpread`/`PercentAtMax` 已由
`TOTAL_DAMAGE_PROBE` 实测确认；下一步优先对拍第 2、4 项（Burst 相位、
移动/寻路），再扩展 Tensor Core。在完成对拍之前，不能把 Tensor Core
的分数当成原版游戏胜率。

## 8. Burst / 路径 / 低电力（2026-10-19）

### Burst phase

`TechnoClass::FireWeaponBurst` 的实际 `FireWeapon` 路径在
`0x6FDD50`。其 burst 索引用的是对象 `+0x3B8`，而不是头文件布局表里
可能看到的 `+0x37C`：

```asm
mov edx, [esi+3B8h]
inc edx
mov [esi+3B8h], edx
idiv dword ptr [ecx+9Ch]     ; weapon.Burst
mov [esi+3B8h], edx
```

因此 FastState 的相位探针同时发布：

```text
+0x210 currentBurstCount (uint32)
+0x3B8 currentBurstIndex (int32, 0/1 phase)
+0x20C reloadTimer.TimeLeft
+0x310 ammo
+0x13C currentWeaponSlot
```

这些字段放在原对象记录的 5 个 padding word 中，不改变共享内存 ABI。
`currentBurstIndex` 的更新是逐发 `(index + 1) % Burst`，不能把整个
Burst 当成一次伤害事件。子发之间的实际帧间隔仍需要战斗目标进入射程后
继续采样；不能在 Tensor Core 里用固定“每步一发”冒充原版 BurstDelay。

静态上还可以确认 `0x6FCFA0` 的 burst 延迟选择：当
`currentBurstIndex` 在 `1..weapon.Burst` 范围内且单位类型存在时，引擎
读取 `UnitTypeClass + 0xE44 + index*4`（即 BurstDelay0..3）；若该值为
`-1`，走 `Game::Random(3,5)`。因此没有显式 BurstDelay 的武器，子发间隔
是 3..5 个逻辑帧，不是一条固定的 `ROF`。Tensor Core 当前一个 step 代表
多个逻辑帧，只能把它近似成一个 step；这一点仍标记为未对拍项。

### Path sample

env127 隐藏单实例、临时 `UnitCount=10` 的 MTNK 采样（FastState 原始
lepton 坐标，帧号来自 `GameState.current_frame`）已确认：

```text
start: frame=33, x=19584, y=52864
path:  frame=48, x=19558, y=52864
       frame=56, x=19356, y=52842
       frame=64, x=19182, y=52718
```

目标接近后，`ATTACK` 会继续走路径而不是瞬移；路径存在逐帧转向和阻挡
绕行。当前 Tensor Core 的局部八方向 steering 只是降级实现，不能据此
宣称与原版寻路等价。下一次路径对拍应把 `FootClass::ProcessMovement`、
`MapClass::PathfindingFind` 与实际坐标轨迹放在同一帧序列上比较。

### 低电力生产倍率（已实现）

原版入口 `HouseClass::CalcProductionSpeed` 在 `0x6F47A0`，读取
`[General]` 的四个值：

```text
MinLowPowerProductionSpeed=.5
MaxLowPowerProductionSpeed=.8
LowPowerPenaltyModifier=1
MultipleFactory=.8
```

对电力比例 `r = power_output / power_drain`，先计算速度因子：

```text
s = 1 - (1 - r) * LowPowerPenaltyModifier
s = max(s, MinLowPowerProductionSpeed)
if r < 1 and s >= MaxLowPowerProductionSpeed:
    s = MaxLowPowerProductionSpeed
if s == 0: s = .01
```

工厂时间先按 `1/s` 延长；额外同类工厂再按 `MultipleFactory` 乘到
建造时间上（等价于速度乘 `1/MultipleFactory^(n-1)`）。Tensor Core
已实现该公式，并用 `_tensor_systems_test.py` 验证
`r=.5 -> .5`、`r=.9 -> .8`、两座兵营 -> `1/.8`。

低电力对防御建筑/武器停火的影响仍单独处理：`Powered=`、
`PoweredSpecial=` 和 `TogglePower=` 的逐建筑状态尚未混入生产倍率，
不能把“生产变慢”误写成“所有建筑都停火”。

## 9. 货仓 / 矿值 / 精确电力 / 生产队列（2026-10-19）

### 货仓

`UnitClass::Harvesting@0x73D450` 对货仓调用 `StorageClass` 方法时使用
`lea ecx,[esi+0x33C]`；`GetTotalAmount@0x6C9650` 随后把四个 float
求和。因此 Native 快照现在直接发布：

```text
TechnoClass+0x33C .. +0x348 : float StorageClass[4]
UnitClass+0x6D1              : Unloading
UnitClass+0x6D2              : IsHarvesting
```

四个分量按原对象的存储槽保留，不在这里猜“绿色/蓝色矿”的具体经济
权重。Tensor Core 当前只消费总和 `cargo`；`cargo_types[4]` 保留给后续
多矿种结算。

### 地格矿值

原版状态解析器已有：

```text
TiberiumClass.Value * (CellClass.OverlayData + 1)
```

入口是 `ra2::abi::get_tiberium_value(CellClass&)`；它先通过
`OverlayTypeClass.Tiberium` 与 `TiberiumClass.Image/NumImages` 找到矿种，
再应用 `OverlayData+1` 密度。FastState 的 12 B cell 记录现在直接携带
这个 i32，不需要 Python 自己维护 overlay index → 矿种映射。

### 精确电力

`GetPowerRatio@0x4FCE30` 是只读 HouseClass 访问器，内部结果来自
`power_output/power_drain` 累加器。FastState house padding 发布其
float 结果，并带 `CAP_POWER_RATIO`；Tensor 侧用
`power_ratio_exact` 标记“Native 真值”，观测阶段不再被建筑表重算掩盖。

### 生产队列

`FactoryClass.Production` 是硬编码 54 步的 `StageClass`，
`QueuedObjects[0]` 是当前队首 `TechnoTypeClass*`。FastState factory
padding 发布队首四个类型指针；Tensor 桥把第一个可映射指针写入
`prod_type`，并用 `54 - progress` 得到剩余步数。

真实对局补测（env127，隐藏单实例）已经验证：Harvest mission 10 让
`StorageClass` 总和从 0 增长到 20，引擎自动切到 Mission 7 后 money
增加 500；显式 Return mission 12 也进入返回流程并再次卸载，command
ring 全程 `errors=0`。当前仍未验证多矿车/多精炼厂并发、矿田再生和
不同矿种的价值权重。
