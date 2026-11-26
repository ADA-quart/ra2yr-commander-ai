# 原生 YR ML 特化桥（fast-bridge）

> 起草：2026-10-17；2026-10-19 纠偏：目标不是复刻 OpenRA，而是为 ML 特化引擎提供
> 高保真 Native Oracle。总设计见 `ai/docs/ml-engine.md`。

## 1. 现状与瓶颈（实测）
- 单实例：5.7 步/秒（引擎 63fps、单步 166ms，其中 159ms 是帧等待）——正常。
- 12 路：合计仅 ~7.6 步/秒（每实例 ~0.6 步/秒）——而 12 个 60fps 引擎本身只用 ~1-2 核。
- 结论：**大头在桥**——30Hz × 12 的全量状态 protobuf 序列化 + Python 解析（GIL），外加每步的 WS 命令往返。

## 2. 分阶段

### Phase 0 — 关格子解析（已完成，效果验证中）
- 观测只用对象位置，**不读 map cells**；`ra2yrcpp.json` 增 `"parseMapDataInterval": 1000000`（env0-11 + env127 已配）。
- 原开销：25,647 格 × 60 tick/s × 12 路 ≈ 每秒 1,800 万次格读取。

### Phase 1 — 快速状态快照（DLL→Python，共享内存）——✅ 已完成（2026-10-17 12:27）
- DLL：在 GameLoopBegin 钩子里（与 proto 解析解耦）每 tick 写定长二进制快照 `faststate.bin`（instance dir）：
  - 头：`seq(u32)×2`（seqlock）+ tick + counts
  - houses[≤16]：self_ptr, money, power_out, power_drain, flags(defeated/winner/current_player), country[16]
  - objects[≤4096]：self_ptr, type_ptr, house_ptr, x, y, health, flags,
    dest_x, dest_y, array_index, mission，以及只读相位
    burst_count/currentBurstIndex/reloadTimer/ammo/weaponSlot
  - factories[≤64]：house_ptr, object_ptr, progress
- 写入成本：~4096×32B ≈ 130KB/tick ≈ 8MB/s（memcpy 级）。
- Python：mmap + seqlock 直读；RA2Env 的**帧等待/观测/回合判定**全部改用快照；proto 轮询降到 1-2Hz（只维护类型表等低频信息）。
- 实测：12 路 **7.6 → 9.50 步/秒（+25%）**、avg_len **136 → 176（+30%）**、**回退 28% → 0**；观测对拍 **8/8 采样 maxdiff=0.000**；快照写入 63Hz。
- 残余瓶颈：每步一次的 WS 命令往返（生产/放置/单位指令）→ 交给 Phase 2；「30 步/秒」总目标未达，需 Phase 2 完成后复测。

**终局控制头（P3.6-auto）**：header 从 32B 扩到 64B，新增
`restart_seq / terminal_seq / terminal_kind / terminal_frame / capabilities /
restart_pending / request_seq / request_nonce / request_ack`（第 6-15 个
u32）。DLL 在 defeat/winner 时先写 `terminal_seq`，再由同一游戏线程直接
启动 in-place restart；restart 成功后递增 `restart_seq`，并在新局第一次
解析完成后清除 `restart_pending`。timeout 由 Python 写 `request_seq`，
DLL 在游戏线程消费后走同一套 `restart_seq/restart_pending` 握手。
`capabilities bit0` 表示 DLL 已接管终局换局，`bit1` 表示支持共享内存
restart 请求；Python 不再写旧的 `restart_req` 文件。

原版引擎重复 `StartScenario` 约 7-8 次后会命中 `0x687FB4` 的
HouseClass 指针表崩溃；`RA2Env` 每个进程最多 in-place 6 次，之后主动
整进程回收，属于计划内维护路径而非错误 fallback。

兼容性：64B 头是新 DLL 与 `faststate.py` 的成对协议。回滚到旧 v24 DLL
时必须同时回滚 `faststate.py`（或关闭 `RA2YRCPP_FASTBRIDGE`），不要混用。

### Phase 2 — 命令环（Python→DLL，共享内存）
- 每步一次 WS 往返 → 共享内存请求环（op + args + seq；DLL 在游戏循环消费、回写 result）。
- 先覆盖高频命令：生产、放置、单位指令、事件插入、放置查询；稀有命令仍走 WS。
- 验收：单步总开销 <40ms；12 路合计 ≥50 步/秒。

**Phase 2 小方案（2026-10-17 12:30，已盘点 actions.py）**
命令清单（每步 0-1 条高频 + 每 12 步放置）：
| 动作 | 现有 WS 调用 | 频率 |
|---|---|---|
| BUILD_* | start_production(type) | 按策略 |
| TRAIN_*（含 special） | start_production(type) | 高频（SAFE 集） |
| ATTACK/DEFEND | attack_move(objects[], coords) | 高频 |
| SCOUT/REPAIR/ENTER_TRANSPORT | move(objects[], coords) | 中频 |
| HOLD | stop(objects[]) | 中频 |
| 放置（每 12 步） | select([])+get_place_locations+place_building | 低频 |

落地顺序（便宜→贵）：
1. **P2a**：稳态轮询 10→2Hz（类型注册表只在首帧解析；快照已覆盖观测；mask/开场容忍 ≤500ms 陈旧）——直接砍掉 ~3 核 python 全量解析（GIL 大头）。预期 12 路 9.5→15-20 步/秒。
2. **P2b**：动作命令发后不等（fire-and-forget；结果码原本只用于日志），保留建造/开场的同步语义；如仍不够再上共享内存命令环（先覆盖 start_production / move / attack_move / stop）。
3. **P2c（可选）**：mask/开场/生产判定全搬快照（含 factories），彻底摆脱 proto 轮询。

注意：多线程 python 的 GIL 决定"单进程内"上限≈一个核的解析量；若 P2 后仍不够，终极手段=**多进程采样**（每 env 一个进程，权重每 update 广播，轨迹回主进程做 PPO）——列 Phase 4 候选。

**Phase 2 实测（2026-10-17 13:0x-13:2x）**
- P2a（轮询 10→2Hz）：update1-4 累计 8.0/9.1/9.3/9.3 步/秒（10Hz 段同期 6.1/6.7/6.8；稳态基线 8.3-8.4）。
- P2b（动作命令发后不等，FASTCMD=1）：9.2/9.2 —— **无增益**：命令等待本来就被帧等待掩盖。
- **CPU 归属实测（12 路 fast 运行时）**：gamemd 合计 **3.86 核**（12 个 60fps 引擎，16 核有余量）；python 合计 **1.02 核 = 单进程 GIL 顶死**。
- 结论：单进程内已到 GIL 墙；**Phase 4（多进程采样）= 唯一还能 5-10× 的路**。

**Phase 2c ✅（2026-10-18，共享内存命令环已落地）**
- DLL：`src/fastcmd.hpp` + `hooks_yr.cpp`/`commands_game.cpp`；`ra2fast_<port>` 尾部追加 `32B header + 256×576B slot`（总映射 412768B）。
- 命令：`PRODUCE` / `UNIT_ORDER`（move、attack-move、stop）/
  `UNIT_MISSION`（Harvest/Return）/ `PLACE_BUILDING`；每 tick 最多消费
  64 条，DLL 回写 slot `state/code` 与 ring 计数，WS 保留兜底。
- Python：`faststate.py` 提供 enqueue/stat API；`actions.py` 与 `ra2_env._keep_producing` 在 `FASTCMD=1` 时优先走 ring。
- 构建/离线验证：最终 DLL md5 `b8f88ee9cc372271199f57f7a9528063`；`_fastcmd_abi_test.py` 通过；已铺 env0-127，旧 DLL 备份在 `ai\runs\libra2yrcpp.dll.pre_fastcmd1`。
- **2026-10-19 扩展**：header 第 15 个 word 改为 `map_meta`，对象表后
  新增 4096×32 B 扩展表（4 分量货仓 + Unit 状态），命令环后追加
512×512×12 B 的原生 cell 网格 + 512×512×1 B 的 explored/visibility
位图；总映射变为 **3,951,712 B**。新增
  `WARHEAD_BY_NAME` / `TOTAL_DAMAGE_PROBE` / `POWER_PROBE` 三个只读
  oracle 命令，以及 `UNIT_MISSION`（Harvest/Return）正式动作命令；
  对象行 padding 同时发布 Burst phase 与 reload 字段。house/factory
  padding 分别发布精确 power ratio 和队首生产类型。
- `FB_BASE_SIZE` 现在直接由 `FB_CMD_OFFSET + ring` 推导；若仍用旧公式
  会漏算 4096×32 B 扩展表，DLL 映射少 131,072 B，Python 会直接打不开。
- 同版加入 `RA2YRCPP_FASTLOOP=1` 第一阶段快循环门控：hook `0x55e160`，stage 4 内摘掉墙钟间隔与 `IDirectDrawSurface::GetBltStatus(DDGBS_CANBLT)` 忙等，保留 Draw/Dispatch；不是无渲染，只是可测量的中间档。
- **待真局验证**：单实例隐藏测试（`FASTCMD+FASTLOOP`）→ 12/16 路吞吐对比。没有真局数据前不宣称吞吐提升。

### Phase 4 — 多进程采样（GIL 墙破拆）— 方案
- `ppo_train_multi_mp.py`：主进程持有策略并在 GPU 上做 PPO；N 个 worker 进程（各 K 个 env，env 仍是线程）用**本进程内的策略副本（CPU 推理）**采轨迹；每 update：worker 经 mp.Queue 把 rollout（obs/act/logp/rew/done，packed bytes）发主进程 → 主进程聚合做一次 PPO → `state_dict` bytes 广播回 worker。
- 权重同步：`torch.save/load` BytesIO，每 update 一次（~2-3 分钟），开销可忽略。
- 预期：python 侧可用核数 ×N（2 进程≈2×，3-4 进程可让 12-16 路跑到 ≥30 步/秒；GPU 训练侧远未饱和）。
- 验收：12 路 ≥30 步/秒、30 分钟稳定、训练口径（obs/奖励/动作）不变。

**Phase 4 v1 ✅（2026-10-17 14:0x，`env\ppo_train_multi_mp.py`）**
- 架构落地：主进程 GPU PPO；worker 进程各带 env 组 + CPU 策略副本；轨迹 .pt 文件交换、state_dict 广播。
- 实测（12 路）：单进程基线 9.2 → 2 workers **16.5 步/秒** → 4 workers **23.7 步/秒（持续爬升，2.6×）**。
- 副产品：局均长抬升（254-828），episode 密度提高；换局 13.2s 稳定。
- 已知小噪：worker 的 pyra2yr "Couldn't fetch result" 拆线噪音未过滤（无害，待补 filter）。
- 对比：OpenRA v4 农场约 14-15 步/秒 —— 原生线已反超（同口径 env-steps/s）。

**Phase 4b worker 数扫描（2026-10-17 14:1x）**
- 4 worker ×3 env：稳态 **24.7 步/秒**（update11，仍在微升）。
- 6 worker ×2 env：update7 仅 **18.3 步/秒**（且回退密集、len=1 瞬死、冷启风暴）——**更差**。
- 结论：**4 worker = 甜点**。更多 worker 的同步屏障 + 拖尾实例 + 回退成本吃掉收益；8 worker 不再尝试。
- 正式训练回切 4 worker（`longmp4_`，从 `ppo_mp6_10752.pt` 接续，日志 train_longmp4b.out.log）。

**Phase 4c 异步聚合 A/B（2026-10-17 15:0x）**
- 修复：异步轮次打印参数错位、`--init` 后步数归零（现在默认继承检查点 `steps`，可用 `--base-steps` 覆盖）、慢 worker 落后时排空旧权重队列；首轮冷启动宽限 300s。
- 4 worker ×3 env A/B（各按检查点间隔计算）：旧阻塞聚合稳态 **29.87 步/秒**，异步 **29.35 步/秒**，差异在噪声内；异步在冷启动后的 19 轮均 `4/4`，无 partial/drop。
- 6 worker ×2 env：10 轮累计 **16.8 步/秒**、稳态 **20.3 步/秒**；13 次 `restart_done timeout` 回退、2 次 partial、2 个迟到 rollout。虽然异步避免了无限等最慢 worker，但重置回退成本仍把收益吃掉。
- 当时结论：**正式训练保持 4 worker ×3 env**；后续 4d 扫描把游戏数升到 16。

**Phase 4d worker × game 数扫描（2026-10-17 16:0x）**
- 4 worker ×3 env = 12 games：稳态约 **23.9 步/秒**；3 worker ×4 env = 12 games：约 **22.7**；4 worker ×4 env = 16 games：约 **32-33**；4 worker ×5 env = 20 games：约 **27**。
- 结论：**4 worker ×4 env（16 games）是甜点**；20 games 已过载，worker 数不是主瓶颈，每个 worker 的 env 组大小才是。
- 换局 A/B：`restart_done` 从 15s 放宽到 30s 后，4×3 仍是 5 次回退/8 updates；失败 nonce 在 `poc_result` 完全不出现，说明不是等待时间问题，而是终局后 DLL 不再进 GameLoopBegin 消费请求。计数调优前应先做 P3.6-full（菜单/记分屏轮询 `restart_req`）。

### Phase 3（可选）— 真无渲染 + 换局闸门墙钟化
- **已定位的中间档（2026-10-18）**：`RA2YRCPP_FASTLOOP=1` hook 帧限制器 `0x55e160`，stage 4 内去掉墙钟 deadline 与 `FUN_004a4830` 的 `IDirectDrawSurface::GetBltStatus(DDGBS_CANBLT)` 忙等；保留 Draw/Dispatch，收益待真局测。
- 主表面 `DAT_008a009c`、显示/战术对象 `DAT_00887324`（vtable `0x7f4348`，`+0x5c`=`0x6d2540`）已定位；完整场景 Draw/Flip/Present 入口仍未确认。
- skip-render：继续沿 DSurface vtable/调用链定位场景提交入口后再门控；不能只隐藏窗口就宣称无渲染。
- 换局 skip 窗口改墙钟基准（现 600 帧在 speed0 只剩 ~2s → 秒死+崩溃）→ 复活快进档（单实例已证 3.6×）。

## 3. 风险与回退
- 新路径用 `RA2YRCPP_FASTBRIDGE=1` 开关；出问题一键回 WS 路径。
- 快照与 proto 观测做对照测试（同状态 old/new obs 逐位一致）。
- 每实例独立 `faststate.bin`，多开无共享；DLL 改动集中在 hooks_yr.cpp + 新文件，不动解析器语义。

## 4. 里程碑
- M1：Phase 0+1 → 12 路 ≥30 步/秒，long1 切换新路径。
- M2：+Phase 2 → ≥50 步/秒。
- M3（可选）：Phase 3。

## 5. 复用的既有资产
- `libra2yrcpp.dll` 源码（WSL `~/ra2yrcpp`）+ `build_dll.sh` 一分钟重编。
- serve 模式换局（restart_req/restart_done）、P3.6-lite 战败抢发、P5 观测向量化。
- `_obs_equiv_test.py` 的对拍框架（可扩展为快照对拍）。
