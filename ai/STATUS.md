# hsjj AI 战线 · 现状文档（2026-10-17 建档，最后更新 2026-10-22）

> 本文件是"跨路线"总览；各子项目的详细日志：
> - OpenRA/RV 训练线：`ai/openra/STATE.md`（已到 §7.29）
> - 原版 YR 桥老工程：`ai/`（本文件第 1.1 节；历史细节见 `ai/docs/*.md`）
> - 备胎 vera20k：`/opt/ra2/vera20k`（WSL 内部文件系统）
>
> **当前有效的结论在 §13.11（2026-10-22）**：矿车不可指挥、`ok` ≠ 命令落地、
> 攻击门三轮不动结局；门禁表已升级为 `ai/docs/route-2026.md` rev 5。
> §13.0–13.10 里引用的存活步数（476/754/1025）按 rev5 证据标准**只作历史，
> 不能当门禁证据**。

## 0. 一页结论
- 最终目标（用户拍板，2026-10-15）：**在原版 YR 里和 AI 打**（首要用途 = 局域网陪打），同时跟踪开源重写引擎作备胎。
- 路线分工（重要）：
  | 路线 | 角色 | 是否需要"无头多开" |
  |---|---|---|
| 原版 YR 注入桥（原生引擎） | **产品 / 训练主平台**：12 路多进程采样，隐藏桌面运行 | 支持（已实现） |
| OpenRA/RV | **已停用 / 备胎**（用户指令，2026-10-16） | — |
  | vera20k（备胎） | 未来可能的高保真平台（Rust 重写 gamemd） | 待评估（多人未完成） |
- 老工程当初停摆的原因（用户回忆 + 现场证据）：**原版 gamemd 做不到无窗口多开**，训练规模上不去 → 转 OpenRA。**这个限制不挡"局域网陪打"**（见上表），所以 B 路线对当前目标是可行的。
- **2026-10-17 状态**：原生 YR 农场已跑通 4 worker ×3 env，稳态约 **29.35 步/秒**（OpenRA v4 同口径约 14-15）；异步聚合与 6 worker 对照见 §13.2。

## 1. 资产现状

### 1.1 原版 YR 注入桥（`C:\Projects\hsjj\ai\`，2026-09-17/18 后停摆）
目录：`game_ai1`（完整 CnCNet YR 游戏目录）、`injector`、`probe_dll`、`env`、`brain`、`train`、`instances`、`vendor`、`logs`、`docs`。

- **注入链（已验证可注入）**：Syringe → `Ares.dll` + `Phobos.dll` + `LuaAPI.dll` + ra2yrcpp（`libra2yrcpp.dll`）+ 自写 `ra2probe.dll`；`probe_loaded.txt` 记录了 "probe DLL loaded into process"（pid 级证据）。
- **文件桥（已验证可下指令）**：
  - 读：`ai_state.txt`（~0.5s 心跳：frame/玩家/资金/单位(id,类型,坐标,HP,闲置,攻击中)/建筑/敌人/受击事件）
  - 写：`ai_cmd.txt`（`seq` + 若干 `o=<id>,<action>,<x>,<y>`）
  - `ai_order_test.log` 实测：给 MTNK 下达 `Hunt()`/`MoveTo` 后单位确实移动；`ai_brain.log` 有完整决策回放。
- **战术大脑 v1**：`brain/ai_brain.py`——启发式优先级（防守→侦察→集结→进攻→归位），控制"敌方 AI 阵营"的**部队战术**；经济与生产由游戏内置 AI 负责（当时的 LuaAPI 没有建造/造兵接口）。
- **训练环境（为 PPO 准备的）**：`env/ra2_env.py`（Gymnasium：obs = 9×64×64 网格 + 12 维全局；Discrete(12) 动作；脚本化开场 `OPENING_ORDER`；`build_planner.py` 建造计划）+ `train/train_ppo{,_parallel}.py` + `instances/env0-3`（多实例）+ CnCNet 隧道与 spawner 自动开局（`game_manager.py`：UDP 50000 隧道、`gamemd-spawn-ra2yrcpp.exe -SPAWN`、重写 `spawn.ini`、自动开局/重开/看门狗）。
- **已知限制/卡点**：
  1. 桥只能"指挥部队"，不能"建造/生产"（LuaAPI 能力所限）；
  2. 原版引擎**不能无窗口多开**（多实例训练上不去，perf10-19 是当时的性能记录）；
  3. 当时的上层目标（端到端 RL）因此被搁置。

### 1.2 OpenRA/RV 训练线（`C:\Projects\hsjj\ai\openra\`，现役）
- 16 路无头农场 + MaskablePPO：v3 → v4（从 417792 续训到 800k 的计划）。
- 近期结论：镜像 germany 对 **Cheater 首胜**（c101）；对 Vengeful 仍拉锯；单位池"原版化"补丁（AI 建造表删 798 条 RV 原创单位）；多工厂加速收编；训练地图 arctic-circle → **small-duck**（76×144）。
- 定位调整：**保留为训练平台**（无头多实例是它的独有能力），产品/陪打走原版 YR 桥。

### 1.3 备胎 vera20k（`/opt/ra2/vera20k`，已克隆）
- YuriPlanet/vera20k：Rust 重写 `gamemd.exe`，GPLv3，社区驱动（大部分代码由 AI 代理写，Ghidra 对照原引擎）。
- 现状（README 原文口径）：**中期开发**；单机 skirmish 可玩（基础 AI、建造/采矿/战斗/存档）；**多人、战役、原版 AI 未完成**；需要 Rust 工具链 + GPU（Vulkan/DX12）。
- 结论：**短期不能当联机平台**；作为"未来可能的高保真备胎"跟踪 + 编译评估。

## 2. 下一步计划（按优先级）
1. **B 线冒烟测试**：用 `game_manager.py` 自动 spawn 开一局，验证 `ai_state.txt → ai_brain.py → ai_cmd.txt` 全链路还活着（目标：当天跑通）。
2. **大脑 v2**（把用户抱怨清单逐条变成规则）：
   - 建造顺序：实验室优先（原版 MCV 前置=战车工厂+修理厂，已按原版补回）；
   - 进攻协同：集结后多路推进，不排"一字长蛇"；
   - 防御：按威胁配置高级防御（不只哨戒炮）；
   - 选址：核电站/关键建筑不摆最前线；
   - 中立资源：先拆铁丝网清障 → 工程师占领油井。
3. **局域网陪打形态**：朋友开原版 YR（CnCNet/局域网）→ 我们的 AI 以一个席位加入（一台机器 1 个实例即可；窗口化可接受）。
4. **桥升级（中期，可选）**：走 ra2yrcpp/Ares/Phobos 路线补"建造/生产"接口，让 AI 能自管经济 → 才能在这条线上接我们的 RL 训练成果。
5. **备胎跟踪**：WSL 装 Rust → `cargo build --release` 跑通 vera20k；关注其多人/原版 AI 进度。

## 3. 教训与约定（近期新增）
- **WSL 文件系统**：重活（git clone/编译/大文件读写）一律放 WSL 内部（实测：同一仓库 checkout，/mnt/c 约 4.5 分钟 vs WSL 内 ~30 秒）。
- **事实核查**：涉及"原版 vs mod"的结论必须联网核实——例如 EA 并未开源 RA2/YR 源码（2025 年开源的是 TD/RA1/Renegade/Generals）。
- **别忘历史资产**：本项目在 `ai/` 下有前序工作（YR 桥），任何"从零开始"的判断前先翻一遍目录。
- 监控纪律、防死循环等见 `C:\Projects\hsjj\AGENTS.md`。

## 4. B 路线冒烟测试结果（2026-10-15 深夜）：**通过 ✅**
全链路实测跑通：`spawner 开局 → LuaAPI 注入 → ai_bridge 写状态 → ai_brain 决策 → 指令执行`。
- 证据：`ai_status.txt` = `seq=1792077405 ok=4 fail=0`；被派去防守的 4 个单位 8 秒内从 (28,156) 移动到 (37,166)；
  `ai_state.txt` 帧号持续推进（3480→5610+，约 60fps）。
- **正确启动配方**（关键）：
  1. `gamemd-spawn-ra2yrcpp.exe -SPAWN -CD -LOG`（ra2yrcpp 已内置在补丁 exe 里；`-CD` 必须）；
  2. **启动后 ~1 秒内**用 `injector\inject.exe --name gamemd-spawn-ra2yrcpp.exe LuaAPI.dll` 注入（重试直到成功）；
  3. `scripts\active_mods.txt` 需含 `ai_bridge`（当前含 `ai_probe` + `ai_bridge`）；
  4. 启动 `brain/ai_brain.py --gamedir game_ai1`。
- 两个坑（已处理）：
  - **Syringe.exe 被 Windows Defender 拦截**（注入器特征）→ 改用自研 `inject.exe`；
  - **中途注入（游戏已在局中）会在约 1 分钟后卡死**（无崩溃日志、帧冻结）→ 必须"开局即注入"；
  - 旧 `ai_cmd.txt` 的 seq=101 会被桥记为 lastSeq，导致新大脑的小序号（1,2,3…）全被丢弃 → `ai_brain.py` 的 seq 起点已改为时间戳（并建议启动前清空 ai_cmd/ai_status）。
- 一键脚本：`ai/start_bridge_game.ps1`（关闭旧进程 → 重启隧道 → 可选 `-RegenSpawn` 重生成 spawn.ini+随机 Seed → 开局 → 注入 → 等状态 → 起大脑 + 玩家位机器人 `attach_player_bot.py`）。
  - **编码坑**：此脚本必须保持**纯 ASCII**（或 UTF-8 带 BOM）。`powershell -File`（5.1）按 GBK 读无 BOM 的 UTF-8 中文注释会把相邻语句吞掉（变量全变 null、注入假失败）。
- 2026-10-15 深夜已用它重启新局（seed=90779）：注入 OK / ai_state 刷新 / 大脑 + 玩家位机器人同时在线。
- 2026-10-15 深夜续（演示局两连被秒的两个真因，已修复并固化进脚本）：
  - **速度**：`RA2MD.INI` 的 `GameSpeed=0`（游戏内 Options 滑条写入）会**覆盖** spawn.ini 的设定 → 整局 ~6 倍速快进（AI 1 分钟推平全图）。脚本现在每次启动都把 RA2MD.INI 钉回 `GameSpeed=1`。
  - **AI 难度索引对电脑是对调的**：`AIDifficulty=0`（原以为"最简单"）实测是最凶档（4 个虚拟矿厂 + TeamDelays 2000 → 开局 ~5 万资金、85 秒 29 兵）；`AIDifficulty=2` = 温和档（AI 老实花钱：2 分钟余额只剩 3 块、10 单位/10 建筑）。
  - 玩家位机器人升级：`env/play_bot.py`（attach 模式，不重启游戏：MCV→电→矿→兵营→重工→碉堡→雷达，出坦克/步兵，守家+反推），已替换脚本里的 `attach_player_bot.py`。
    - 科技树 v2：……碉堡×2 → **雷达 → 实验室**（实验室前置含雷达，顺序错会被游戏静默拒绝）→ 爱国者×2 → 二矿 → 矿石精炼器 → 超时空/天气控制器 + 采矿车×3；实验室后优先出幻影/棱镜坦克；≥10 兵才推进（避免送人头）。
  - **坑（实测 3 次）**：局中强杀并重启 play_bot 会卡死——TCP 已连上但收不到 state（ra2yrcpp ws 半连接）；且有一次卡死后整局冻结。改 play_bot 代码 = 用一键脚本重开整局，不要在局中换机器人。
- 下一步：大脑 v2（实验室优先/协同进攻/防御升级/选址/清障占油井）→ 局域网陪打形态（朋友原版 YR 联机 + AI 席位）。

## 5. AI 逆向红警路线调研（2026-10-16 凌晨）
触发：用户提议"用 AI 逆向替代 OpenRA 训 RL 再搬回"。**结论：路线成立但今天不可用；现有 ra2yrcpp 就是"已完工的那部分逆向成果"，主线不变。**
- 现状事实（已联网核实）：
  - [RA2YR_ReSource](https://github.com/Ritanlisa/RA2YR_ReSource)：把 gamemd.exe（19,059 函数/1,120 类）重建成 CMake+C++20 工程，带 Syringe 影子执行验证框架（hook 进原版逐函数比对）、IDA 70% 函数命名、LLM 辅助类型推断；**但发布版本是半成品**。
  - [vera20k](https://github.com/YuriPlanet/vera20k)：Rust 重写引擎，中期开发。
  - 行业案例：[MW2 用 500B tokens/17 agents/3 个月重建源码，83% 函数逐字节一致](https://www.tomshardware.com/tech-industry/artificial-intelligence/dev-used-ai-agents-and-more-than-500-billion-tokens-to-rebuild-call-of-duty-modern-warfare-2s-source-code-83-percent-of-the-2009-shooters-functions-now-match-the-original-byte-for-byte)。
- 本地实测（clone 于 `ai\vendor\RA2YR_ReSource`）：CMake 配置一次过（VS2022 BuildTools，MSVC 14.44）；门禁需 clang-python + 活 IDA Pro MCP（本地在 CMakeLists 注释掉 add_dependencies 绕过）；**全量编译 2567 条错误**（surface.hpp 693、各核心类各 ~100、`src/_gap2` 是未翻译的 IDA 伪代码）。作者工具链自带 "baseline 过滤（只显示改动代码的错）"——说明基线本身就编译不过。
- 可选分支：① 用 agentic-RE 工具（Kong/LLM4Decompile 类）定点逆"内置 AI 决策函数"做行为修正；② 给 RA2YR_ReSource 贡献（surface.hpp 单点集中 693 错）。

## 6. 目标合理性判定：逆向 → GPU 训练（2026-10-16 定稿）
**结论：不能把"让游戏跑在 GPU 上"当总目标；正确的是"原版引擎跑 CPU 农场 + GPU 训策略"，分三层执行（L1/L2 立即做，L3 字面版砍掉）。本机 CPU 弱是公认约束，一切设计围绕省 CPU。**

### 硬件账（一切约束的根源）
- CPU：Xeon E5-2682 v4，16C/32T @2.5GHz（2016 架构）——**单核弱 = 全线瓶颈**：Ghidra 冷导入 ≈7 分钟/次、MSVC 编译慢、每局游戏吃 0.5~1 核（实测）。
- GPU：Tesla V100 16GB —— 训练侧充裕，**永远不是瓶颈**；瓶颈永远在"环境步数/秒"（CPU 侧）。
- 64GB 内存 / C 盘余 ~150GB：支撑 8-12 实例。

### 三层目标判定
| 层级 | 目标 | 判定 | 依据 |
|---|---|---|---|
| L1 | 原版引擎多开农场（8-12 实例 × GameSpeed0 ≈400 帧/s × 每 5-8 帧一决策）≈ **400-800 步/s**，V100 训 PPO | ✅ 主推，现在做 | 旧件全在（make_instances/ra2_env/独立端口）；10-20M 步/轮 ≈ 数小时；RL 目标定为**战术级**（小图/微操/建造序），不定"通用大师"级 |
| L2 | 用 REA 逆向给引擎松绑：无渲染/隐藏窗口/解除帧上限 → 目标 **2k-5k 步/s** | ✅ 增益项，排期做 | REA+Ghidra+**25,295 个命名符号**已就位（与本地 gamemd.exe 逐字节对齐验证通过）；定点函数伪代码已能产出；Codex 重启后走 MCP 会话，查询从 7 分钟→秒级 |
| L3 | 字面"游戏在 GPU 上跑" = 全游戏复刻成 GPU 向量化模拟器 | ❌ 整机不做；仅"微操沙盘子集"留作远期备选 | 全规则/寻路/迷雾/百余兵种复刻 = 超大工程量；等 vera20k / RA2YR_ReSource 成熟更划算 |

### 红线（写进所有后续设计）
1. 一切设计围绕省 CPU：帧跳过（5-8）、观测裁剪、无渲染补丁、轻量 wrapper、每实例独立 tunnel/端口/GameID。
2. 逆向只做"定点手术"（一次一个函数/机制），**不做全量重建**——本机 CPU 扛不起大编译（已实测 RA2YR_ReSource 全量 2567 条错误 + 门禁依赖 IDA）。
3. 实例数先不定死：**先做 2 实例 POC 实测**（每实例 CPU、步速、窗口干扰）再锁最终规模。

### 下一步（按顺序）
1. 2 实例多开 POC（实测吞吐与 CPU 账）→ 锁实例数。【进行中：见 §8——被"单实例守卫"和"17 秒结算"两坑挡住，转入 REA 手术】
2. `ra2_env.py` 现代化：观测裁剪 + 帧跳过 + 可选"隐藏桌面"启动。
3. 第一个 RE 手术二选一：a) 无渲染/后台运行补丁；b) AI 选址行为修正（`HouseClass::FindAutoBuildLocation` @0x5082c0 伪代码已在手）。
4. 战术级训练实验设计（观测=本地格+单位表；动作用现成 pyra2yr 指令；PPO 基线）。

### REA 工件索引
- 伪代码：`ai\logs\rea_func_*.json`（FindAutoBuildLocation 已完成；AIBuildBase 进行中）
- 符号表：`ai\vendor\RA2YR_ReSource\signals.json`（25,295 符号；对齐校验：字符串地址逐字节命中）
- 工具：Ghidra `ai\vendor\ghidra_12.1.4_PUBLIC`；REA 已注册进 `~\.codex\config.toml`（含 GHIDRA_INSTALL_DIR 与 30 分钟启动超时）

## 8. 2 实例多开 POC 结果（2026-10-16 凌晨）
### 8.0 复核 + 手术结论（2026-10-16 深夜，全部完成 ✅）
- **问题①（第二实例秒退）= 已根治**。根因：gamemd 的 AppMutex 检查——`CreateMutexA(0,0,"29e3bb2a-2f36-11d3-a72c-0090272fa661")` → `GetLastError()==183` (ERROR_ALREADY_EXISTS) → 打印 "TibSun is already running...Bail!" → `exit(0)`（TibSun=引擎旧代号）。
  **手术补丁**：文件偏移 `0x2bbe75`：`75 5F` → `EB 5F`（jne → jmp，永不 bail）。**原件备份**：`game_ai1\gamemd-spawn-ra2yrcpp.exe.orig-bak`。已验证：双实例同时存活并各自开局。
- **问题②（~17 秒进结算屏）= 不是 bug**。根因：玩家位 AFK（MCV 不展开、8 个初始单位不控），被 AI 一波全灭（对比分数屏：player 损失 10 / 摧毁 1），对局自然终结。无对手沙盒（AIPlayers=0 + ShortGame=False）可无限运行。
- **实测吞吐（本机 E5-2682v4，speed0 = RA2MD.INI 0）**：双实例并跑——**env0 652.5 fps / env1 659.1 fps（20 秒采样），各仅占 ~1.07 核**。
  单实例 ≈ 650 引擎帧/秒 ≈ **11× 正常速**；按 12 核预算外推 ≈ 11 实例 ≈ 7,000 帧/秒 ≈ **700-1,400 决策/秒**（5-10 帧一决策）。
- 工具链：`env/make_instances.py`（多开配置）、`env/farm_probe.py`（ws 吞吐探针）、`ai/screenshot_each.ps1`（多实例截图）。
- 下一步：② `ra2_env.py` 现代化（观测裁剪 + 帧跳过 + 部署 MCV 起手）→ ③ PPO 训练实验 → ④ 隐藏桌面/无头化。

## 10. ra2_env 现代化（2026-10-16 深夜，第二阶段 smoke 完成）
- **已完成改造**：
  - `frame_skip` 模式：以引擎帧为准推进（默认 10 帧/决策，替代旧 0.5s 墙钟）；帧跳时温和轮询（20ms，避免 2ms 忙等拖垮引擎）。
  - 每实例自管：`game_dir` + 专属 ws 端口 + `[Tunnel]` 端口 + `auto_launch`（自动拉起该实例的对局）+ 自动展开 MCV（脚本化开局第一步）。
  - 掩码缓存（每 4 步重算一次）；`find_type` 记忆化。
  - **修复**：`kill_by_dir` 改用 psutil（wmic 在新 Windows 已移除 → 之前 env.close() 杀不掉游戏进程，游戏残留）。
- **Smoke 实测**（单实例 env0，240 步随机军事动作；`env/farm_rollout.py`）：
  - 全链路 OK：reset(51s 含自动开局) → "MCV deployed -> con-yard" → 步进 → close（进程清理干净）。
  - **当前 ~3.6 步/秒·实例**——瓶颈不在 mask（已缓存），而是**每步多次 ws 往返（脚本开局/放建筑/指令）把引擎从 ~650 fps 拖到 50-80 fps**（steps/s ≈ sim_fps/10）。
- **优化第一轮（已完成 ✅）**：
  - 真凶之一：`_observe()` 里**又算了两遍未缓存的 mask**（2×63ms/步）→ 改为复用步内缓存；开局推进每 4 步、生产每 8 步、放置每 12 步节流；重复的移动类指令（ATTACK/DEFEND/SCOUT/HOLD，8 步内同动作）跳过重发；失败的开局目标 5 次后退避（修掉了"wall queued(code=1)"每步刷屏）。
  - 效果（300 步 smoke）：**mask 63ms → 0ms**、action 16ms → 2ms、**步速 3.6 → 7.1 步/秒**；开局恢复正常（规划器按科技树推进，可见 "defense-2 queued(code=0)"）。
- **优化第二轮（已完成 ✅）**：
  - 移动类指令冷却 `move_cooldown=4`（8 步内同动作跳过 → 升级为任何移动指令 4 步内不重发）；`poll_frequency` 参数化（状态轮询 Hz = 决策率上限，每次轮询 = 一次全量状态序列化）。
  - **澄清一个乌龙**：上一轮报的"引擎掉到 40-90 fps"是报表公式的累计平均 bug——修正后实测 **引擎稳定 ~600-670 fps**（负载下几乎不掉），并非引擎变慢。
  - 决策率实测（400 步，RA2Env 单实例）：poll=10 → ~7 步/秒；poll=20 → ~11 步/秒；**poll=30 → ~16-18 步/秒**（python 单步 46ms；掩码 0ms / 动作 2ms）。
- **结论（农场容量，修正版）**：单实例 ≈ 600 fps 引擎 + 16-18 决策/秒；按 10-12 实例×16 决策/秒 ≈ **160-220 决策/秒**（且每实例只要 ~1.1 核）。→ ③ 下一步：PPO 训练实验（先单实例打通训练循环，再上多实例农场）。

## 11. PPO 训练实验 + 游戏崩溃逆向（2026-10-16 凌晨）
### 11.1 训练闭环
- `env/ppo_train.py`（自研最小 PPO：CNN+MLP / GAE / 动作掩码 / 断线重启）已跑通完整闭环：采集 → GAE → 更新 → 日志（实测 8.7 步/秒·单实例，pi/v/ent 正常输出）。
- env 重启逻辑修复：开局无 50s 盲等（ws 随进程起来，客户端重试 ~15s 内上身 → MCV 秒级展开）；respawn 后强制重建连接（旧客户端看不到新进程）；附着到已结束对局时自动重开。
- 崩因规避（临时）：训练用安全动作子集（0/5/6/7/8/9/10），restart 时金币续局。

### 11.2 崩溃逆向（三刀定案：两错一对）
- **崩溃 #1（真因）**：`EXCEPTION_ACCESS_VIOLATION @0x477A38`（`DynamicVectorClass::Copy+0x58`，读 0x6），调用方 `HouseClass::CanBuild+0x106`。CanBuild 拷贝某"类型对象的覆盖表向量"(type+0x638) 时，其 Items 指针已是垃圾值 6（引擎内存被写坏）。
- **第一刀（错误，已回滚）**：NOP `jne 0x4F7951` 强制走"无覆盖"路径 → 建造列表全空（用户发现）。
- **第二刀（错误，已回滚）**：`0x477A25` 原位加 `test ch,ch` 守卫 —— **`ch` 是指针第二字节，合法指针 1/256 命中该位模式被误判为垃圾 → 清空向量 → 解析器随后读 NULL+count≠0 → 全游戏 7 秒秒崩**（03:12-03:18 期间的连环崩全是这一刀的锅；教训：补丁条件必须对"任意合法值"零误判）。
- **第三刀（正确，现行）**：**code cave 守卫**。入口 `0x477A25` 改 `jmp 0x7DF781`（洞穴为 .text 内 48B 的 0xCC 余量），洞穴内逻辑：
  `items==0 || items<0x10000 → 置空表(count/items/flag=0)`；否则原样执行原 path（`xor eax,eax; [esi+0xD]=1; jmp loop`）。
  **验收（全过）**：裸挂 70s 零崩（1.1 核在跑）→ 512 步训练 + PPO 更新零崩 → 截图核验**建造侧栏完好**、基地正常发育（发电厂→精炼厂→兵营→重工→空指部→维修厂，矿车采矿中）。
- **崩溃 #2（DLL，真因未再犯）**：`0x6EF36DDE` = `libra2yrcpp.dll`（基址 0x6EF20000）解析器 `mov ebp,[edi]` 读 NULL——该现象全部出现在第二刀的毒补丁期间，随回滚消失；保留为"同类守护候选"（若复发再手术）。
- 备份链：`.orig-bak`（纯原件）→ `.bak2-precanbuild`（+AppMutex）→ `.bak3-preguard2`（+回滚态）。
- 待办：①找"谁把类型向量字段写坏"（决定长期稳定性）；②把训练局从沙盒切回真对手（AI=1）并处理换局成本；③按序回到 ③ 训练实验规模化。

## 9. GPU 张量沙盘 spike（2026-10-16 凌晨，已跑通）
- 产物：`ai\gpu_sim\micro_rts.py`（批量微战斗环境，torch/CUDA）+ `bench.py`（基准 + 可视化）。
- 数值来源：原版 rulesmd.ini（三份独立副本交叉校验完全一致）：MTNK 300HP/速7/伤害65/ROF60/射程5；HTNK 400/6/90/65/5.75；E1 125/4/15/20/4；E2 125/4/15/25/4。
  v0 近似（写在文件头）：1 tick = 1 逻辑帧 @15Hz；速度 ×0.0125 cells/tick；伤害确定性；粗略 verses 表。
- **基准（Tesla V100）**：4096 并行环境 × 600 步 = 2.83s → **869,840 env-steps/s**、6.09M unit-ticks/s；98% 对局 ~620 tick 内分出胜负；
  成本对等配对（4×Grizzly 2800 vs 3×Rhino 2700，2048 局）：Grizzly 侧胜 1536 / Rhino 511 / 1 未决。
- 对比：原版引擎农场（估算 8-12 实例 × 50-80 决策/s ≈ 400-800 步/s）——张量沙盘快 ~1000×，但保真度只覆盖"微战斗"子集（训练场定位，不替代原版）。
- 可视化：`ai\gpu_sim\demo_battle.png`（Grizzly×4 vs Rhino×3 六帧战斗过程）。
- 下一步：① 暴露 per-unit 动作接口（移动向量 + 目标选择）→ 可训策略；② 接 PPO 训一个"微操策略"demo；③ 从 rulesmd 提取真实 warhead Verses 替换近似表；④ 设计与原版 ra2yrcpp 宏指令的 sim2real 对接（策略产物 → 原版执行）。

## 7. OpenRA 线停用（2026-10-16，用户指令）
- 指令：**不再使用 OpenRA**——训练、陪打、一切以原版 YR 线为准（§6 L1/L2）。
- 执行（已完成）：WSL 内 8 个 OpenRA 引擎（端口 11000-11007）全部终止（`wsl -u root pkill -9`；WSL 内存实测 2365MB → 996MB）；`RV_Train_Guard` 计划任务确认 **Disabled**；systemd/crontab 无自拉起项；Windows 侧无 OpenRA/probe 残留进程。
- 处置：OpenRA 代码与数据**冻结保留**（`ai\openra\` 不删，仅存档，见其 STATE.md 顶部横幅）；如需彻底清理磁盘后续单独确认。
- 影响：RV 训练线（模型/日志/农场/监控约定）停止更新；RL 路线按 §6 推进（原版农场 + GPU 策略训练）。

## 12. 崩溃 #1 结案：生产路径喂了"墙" + 三处修复（2026-10-16 04:00，已实机验证）
- 真因（并非内存被写坏）：训练栈在生产路径把"墙类对象"喂给了 `HouseClass::CanBuild`。
  - `ra2_env.py OPENING_ORDER` 里有 `("wall", r"\bWall\b", 4)` → `find_type` 命中 "Allied Wall"(GAWALL)。
  - CanBuild 只对 TechnoType 有效；墙对象小得多，+0x654 读取越界到相邻堆对象（此前读到的那段 1.875/0.2 浮点数据=邻居对象内容）→ 按垃圾容量分配 4GB 失败 → 按垃圾 count 遍历 NULL → 崩 0x4F78C8。
  - 为何换局后 19 秒必崩：`find_type` 的类型指针缓存在换局后不失效（StateManager 存活跨进程），旧局指针在新局堆里恰好落在 GAWALL 对象上。
- 修复 1（客户端）：`ra2_types.find_type/find_all_types` 只收四类 TechnoType（Building/Unit/Infantry/Aircraft）；帧号回退即清 `_find_type_cache`（缓存"换代"失效）。
- 修复 2（客户端）：删除 OPENING_ORDER 的 wall 目标（墙需要专用 overlay 放置路径，TODO）。
- 修复 3（引擎 knife-4，备份 `bak4-preallocfix`）：`DynamicVectorClass::Copy` 分配失败 → +8/+0x10/+0x14 清零并按空表返回（0x477A23 je→stub→cave @0x7DF7AB；knife-3 空表路径同步改走 cave4）。5 个实例 exe（game_ai1 + env0-3，硬链接）已全部核验。
- 验证：1024 步真对手连跑 3 局（跨 3 次换局重启）零崩溃，6.6 步/s，ret_mean=-4.56。
- 备注：ra2yrcpp.log 的 `unknown TypeClass: 18/5/49...` 是解析器对非 Techno 类型的正常日志噪音；`invalid cell` 为偶发坐标类命令拒绝（非致命，待查）。
- ppo_train.py 现在每次 update 存 checkpoint 到 `ai\runs\native_ppo\ppo_<steps>.pt`。

## 13. 原生农场优化 · 执行顺序（2026-10-17，用户拍板"整理成文档、按顺序执行"）

> 本节点是"当前唯一作战计划"。每完成一项：更新本节执行记录 + 把 ra2-16 监控自动化指向下一项。

### 13.0 现状快照（2026-10-17 凌晨）
- **进程内换局已打通**（v15/v16，dll 在 env127 测试台）：根因=parse_map 旧格子指针缓存（已修）；换局后 **~25s（frame 1561）** 恢复完整观测（map+25647 格），连续 8000+ 帧、63fps、零崩溃。旧卡点 frame≈4500 不复存在。
- 静音：RA2MD.INI [Audio] 全 0（game_ai1+128 实例共享硬链接，一次生效；备份 `ai\runs\RA2MD.INI.orig`）。
- 构建链：WSL `~/ra2yrcpp` → `bash ~/build_dll.sh` → cp 到 `instances\env127\libra2yrcpp.dll`（只动测试台，农场不受影响）。
- 农场停机中；bench 旧口径（整进程重启时代）：12=7.6 / 16=3.7 / 24=1.6 步/秒。
- **难度语义坑（待实锤）**：本机实测（2026-10-15 演示局）：`[Settings] AIDifficulty=0`=最凶、`2`=温和（对电脑与 UI 命名"对调"）；训练文件当前 `AIDifficulty=2` + `[HouseHandicaps] Multi2=0`。P6 前做一次对照实验定死。

### 13.1 执行顺序（严格按序，完成一个再进下一个）

**P1 压缩换局黑窗（phase-skip 实验）**——✅ 完成（见 13.2）
- 内容：`g_poc_phase_skip` 1500 → 900 → 600（单实例隐藏测试，`RA2YRCPP_POC_SAVELOAD='start'`）。
- 验收：换局后完整观测恢复 ≤15s（900）/ ≤12s（600）且全程零崩溃零冻结；取最低稳定值。
- 回滚：崩溃/冻结 → 回上一稳定值并记录。

**P2 换局接入训练循环**——✅ 完成（单实例验收；见 13.2）
- ① dll：把"frame 1200 自动触发"改为外部触发（先文件哨兵：训练侧放 `restart_req` → dll 换局 → 落 `restart_done`；后续升级 commands_yr 正式命令）。
- ② 训练侧 API：`restart_in_place()`（触发 → 等 `restart_done`/观测恢复 → 返回新局初始状态）。
- ③ `ppo_train_multi.py`：episode 重启优先走换局，整进程重启作兜底；episode 统计（胜负/长度）在换局下对账。
- ④ 验证"换局时覆盖 spawnmap.ini 可换图"（1 次实验，为 P6 铺路）。
- 验收：单实例连续 ≥3 次换局训练；12 路 ≥1 小时无人工干预。

**P3 换局口径吞吐重测**——✅ 完成（见 13.2；甜点区 12-16 路）
- 前置① ✅：dll 日志门控 + 相对路径（v22，md5 `b3fb0ef1`）→ 已部署 env0-31；普通农场模式零 poc 日志。
- 前置② ✅：12 路 60 分钟泡机通过（零卡死、零 Traceback；换局 14.3s × 111 次）。

**P3.5 回退风暴修复**——✅ 收口：超时收紧 + 错误明细 + 陈旧请求回放修复；rate 7.61、回放清零；残余 ~30% 回退转 P3.6（RE）。

**P4 日志/IO 降噪**——✅ 完成（v23：unknown TypeClass 每进程封顶 20 条；实测 ~20KB/10min，验收线超出 ~40×）

**P5 观测/动作侧优化**——✅ 完成（见 13.2；+~5% 步速，对拍逐位一致）

**P6 地图/阵营/难度课程化**——✅ 全部完成（①难度实锤 ②参数化 ③换图轮换实测，见 13.2）
- 现成地图池：`game_ai1\Maps\*.map`（572 张）+ pyra2yr data 的 arctic_circle/dry_heat；阵营键=`Side=`（玩家）/`[HouseCountries] MultiN`（AI），0-8=美/韩/法/德/英/利/伊/古/俄。

### 13.2 执行记录
**P1 ✅ 完成（2026-10-17 凌晨，单实例隐藏测试 ×4，每轮 150s 窗口、全程 8000+ 帧）**

| phase-skip | 完整观测恢复点 | ≈耗时（帧÷62fps） | 结果 |
|---|---|---|---|
| 1500 | frame 1561 | 25.2s | ✅（历史基线） |
| 900 | frame 961 | 15.5s | ✅ 零崩溃零冻结 |
| 600 | frame 661 | 10.7s | ✅ 零崩溃零冻结 ← **定版** |
| 300 | frame 361 | 5.8s | ✅ 零崩溃零冻结（留档，作下限对照） |

- 定版 = **600**：比 1500 每局省 ~14.5s；对最低通过值 300 保留 2× 余量（无人值守优先），P3/P4 视稳定性再考虑下压。
- 证据：`env127\poc_result_v16/17/18/19.txt`；`EXCEPT_CNCNET.TXT` 全程零新增；每轮 63fps、houses=5、DONE code=0。
- 换局总成本的固定项：launch 调用 ~2.7s（900/600/300 三轮一致），不计入 skip。
- 定版 dll：md5 `aeb89b30…`（env127 已部署，WSL `~/ra2yrcpp` 源码同步为 600）。

**P2 ✅ 完成（2026-10-17 凌晨，单实例验收）**
- 机制：dll serve 模式（patch21）——轮询 `restart_req` → 换局序列 → 追加 `restart_done`（nonce+耗时）；训练侧 `game_manager.restart_in_place_async` + `RA2Env.reset_inplace()` + `ppo_train_multi --inplace`（失败自动回退整进程重启）。
- 专项测试：env127 3 连换局（每次恢复 14.0s）+ **换图实验 ✅**：重启前把 `spawnmap.ini` 换成 dry_heat → 新局 bounds 237→121、cells 25647→7378，**进程内换局可热换地图**（P6 铺路完成）。
- 训练验收：单实例 PPO 10×128 步 = **4 局连续 inplace 换局**（每局 300 步 timeout → 换局 14.0s → 无缝续训），零崩溃零回退，正常跑完。
- 成本对比：换局 14.0s（含 launch 2.7s） vs 整进程重启 60-90s → 每局省 ~50-75s。
- 当前 dll：serve 版 md5 `6d60ada4…`（仅 env127）；EXCEPT 全程零新增；测试脚本 `ai\env\_ycpp_serve_test.py`。
- 遗留→P3 前置：① dll 日志门控+相对路径后部署 env0-15；② 12 路 ≥1h 换局泡机。

**P3 前置① ✅（2026-10-17 凌晨）**：dll v22（md5 `b3fb0ef1`）——诊断日志统一 `poc_mode>0` 门控（普通农场零写入）+ 5 处日志路径改相对（每实例写自己目录）；serve 冒烟 3 连换局 14.0s + 换图 237→121 全绿；**已部署 env0-31（32 实例）**。
- 剩余：前置② 12 路 ≥1h 换局泡机 + 12/16/24/32 吞吐扫描。

**P3 ✅ 完成（2026-10-17 02:27-04:39）**

| 路数 | rate(步/秒) | 局数 | 均长 | 换局 ok | 回退 | 卡死 |
|---|---|---|---|---|---|---|
| 12 | **6.64** | 37 | 130 | 29 | 8 | 0 |
| 16 | 5.20 | 41 | 92 | 18 | 23 | 0 |
| 24 | 1.90 | 53 | 26 | 17 | 34 | 3 |
| 32 | 1.31 | 44 | 22 | 9 | 33 | 13 |

- **12 路 60 分钟泡机 ✅**：rate 5.92、155 局、换局 111 次 ok（14.3s/次）、回退 43（28%）、零 Traceback、零卡死 → 「12 路 ≥1h 无人值守」通过。
- 结论：①甜点区 **12-16 路**（16 核超配天花板；24/32 塌缩=加载风暴饿死后半波+超配减速+短命局风暴，与旧时代同形）②换局机制 14.3s/次稳定、非瓶颈 ③**回退风暴**（战败→记分屏 done 超时）为头号可修项：12 路 22% / 泡机 28% / 16 路 56%。
- 数据：`bench_inplace_result_{12,16,24,32}.json`、`bench_inplace_soak.json`、`bench_inplace_ladder.json`。

**P3.5 fix1 结果（05:02-05:18）**：rate 6.64→**7.16 步/秒**、avg_len 140、回退 10/36（28%，未降）；拿到确切错因：`restart_done timeout (dll missed the request)` = 请求未被消费。
- **关键发现（fix2 已修）**：未被消费的 `restart_req` 会被下一个游戏进程（fallback 重启出来的新进程）**回放**成一次多余换局（证据：poc_result 中 nonce→消费间隔达 62-80s）。修复：放弃时删 request（game_manager）+ 游戏启动时清残留（ra2_env）。
- **P3.5 fix2 结果（05:33-05:49）**：rate **7.61 步/秒**（6.64→7.16→7.61 三连涨，含策略自然进步）、avg_len 145、回退 11/37（30%，主因未变=请求落在记分屏期间不被消费）；**回放已消**：全部 nonce→消费间隔 2.0-3.0s（此前 62-80s）。
- 残余 ~30% 回退 = **P3.6（RE）**：在菜单/记分屏层加一个轮询点，让战败后也能即时应答换局（预计消掉大部分回退）；可选小项：训练侧"集末检测停顿→快速回退"省 15s/次。

**P4 ✅ 完成（2026-10-17 06:57）**：dll v23（md5 `dc3a8660`，已部署 env0-31 + env127）——`unknown TypeClass` 每进程封顶 20 条。
- 实测（env127 单实例 12 分钟、7 局含 6 次换局）：ra2yrcpp.log = **24.7KB / 152 行**（flood=20）vs 修复前 ~2.88MB/15min（≈2.4MB/10min）→ **~100× 降幅**，验收线 <1MB/10min 超出 ~40×。
- 机制备注：日志无轮转（每进程启动清空），降噪后无需轮转调大。
- 残余小噪：`async command: invalid type class <ptr>`（~0.2/s，命令侧过期类型指针，非致命）→ 记入后续待办（与 §12「invalid cell」同类）。

**P5 ✅ 完成（2026-10-17 07:2x）**：观测/动作侧小优化（`env/observation.py` + `env/ra2_env.py`）。
- 改动：网格绘制向量化（`np.trunc` + `np.add.at` / `np.maximum.at` 取代逐点循环）、通道 6/7 复用已画网格、帧等待轮询 20→10ms；未动训练口径与 mask 逻辑。
- 等价性：400 组随机对拍与旧实现**逐位一致**（`ai\runs\_obs_equiv_test.py`）。
- A/B（farm_rollout 150 步同口径）：稳定窗 **5.1-5.6 → 5.4-5.7 步/秒（+~5%）**，单步 `total` **176→166ms**；训练冒烟（3 updates + 一次换局 14.0s）正常。
- 结论：GameSpeed=1 + frame_skip=10 下单实例理论顶 ~6.3 步/秒，现达 ~90%；余下开销 ~7ms/步，再提速需动训练口径（本阶段不动）。
- 下一步 P6：地图/阵营/难度课程化（先做难度语义实锤实验，再做参数化与轮换）。

**P6① ✅ 难度语义实锤（2026-10-17 07:31-07:48，同图同条件对照）**
- `[HouseHandicaps] Multi2=0`（现役训练值）：AI 房**开局资金 100000**；AFK 玩家 **~2.5 分钟被团灭**（stats.dmp 07:34:22 结算）。
- `Multi2=2`：AI 房**开局资金 20000**；AFK 玩家撑满 5 分钟未死。
- 结论：对电脑方 **0=最凶 / 2=温和**（§12 旧记录的"对调"坐实）；现役农场实际跑的就是最凶档（生成器当年以为是"最易"）。课程升档方向应为 **2→1→0**。
- 工具：`ai\env\_difficulty_probe.py`（首版身份去重有 bug，已修；重测可复用）。

**P6② ✅ 参数化**：`make_spawn_ini.py` 新增 `--map / --side / --ai-side / --ai-difficulty`（默认=现状，向后兼容 make_instances.py）。

**P6③ 待办**：换图轮换训练跑（每 N 局换 `spawnmap.ini` → 换局即换图，已验证机制）+ 课程切换（先固定收敛 → 2-3 图轮换 → 难度升档）。

**P6③ ✅ 换图轮换实测（2026-10-17 08:05-08:20，env127 单实例）**：`_map_rotate_test.py` 一边跑 `ppo_train_multi --inplace`，一边每 2 分钟把 `spawnmap.ini` 在 arctic(237)/dry_heat(121) 间切换、共 12 分钟。
- 结果：**7 局 / 7 次换局全成功、0 回退、0 Traceback**；每次换局后的 `[mapdata]` 边界按当时文件真实切换（237↔121 交替，≥3 次达标）；期间训练 69 updates（3.2 步/秒）；结束后 spawnmap 已还原、无进程残留。

### 13.3 收官小结（P1-P6 全部完成，2026-10-17 08:2x）
- **换局**：14.0-14.3s/次（含 2.7s launch），观测恢复帧 ≈661；支持热换图（237↔121 实测）。
- **吞吐**：12 路窗口 7.61 步/秒（6.64→7.16→7.61）；甜点区 **12-16 路**（16 核超配上限）。
- **稳定性**：12 路 60 分钟泡机零卡死零 Traceback；换图轮换 7/7 全成；EXCEPT 全程零新增。
- **日志/IO**：单实例 12 分钟 24.7KB（降 ~100×）。**观测开销**：单步 total 166ms（~90% 为帧等待，近口径上限）。
- **难度语义**（实锤）：`HouseHandicaps Multi2` 0=最凶（AI 开局 10 万）/2=温和（2 万）；课程升档方向 2→1→0。
- **遗留/待决策**：① P3.6（RE：菜单/记分屏加轮询点，可消 ~30% 回退；有兜底不影响正确性）② 正式长训启动时机与课程（难度/地图池/规模）待用户拍板；建议 12 路起步（serve+inplace）。

**P3.6-lite ✅（2026-10-17 11:05-11:22）**：战败当帧抢发 `restart_req`（检测到 defeat 的同一 step 内写请求，不再等 reset 线程；恢复判定改为"房屋不再 defeated"）；`restart_in_place_async` 支持预发 nonce 与自定义恢复条件。
- 12 路复测：**回退 28% → 10.3%（4/39）**、换局均时 14.3→12.9s、rate 7.30、avg_len 136、零卡死零 Traceback。残余 4 次 = 极短窗口来不及（P3.6-full 的 RE 可再消，低优先）。
- 注：预发仅在 `inplace_restart=True` 启用；普通 reset 会清理残留请求。

**正式长训已启动（2026-10-17 11:24）**：run=long1，12 路（env0-11）、serve+inplace、从 `ppo_soak12_22097.pt`（22k 步）暖启、`--episode-max 1500`、无固定终点（updates 99999）；日志 `runs\native_ppo\train_long1.out.log`，检查点 `ppo_long1_*.pt`（每 update≈1536 env-steps）。守望=ra2-16（每小时）。

**GameSpeed=0（快进档）实验判死（2026-10-17 11:36-11:51）**
- 单实例：3.6× 提升成立——18.5-20.6 步/秒、引擎 306fps、单步 40ms（vs speed1 的 5.7 步/秒/176ms）；帧步进栈可跑（开场正常）。
- **12 路：不成立**——rate 3.34/s（比 speed1 的 7.6 还低）、avg_len 40（17-73 步全败的"秒死局"风暴）、回退 30 次、引擎新崩溃 @0x687FB4（≈AssignHouses 房屋重建段）。
- 机制判断：换局跳过窗口按**帧数**（phase-skip 600）→ speed1 下≈10s 墙钟，speed0 下只≈2s，加载/联机握手未完成即恢复解析/行动 → 秒死 + 崩溃。若要复活 speed0：先把闸门墙钟化（按秒计 skip）+ 4-6 路小规模验证。
- 处置：env0-11/env127 已还原 GameSpeed=1；long1 从 `ppo_long14621.pt`（4.6k 步）续跑。

**「OpenRA 化」桥改造已立项（2026-10-17 下午）**：方案 `ai\docs\fast-bridge.md`（Phase 0 关格子解析 ✅ 配置已下发并重启 long1 验证；Phase 1 快速状态快照→共享内存；Phase 2 命令环；Phase 3 可选无渲染/墙钟闸门）。

**fast-bridge Phase 1a ✅（2026-10-17 12:00）**：dll v24（md5 `4cb984fd`，env127）——每 tick 写共享内存快照 `ra2fast_<port>`（seq/tick/houses/objects/factories 定长二进制，`RA2YRCPP_FASTBRIDGE=1` 开启）。
- 端到端验证（`ai\env\_fastbridge_test.py`）：写入 **63 Hz**（=引擎 tick）；快照帧号与 WS proto 同步（略领先 0-12 帧）、houses 4/4、objects 65-68 完全一致、faction 正确（Alliance/Arabs/Neutral/Special）。
- 读取端：`ai\env\faststate.py`（mmap+seqlock，numpy 视图）。
- Phase 1b 待办：RA2Env 接入（帧等待/观测/回合判定走快照，WS 轮询降到 1-2Hz；mask/建造逻辑容忍低频刷新）→ 12 路基准 ≥30 步/秒验收。

**fast-bridge Phase 1b ✅（2026-10-17 12:27）**：RA2Env 全接入快照——帧等待/观测/终局判定/奖励塑形全走 mmap（`encode_fast` 与旧编码逐位一致，8/8 采样 maxdiff=0.000）；WS 轮询 30→10Hz；v24 已铺 env0-11+env127。
- **12 路压测：rate 7.6→9.50 步/秒（+25%）、avg_len 136→176（+30%）、回退 28%→0**、零卡死零 Traceback。
- long1 已切快桥模式续跑（serve+FASTBRIDGE=1，从 `ppo_long14623.pt` 接续）。
- 残余瓶颈=每步 WS 命令往返 → Phase 2（命令环；目标 12 路 ≥30 步/秒）。

**Phase 2a（轮询 10→2Hz）已上线（2026-10-17 13:0x）**：long1 以 2Hz 轮询重启（从 `ppo_long113858.pt`）。同期对比（update 1/2/3 累计）：**8.0 / 9.1 / 9.3 步/秒** vs 10Hz 段的 **6.1 / 6.7 / 6.8**（+35%）；稳态对照（10Hz 段 update6-9=8.3-8.4）下轮心跳给出。episode 正常（len 98-404）、换局 12-13s、无回退风暴。

**Phase 2b（命令发后不等）实测（13:1x）**：9.2/9.2 步/秒——**无增益**（命令等待被帧等待掩盖）。**CPU 归属**：gamemd 合计 3.86 核 / python 合计 1.02 核 → **单进程 GIL 顶死**（16 核只用了 5 个）。
- **结论：Phase 4 多进程采样是继续提速的唯一大杠杆**（方案见 fast-bridge.md §Phase 4；目标 12 路 ≥30 步/秒）。long1 继续以 fast+2Hz+FASTCMD 跑着攒经验。

**fast-bridge Phase 4 v1 ✅（2026-10-17 14:0x）**：`env\ppo_train_multi_mp.py` 多进程采样上线——12 路：单进程 9.2 → **2 worker 16.5** → **4 worker 23.7 步/秒**（仍爬升，2.6×）；局均长 254-828、换局 13.2s 稳。**已超 OpenRA v4 农场（~14-15 步/秒，同口径）**。
- 当前把这轮 `longmp4_`（4 worker ×3 env）作为正式训练续跑（从 `ppo_longmp_9226.pt` 接续）；旧单进程 long1 停用。

**Phase 4c 异步聚合 A/B ✅（2026-10-17 15:0x）**：修好异步轮次打印、`--init` 步数继承/`--base-steps`、慢 worker 的旧权重队列排空，并加 300s 首轮冷启动宽限。
- 4 worker ×3 env：旧阻塞稳态 **29.87 步/秒**，异步 **29.35 步/秒**（噪声内）；冷启动后 19 轮均 `4/4`，无 partial/drop。6 worker ×2 env：累计 **16.8 步/秒**、稳态 **20.3**，伴 13 次重置回退、2 次 partial、2 个迟到 rollout——明显更差。
- 当时结论：**4 worker ×3 env**；后续 4d 扫描把游戏数升到 16。检查点 `ppo_async4_67596.pt`；日志 `train_async4.out.log` / `train_async6.out.log`。

**Phase 4d worker × game 数扫描 ✅（2026-10-17 16:0x）**：4×3=12 games 稳态约 **23.9 步/秒**，3×4=12 games 约 **22.7**，4×4=16 games 约 **32-33**，4×5=20 games 约 **27**。
- 结论：**4 worker ×4 env（16 games）是甜点**；20 games 已过载，worker 数量不再是主瓶颈。
- 换局超时 A/B：15s 与 30s 都是 5 次回退/8 updates，失败 nonce 未出现在 `poc_result`，不是单纯超时；根因是终局后 DLL 不再进 GameLoopBegin 消费 `restart_req`，P3.6-full 待做。
- 正式续训：`long4x4_`，4 worker ×4 env（env0-15），从 `ppo_tune4x5_194620.pt` 接续；日志 `train_long4x4.out.log`，检查点 `ppo_long4x4_*.pt`。

**课程口径已落地（2026-10-17 17:4x）**：新增 `ai\docs\curriculum.md`，档位固定为 `basic → mid → hard`；basic = 超级武器关、箱子关、`HouseHandicaps=2`、`AIDifficulty=2`、固定地图/阵营、`episode-max=150`。`env\normalize_instance_configs.py --profile` 可一次性统一 env0-15；升档按新增 steps + 固定评测胜率，不按墙钟。
- basic smoke（16 games、6 updates）：**0 fallback、0 partial、16/16 在线**，稳态约 24 步/秒；已正式启动 `longbasic_`（PID 2112，日志 `train_longbasic.out.log`）。`SkipScore=yes` 先缓解记分屏问题，但 mid/hard 前仍必须做 P3.6-full。

**P3.6 尝试记录（2026-10-17 19:2x）**：把请求轮询抽到 `poc_serve_restart()` 并接到 `ExitGameLoop`，单实例确实触发过 `force=1`，但终局请求经常在退出钩子之后才落盘；新局启动后旧 WebSocket 服务也可能不恢复。实验 DLL 未部署 env0-15，env127 已恢复 v24，basic 长训从 `ppo_longbasic_276795.pt` 重启为 `longbasic2_`。**mid/hard 前仍需真正的菜单/记分屏钩子或终局前 DLL 检测。**

**in-place 重试（2026-10-17 20:4x）**：worker 在单次 in-place 换局失败时先重试一次，再走整进程 fallback。4×4 basic smoke 6 updates：0 fallback、0 retry、0 partial，累计约 22.5 步/秒；这只能降低回退成本，不替代 P3.6-full。恢复训练使用 `longbasic3_`，从 `ppo_retry4x4_357203.pt` 接续。

**P3.6 长训 soak ❌（2026-10-17 22:3x）**：`GameLoopBegin` + 5s 等待的 8-update 小样本曾为 0 fallback，但 longbasic5 长训 27 updates 实际出现 **26 fallback、13 retry、1 partial、8 loss**，仍有终局竞态。训练已停：`train=0 games=0`，最新检查点 `ppo_longbasic5_461204.pt`；在 20+ 次 loss/连续换局 0 fallback 前不恢复训练，也不升 mid。

**P3.6-auto（代码/构建完成，待真局 soak；2026-10-17 23:1x）**：把终局从“游戏线程等 Python 写 `restart_req`”改成“DLL 发布终局世代并直接换局”。
- 根因：Python 的 `_async_step` 在终局前可能正卡在建造成/单位命令的 15s 超时里；游戏线程持有 `MainData` 等 5s，实际上等不到 Python 的请求。
- faststate 头扩到 64B：新增 `restart_seq / terminal_seq / terminal_kind / terminal_frame / capabilities / restart_pending / request_seq / request_nonce / request_ack`。DLL 在 `GameLoopBegin` 检测到当前玩家 defeat/winner 后，先发布 `terminal_seq`，再在同一游戏线程直接调用 in-place restart；成功后才递增 `restart_seq`，新局第一次解析完成后再清除 `restart_pending`。timeout 由 Python 写 `request_seq`，DLL 在游戏线程消费后同样走共享握手；文件 sentinel 只作旧 DLL 兼容兜底。
- Python：`RA2Env` 每步读终局世代；即使 DLL 已换到新局、旧快照已经变成新局，也按 `terminal_seq` 返回 loss/win。`reset_inplace()` 对自动换局走 `wait_for_fast_restart_async`，不再写文件抢占；旧 DLL 才保留 `restart_req` 兼容路径。`capabilities bit0` 防止旧请求在自动换局后被下一局回放。
- 引擎保护：原版游戏重复 `StartScenario` 约 7-8 次后会命中 `0x687FB4` HouseClass 指针表崩溃（`ebx=0x31`）。`RA2Env` 现在每个游戏进程最多做 **6 次 in-place 换局**，之后主动整进程回收；这是计划内维护路径，不计 fallback。
- 产物：WSL 源码 `~/ra2yrcpp/src/hooks_yr.cpp`（工作区快照 `ai\runs\p37_hooks_yr.cpp`）；新 DLL MD5 `474e84dc...`，已铺 `instances\env0-15` 与 `env127`；旧 5s 候选备份为 `libra2yrcpp.dll.bak_p37wait5`。
- 已做验证：`build_dll.sh` exit 0；`faststate.py`/`game_manager.py`/`ra2_env.py`/`ppo_train_multi_mp.py` py_compile 通过；共享内存 64B 头部布局、共享 `request_restart` 与 `wait_for_fast_restart_async` 测试通过。
- **单实例 soak ✅（2026-10-18 凌晨）**：`_p37_auto_restart_test.py --losses 20` 结果 **losses=20、timeouts=2、fallbacks=0、recycles=3、max_restart=15.1s**；20 次真实 loss 全部成功自动换局，2 次 timeout 均共享重启成功，3 次计划内进程回收，0 游戏崩溃新增（`EXCEPT_CNCNET.TXT` 仍为旧的 0:27:46）。
- **4×4=16 games smoke ✅（2026-10-18 凌晨）**：两段共 **20 updates** 从 `ppo_longbasic5_461204.pt` 起：每轮 `wk=4/4`、16/16 env 启动，第二段 15 次 in-place 重启，`reset_fail=0`、`partial=0`、无新 EXCEPT；速率从 4.6 爬到 15.5/s（16 env）。日志尾部的 asyncio 信息只发生在 `done` 后的退出清理。计划内进程回收 `env3` 残留进程已清掉，当前 `train=0 games=0`。
- 通过后可从 `ppo_longbasic5_461204.pt` 起 `longbasic6`（4×4、16 games、`episode-max=300`、`RA2YRCPP_INPLACE_LIMIT=6`）；不再用长训做未验证的工程试验。
- **longbasic6 完成但未完全干净（2026-10-18 凌晨）**：4 worker ×4 env、16 games、200/200 updates，最终 `steps=562973`、`wk=4/4`、末段约 18.2/s；检查点 `ppo_longbasic6_562973.pt`，日志 `runs\native_ppo\train_longbasic6.out.log`。
- 残余故障：日志出现 5 次 partial round（worker/连接掉线）、env2 自动 in-place 重启超时后 retry→fallback 一次；另在 `5:17:41` 出现了 `EXCEPT_CNCNET.TXT`，仍是原版 `0x687FB4` HouseClass 指针表崩溃。训练进程已结束，`games=0 tunnel=0`。**不能把 longbasic6 宣称为工程完全稳定**；下一步先诊断 partial/worker 重连与进程回收后仍出现的 0x687FB4，再决定是否重训。

**换局工程加固（2026-10-18 凌晨）**
- `RA2Env` 增加跨 worker 进程回收锁 + 每 worker reset 信号量：同一时刻只允许一个 env 做进程回收/reset，其他 env 继续采样。
- `ppo_train_multi_mp.py` 增加 `--recycle-gap`（默认 8s）、`--update-timeout`（默认 180s）、`--episode-jitter`（默认 24 steps/env），避免同一 worker 的局同时 timeout 造成采样真空。
- 压力测试：`1 worker×4 env` 2 updates：0 partial；`2 worker×4 env` 2 updates（`episode-jitter=8`）：0 partial、6 次 in-place 重启成功。`longbasic6` 使用的是加固前代码，不能作为新代码验收。
- **4×4 20-update soak ✅（2026-10-18 凌晨）**：新代码、16 games、`episode-max=300+jitter`、错峰启动；结果 **20/20 updates、0 partial、0 fallback、24 次 in-place 重启、wk=4/4、末段 19.6/s、无新 EXCEPT**，检查点 `ppo_p37soak3_573232.pt`。该 run 是长训前的最后工程验收，已停机。
- **longbasic7 中止（2026-10-18 凌晨）**：从 `ppo_p37soak3_573232.pt` 起，4×4、16 games、jitter/recycle 参数启用；跑到 **186/200 updates、668599 steps** 后，env13/env14 等进程回收后的 WebSocket 连接无法恢复（`14534/14535` 拒绝），`reset_fail=2`，`games` 降到 10；训练已停干净，`games=0 tunnel=0`。最新检查点 `ppo_longbasic7_668599.pt`；这不是可接受的长训稳定性，需继续修进程回收后的重连/端口回收。
- **进程回收重连修复 ✅（2026-10-18 凌晨）**：`kill_by_dir()` 现在 `psutil.wait_procs` 等旧游戏真正退出，`GameManager.stop_game()` 再确认进程消失，避免旧 WS 端口未释放时 `RA2Env` 跳过重启。2 worker×4 env 强制 `limit=1`、2 updates 压测：**0 partial、0 reset failure、6 次重启成功**；当前再次 `games=0 tunnel=0`。longbasic7 暂不续跑，等下一次从 `ppo_longbasic7_668599.pt` 起新 run。
- **longbasic8 完成 ✅（2026-10-18 09:09）**：从 `ppo_longbasic7_668599.pt` 续跑 14/14 updates，4×4、16 games、jitter/recycle/冷启动错峰参数启用；最终 **675,775 steps**、`wk=4/4`、末段约 **19.6 步/秒**、`partial=0`、`reset_fail=0`、16/16 全程在线、无新 EXCEPT。检查点 `ppo_longbasic8_675775.pt`，日志 `runs/native_ppo/train_longbasic8.out.log`；训练正常退出，当前 `train=0 games=0 tunnel=0`。日志尾部的 `Task was destroyed` / `connection refused` 是退出清理噪声，不计入训练期故障。自 `ppo_p37soak3_573232.pt` 起，`longbasic7 + longbasic8` 累计推进 **102,543 steps**，basic 档“新增 ≥100k steps”门槛已达成。
- **固定 basic 20 局评测完成（2026-10-18 10:26）**：`ppo_longbasic8_675775.pt`、`env0`、贪婪策略、安全动作集、`episode-max=300`；结果 **20/20 timeout、0 win、0 loss、0 error、平均局长 300 步**，总墙钟 26.3 分钟，换局全程稳定（12.3s/次，1 次计划内进程回收）。日志 `runs/native_ppo/eval_longbasic8_basic20.out.log`，结果 `runs/native_ppo/eval_longbasic8_basic20.json`，训练/游戏均已退出（`train=0 games=0`）。
- **1500 步诊断完成（2026-10-18 11:0x）**：`ppo_longbasic8_675775.pt` 在 basic 固定图跑 2 局，结果 **0W/2L/0 timeout**，分别于 **810 / 1442 步**战败；局末玩家 HP=0、建筑=0，敌方 HP 约 19k/24k。结果 `runs/native_ppo/eval_diag_longbasic8_1500x2.json`。
- **根因（实锤）**：300 步训练地平线只覆盖约 4.5k-6.4k 帧，永远到达不了终局，`longbasic8` 训练日志中全部 episode 都是 timeout、`ret_mean` 长期 `-3~-4.7`、value loss≈0。动作统计也只有 `NOOP/ATTACK`，策略学会被动存活而非取胜。另 20k 起始资金配旧 8k idle 门槛会产生整局持续负奖励，1500 步可累计到 -18 量级，淹没战斗/终局信号。
- **已实施修复**：basic 训练/评测地平线改为 **1500 步**（mid=2000、hard=3000 先作为课程值）；`ra2_env.py` 的 idle 惩罚门槛改为 30k、缩放改为 0.002、上限 0.02；`eval_policy.py` 增加动作直方图与局末 HP/资金/建筑诊断，默认地平线改为 1500。文档已同步 `docs/curriculum.md`。
- **生产链根因（2026-10-18 11:3x）**：`ra2_types.find_type()` 把阵营前缀也套到了 UnitType/InfantryType 上，实际单位名是 `G.I.` / `Grizzly Battle Tank` / `Chrono Miner`，不带 `Allied` 前缀，所以建筑能建、兵和车永远查不到，`_keep_producing` 一直 `no-type`。已改为只对 BuildingType 应用阵营前缀；生产周期也补回 infantry，避免兵营闲置。120 步复测已出现 `train infantry code=0` 和 `keep-prod busy:infantry`。
- **下一轮训练必须从零起新 run**：旧 checkpoint 是在“永远不能生产单位”的坏环境里训出来的，warm-start 会把错误价值带进新 run；启动前等用户明确“开训”。
- **开局顺序补充（2026-10-18 11:4x）**：`BUILD_GOALS` 改为 电厂→兵营→矿场→重工→防御，避免先造碉堡拖住重工。
- **生产链 600 步验收通过 ✅（2026-10-18 12:0x）**：固定 NOOP 策略、env0、600 步；OWNED 含 `Allied Power Plant`、`Allied Ore Refinery`、`Allied Barracks`、`Allied War Factory`、`Grizzly Battle Tank`、`Chrono Miner`、`GI`；状态出现 `train infantry code=0`、`train vehicle code=0`、`train miner code=0`。修复了 `Chrono Miner(noback)` 内部类型误命中和待放置建筑重试被提前耗尽的问题（`place_pending` 现在 15×15、12 次、成功清零）。脚本 `env/_prod_smoke.py`。
- **当前状态**：`train=0 / games=0 / tunnel=0`。下一轮 basic 必须从零起新 run、`episode-max=1500`、4×4，不复用 675775 checkpoint；等用户明确“开训”。
- 回滚注意：64B faststate 头与旧 v24 DLL 不兼容；回滚 DLL 时必须同时回滚 `faststate.py` 或关闭 `RA2YRCPP_FASTBRIDGE`。

- **basicclean2 完成 ✅（2026-10-18 16:20）**：从 `ppo_basicclean1_68123.pt` 续跑 67 updates，最新 checkpoint `ppo_basicclean2_102537.pt`；本段新增 34,414 steps，clean basic 累计达到 **102,537 steps**。末段 `wk=4/4`、16 env、**22.0 步/秒**、无 partial/fallback/Traceback；训练结束后 `games=0`。修复项已生效：per-env reset 锁、in-place 上限 4、auto restart 20s、退出清理。下一步是固定 20 局 basic 评测，等用户明确“开测”后再启动。

### 13.4 方向纠偏：原版引擎 ML 特化（不是复刻 OpenRA）

用户明确纠正：**主线不是继续堆 PPO steps，也不是照着 OpenRA 抄，而是把原版规则改造成对机器学习特化的引擎**。OpenRA 只作为架构参考，不作为实现目标或依赖。总设计见 `ai\docs\ml-engine.md`：Native Oracle（高保真参照/轨迹） + Tensor Core（批量 GPU 规则模拟）双轨推进。固定 basic 20 局评测已经证明旧策略坍缩为全 ATTACK（0 胜/11 负/9 timeout），因此新奖励配置在引擎提速和 Tensor Core 对拍达标前不再起长训。

**fast-bridge Phase 2c 已完成（代码 + 离线 ABI 验证）**
- DLL 新增 `fastcmd.hpp` 与共享内存单生产者/单消费者命令环：`ra2fast_<port>` 映射尾部追加 `32B ring header + 256 × 576B slots`，总映射 `412768B`。
- 支持命令：`PRODUCE`（建筑/单位/矿车共用 `start_production` 语义）、`UNIT_ORDER`（move/attack-move/stop，最多 128 个对象指针）、`PLACE_BUILDING`（建筑 + 坐标）。
- 消费点在 `GameLoopBegin` 同一游戏线程：每 tick 最多消费 64 条，回写 slot `state/code` 以及 ring `head/executed/errors`；WS 路径保留为兜底。
- Python：`FastState` 增加 `enqueue_produce / enqueue_unit_order / enqueue_place_building / command_stats / command_state`；`ActionExecutor` 在 `RA2YRCPP_FASTCMD=1` 且已打开快照时优先走命令环，`RA2Env._keep_producing` 的生产请求也已切到命令环。
- 构建：`build_dll.sh` exit 0，最终 DLL md5 **`b8f88ee9cc372271199f57f7a9528063`**；已部署 `instances\env0-127`，旧 DLL 备份 `ai\runs\libra2yrcpp.dll.pre_fastcmd1`。
- 验证：`_fastcmd_abi_test.py` 通过（`SIZE=412768`, `CMD_OFFSET=265280`, `CMD_SLOT=576`, 3 条命令 tail=3）；Python 全量 `py_compile` 通过。**尚未开游戏/训练**，真实对局验收待用户明确“开测”。

**逆向方向已定位（静态）**
- `DAT_00887324` 是 0xe18 字节的战术/显示对象，vtable `0x7f4348`；`+0x5c`=`0x6d2540` 是每个显示循环都会走的战术更新路径，内部包含相机/视口与选择更新。
- 已定位 DirectDraw 主表面 `DAT_008a009c` 与等待路径 `FUN_004a4830`（`IDirectDrawSurface::GetBltStatus(DDGBS_CANBLT)` 忙等）；帧限制器入口 `0x55e160`。新增 `RA2YRCPP_FASTLOOP=1` 门控：在 stage 4 内把 `0x887348/0x887350/0x887330` 清零/置 -1，保留 Draw/Dispatch，只摘掉墙钟/Blit 等待。
- 尚未找到完整 Draw/Flip/Present 场景入口；下一步需要沿 vtable/DSurface 调用链继续 RE，而不是把“隐藏窗口”误当成“无渲染”。无渲染补丁只作为 Phase 3，并且必须单实例隐藏测试。
- 新的优先级：① 用真实对局验证共享内存命令环（先 env127，单实例隐藏）② 12/16 路 benchmark 对比 `FASTCMD=1` vs WS ③ 找到并门控 Draw/Flip ④ 只有吞吐和稳定性达标后才重新起新 run。

**ML-native Tensor Core 原型 ✅（2026-10-19）**
- 新增 `ai\env\tensor_core.py`：纯 batch tensor 的微规则模拟器（实体表 `[B,N,F]`、玩家表 `[B,P,G]`、固定步长 step、动作 mask、9×64×64 网格观测、全局观测、胜负/生产/经济/移动/攻击）。
- 新增 `ai\env\_tensor_core_test.py`：batch=64 正确性通过；CUDA 8 类 basic 表 batch 2048≈114.6k，127 类 playable 表在当前战斗/路径/科技 kernel 下 batch 2048≈**80k env-step/s**（V100，微规则原型，不等于完整 RA2；这是加入真实规则后的当前基线，不是早期无规则基线）。
- 新增 `ai\env\tensor_core_env.py` + `_tensor_core_env_test.py`：batch gym-like `reset/step`、张量奖励、终局行自动重置；batch=32/60 步通过（96 次行级 reset）。
- 新增 `ai\env\tensor_snapshot.py` + `_tensor_snapshot_test.py`：按显式 `type_map/house_to_player` 把 FastState 快照转成 TensorState，支持单快照和 batch；离线测试 4 entities / batch=2 通过。
- 新增 `ai\env\mix_reader.py` + `ai\env\extract_rules.py`：直接从原始 `expandmd01.mix` 提取 `rulesmd.ini`（743,217 B / 1,477 sections，sha256 `b910b4b15c86d4f8…`）；默认生成 8 类 basic `tensor_rules.json`，`--playable` 生成 127 类 `tensor_rules.playable.json`，`--full` 生成 552 类 `tensor_rules.full.json`。
- 新增 `ai\env\tensor_parity.py` + `_tensor_snapshot_test.py` 对拍：合成 FastState 快照转 TensorState 后，使用真实规则表观测 `grid_max_abs≈1.5e-8`、`glob_max_abs≈7.5e-9`。
- **M2g 真实 armor / Verses ✅**：从 `rulesmd.ini` 提取 11 项真实 armor 顺序和每个 warhead 的 `Verses`；Tensor Core 单体命中改为 `Damage × Verses[target.armor]`。已修复原实现“伤害加到 HP”的符号错误；GI/M60/SA 对 heavy = 25%、Grizzly/105mm/AP 对 none = 25% 均通过独立对拍。`tensor_rules.playable.manifest.json` 含 127 types / 64 weapons / 46 warheads。
- **M2h 战斗/生产子系统 ✅**：接入逐发 Burst 调度、按 weapon Speed 的弹道飞行延迟、`CellSpread`/`PercentAtMax` 溅射、整数截断与最低 1 点伤害、`passable[B,H,W]` 阻挡和局部八方向 steering、`Prerequisite` 科技门控；`_tensor_systems_test.py` 已验证弹道延迟、溅射衰减、Burst 分次命中、barracks 解锁 GI、阻挡格不可进入。
- **M2i Native Adapter ✅（离线）**：新增 `ai\env\native_adapter.py`，把 FastState 快照安装成 TensorState，并把 `MOVE/ATTACK/STOP` 动作翻译成 ra2yrcpp 命令环的 `UNIT_ORDER`，生产翻译成 `PRODUCE`；对象指针与 tensor slot 显式绑定，避免快照重排后误打目标。`_native_adapter_test.py` 已验证快照观测、move/attack/produce 三条命令。
- 重要边界：当前 Tensor Core 已接入真实装甲/战争部数据、单体/范围伤害、Burst/弹道、局部地形避障和生产 prerequisite；`native_adapter.py` 已完成离线 FakeFS 和 env127 真实命令环 smoke（M2l，DEPLOY/MOVE/ATTACK/STOP/PRODUCE 全 code=0）；仍不含全局 A*/流场、建筑放置、工厂分类、电力惩罚、`ProneDamage`、超武、迷雾和完整多人规则；移动仍是局部 steering，不能宣称与原版逐帧等价。整数伤害/溅射已开始由 M2m Oracle 对拍；下一步是 Burst 相位、弹道和路径，再接入地图/完整科技树；逆向细节见 `ai\docs\rules-reverse.md`。
- **M2j 矩形地图与原生 cell 网格 ✅（2026-10-19）**：
  `TensorCoreConfig.map_width/map_height` + `passable[B,H,W]` 已完成，
  观测保持 `[B,9,64,64]` 且 X/Y 分别缩放；新增
  `ai\env\ra2_map.py` 纯 Python 读取真实 `.map/.yrm`（IsoMapPack5 LZO1X、
  OverlayPack/OverlayDataPack LCW）。真实地图
  `2_across_the_frost.map` 解出 `90×240`、21,480 tile、21,175 有效格、
  1,021 overlay 单元、0 重复；LZO 与官方 minilzo、LCW 与 OpenRA
  参考解码器逐块对照通过。
- Native DLL 新增长度不等的 cell 网格：`read_map_grid()` 读取
  `Passability / QuickPassable / LandType / Height / Level / Overlay`，
  `NativeTensorAdapter` 按 `map_seq` 变化自动重载。DLL 构建通过
  （产物 `ai\runs\libra2yrcpp.fastmap.dll`，MD5
  `9a34bb16541244b15aab8265e4e069cb`；共享内存总大小
  `2,509,920 B`，离线 ABI 测试通过；随后已在 env127 做隐藏单实例 smoke）。
- **Native Oracle smoke ✅（2026-10-19）**：env127 隐藏单实例实测
  `map_seq=1`、原生 cell 网格 `238×238`、QuickPassable `25509`、
  blocked `138`、entities `34`；通过命令环完成 DEPLOY、MOVE、ATTACK、
  STOP、PRODUCE，五条命令全部 `state=OK/code=0`、命令环 `errors=0`，
  `map_seq` 在观测窗口内稳定。测试结束后游戏/隧道已退出，env127 已恢复
  旧稳定 DLL（`b8f88ee9…`），新 DLL 仅保留在 `ai\runs\libra2yrcpp.fastmap.dll`。
- smoke 顺带定位并修复真实 ABI 错位：FastState 对象行是
  `[self, type, house, ...]`；旧 `tensor_snapshot/native_adapter` 错把
  `type` 当对象指针，导致命令环报 `object not found(code=90)`。现在
  绑定/派发用 `self`，类型映射用 `type`，已由真实命令 `code=0` 验证。
- **M2m 伤害 Oracle ✅（2026-10-19）**：命令环新增只读
  `TOTAL_DAMAGE_PROBE`（warhead 指针 + damage + armor + lepton distance），
  env127 实测 60 组。`SA` 的 `CellSpread=0` 无距离衰减；`AP`
  `CellSpread=.3 / PercentAtMax=.5 / damage=100 / heavy` 在距离
  `0/1/2/5/10` 的返回为 `100/99/98/96/93`，与
  `floor(damage * (1 - (1-p) * d / (CellSpread*256)) * Verses[armor])`
  完全吻合。`GetTotalDamage` 本身不强制最低 1 点；后续 ApplyDamage
  才可能补 1，这两层不能混为一谈。
- **M2n 工厂/建筑/电力 ✅（规则数据 + Tensor Core）**：
  `extract_rules.py` 已从 `Factory=` 和 `Prerequisite=` 推导单位厂类型
  （E1→InfantryType、MTNK/CMIN→UnitType），manifest 保留
  `factory/power/build_cat`；`TensorCore` 新增 `power_out/power_drain/
  power_ratio`、工厂门控和显式 `build_x/build_y` 放置坐标（阻挡格回退
  基地坐标）。初始 basic 电力为 200、生产/建筑测试通过。
- **上一轮待办**：Burst 相位、弹道/路径和低电力倍率；其中低电力生产
  倍率已在本节 13.5 接入，弹道命中帧和完整寻路仍待对拍。

### 13.5 Burst / 路径 / 低电力对拍（2026-10-19）

- **FastState 相位字段**：对象行 padding 现在发布
  `currentBurstCount/currentBurstIndex/reloadTimer.TimeLeft/ammo/weaponSlot`。
  通过 env127 隐藏单实例和 `0x6FDD50` 的 `FireWeapon` 反汇编确认，
  实际 burst phase 字段是 `TechnoClass+0x3B8`（不是旧布局表里的
  `+0x37C`）；相位按 `(index+1) % weapon.Burst` 更新。
- **路径采样**：临时给 env127 的 `spawn.ini` 设 `UnitCount=10`，MTNK
  在原生 `MOVE` 下记录了逐帧 lepton 轨迹（例如 frame 33
  `(19584,52864)` → frame 64 `(19182,52718)`），确认存在逐帧转向、
  阻挡绕行，不是瞬移；测试完成后恢复 `UnitCount=0`、停游戏/隧道并
  恢复 env127 DLL。
- **低电力倍率**：`HouseClass::CalcProductionSpeed@0x6F47A0` 的
  `[General]` 参数已写入 manifest：min=.5、max=.8、
  modifier=1.0、MultipleFactory=.8。Tensor Core 已按原版公式接入
  `power_ratio` 生产减速和额外工厂建造时间折扣；
  `_tensor_systems_test.py` 验证 `.5/.8` 边界与双兵营 `1/.8` 倍率。
- **验收**：`TENSOR_CORE_OK`、`TENSOR_CORE_ENV_OK`、
  `TENSOR_SNAPSHOT_OK`、`TENSOR_SYSTEMS_OK`、
  `NATIVE_ADAPTER_OK`、`RA2_MAP_OK`、`FASTCMD_ABI_OK`、`py_compile`
  全通过。新增 DLL 仅为
  `ai\runs\libra2yrcpp.phaseprobe.dll`（MD5
  `e426f558…`，内含只读 POWER_PROBE）；env127 已恢复旧稳定 DLL。
- **未完成**：真实战斗目标的 BurstDelay/发射帧、弹道命中帧和
  BulletClass 生命周期仍需专门的对局布局；当前 `ATTACK` 采样因目标
  距离/建筑类型没有进入射程，不能把本轮路径样本宣称为弹道对拍完成。

### 13.6 Native schema / 经济观测扩展（2026-10-19）

- **Tensor Core 全动作面**：实体动作从 4 类扩到
  `NOOP/MOVE/ATTACK/STOP/HARVEST/RETURN`（6 类），mask、随机采样和
  FakeFS 测试同步；`TensorState` 已含 `path_x/path_y/cargo/ore/ammo`。
- **Native FastState ABI v25**：对象后新增 4096×32 B 扩展表，
  发布 `TechnoClass+0x33C` 的 4 分量 `StorageClass`（货仓）以及
  UnitClass `+0x6D1/+0x6D2` 的 unloading/isHarvesting；house padding
  发布 `GetPowerRatio` 精确值；factory padding 发布队首类型指针；
  地格记录从 8 B 增至 12 B，直接写入
  `CellClass::GetContainedTiberiumValue`。映射总大小
  **3,951,712 B**（新增 512×512 visibility 位图），离线 ABI 测试通过。
- **Native 观测**：Tensor 侧现在读取 `power_ratio/cargo/cargo_types/
  factory_queue/tiberium_value/reload/ammo`，全局观测由 10 维扩至
  **19 维**；未知类型不再 `setdefault(...,0)`，统一落
  `type_id=-1/alive=false`，避免把场景专属对象误当成 infantry。
- **HARVEST/RETURN 命令环**：新增
  `FASTCMD_OP_UNIT_MISSION`，直接派发原生 `Mission_Harvest=10` /
  `Mission_Return=12`；`NativeTensorAdapter` 会自动寻找最近矿格/己方
  精炼厂，不把 Return 偷换成 Attack。
- **构建/部署**：DLL 构建通过，MD5
  `50508c192e4ec90bdc1fd03cf8397f3d`；env0-127 共享硬链接与
  env127 测试实例已更新，旧 DLL 备份为
  `ai\runs\libra2yrcpp.v24.dll`。本轮未启动游戏/训练，真局
  Harvest/Return 与 cargo 结算仍待下一次显式开测。
- **真局经济 Oracle ✅（2026-10-19 15:0x）**：env127 单实例隐藏，
  `UnitCount=12`；HARVEST command `executed=3/errors=0`，frame 2963
  cargo 开始增长，最高 20；frame 3464 引擎自动切 `Mission=7`，
  frame 3526 money `16100→16600`。显式 RETURN command
  `executed=4/errors=0`，采样到 mission 12，随后 cargo 清零，
  money 最终 `17600`，脚本输出 `ECONOMY_ORACLE_OK`。测试后
  `UnitCount=0`、游戏/隧道均已停止，未改训练农场。
- **验收**：`py_compile` + 9 项离线测试全通过
  （Tensor Core/Env/Systems/Snapshot/GlobalPath/Pathfinding/Economy/
  NativeAdapter/FastStateLayout）。

### 13.7 Native 对手 BC → 短 PPO 第一轮（2026-10-19）

- **BC 数据**：`runs\bc_teacher_low10.npz`，300 步、env127 隐藏单实例；
  教师动作分布 `DEFEND=145 / ATTACK=134 / HOLD=21`。
- **BC 模型**：`runs\bc_macro_v1.pt`，按类别平衡采样，验证集动作准确率
  `58.3%`；Native 300 步回放动作分布
  `ATTACK=179 / DEFEND=80 / HOLD=41`，已不再全 ATTACK。
- **PPO 兼容初始化**：`runs\bc_ac_v1.pt`，ActorCritic 架构；但 300 条样本
  下 BC 只有 `43.3%` 验证准确率，说明样本量和架构仍不足。
- **统一 Macro 主干**：新增 `MacroActorCritic`，`runs\bc_macro_ac_v0.pt`
  同架构训练 150 epoch，验证准确率 `38.3%`；仍明显低于独立 MacroPolicy
  的 `58.3%`。结论是当前不是网络容量问题，而是 300 条样本不足且教师
  规则状态相关性太弱。
- **短 PPO**：`runs\native_ppo\ppo_bcppo_v0_18436.pt`，4 worker×4 env、
  3 updates、18,436 步。日志 `ret_mean` 为
  `-1.53 → -5.64 → -5.78`，没有改善；Native 300 步回放仍
  `ATTACK=182 / HOLD=69 / DEFEND=22 / SCOUT=27`。
- **结论**：BC 能从“全冲锋”拉回多动作，但 PPO 短跑没有证明收益；
  当前不继续长训。下一步先解决 `ActorCritic` 的 BC 质量（更多数据或
  让 PPO 使用已验证的 MacroPolicy 主干），再重跑同样的 3-update 门禁。
  Macro 主干已统一，下一轮先扩到 3～5 个场景、约 2k～5k 条 BC 数据，
  再测 PPO；不再直接拿 300 条数据跑长训。

### 13.8 单阵营 10k BC 试跑（faction 0，2026-10-19）

- 用户修正目标：**每阵营至少 10k，10 个阵营约 100k transitions**；
  2k～5k 只算 bootstrap。
- 混合时域采集：`400/800/1200/600` 步循环；单阵营 14 局，部分局提前
  结束，最终有效数据 **10,430 条**。
- 合并数据：`runs\bc_f0_scaled.npz`（1.80 MB，压缩 npz）；
  动作分布 `HOLD=3144 / DEFEND=5145 / NOOP=1340 / ATTACK=801`。
- 新 BC：`runs\bc_f0_macro_ac.pt`，统一 MacroActorCritic 主干，
  100 epoch，验证集动作准确率 **92.2%**（此前 300 条只有 38%）。
- Native 300 步回放：`ATTACK=241 / DEFEND=41 / HOLD=18`，
  reward_sum **+0.112**；已从负奖励转为正奖励，但仍偏 ATTACK。
- 下一步：先用这个 checkpoint 重跑 3-update PPO 门禁；通过后再按相同
  格式扩展到其余 9 个阵营。当前不把 faction 0 单模型当最终对手。
- **PPO 门禁失败（2026-10-19）**：
  - 100-epoch BC → PPO：`ret_mean -1.92 → -6.64 → -6.18`，`ent 0.000`；
  - 30-epoch BC → PPO（ent_coef 0.05）：
    `ret_mean -1.03 → -6.00 → -6.27`，`ent 0.136 → 0.026`。
  - 结论：10k BC 本身可用（Native reward 已转正），但当前 PPO
    reward/entropy 目标会把策略拉坏；**在 f0 门禁通过前不扩其余 9 阵营**，
    否则只会复制失败样本。
- **PPO 修复版（KL anchor + entropy floor，2026-10-19）**：
  `MacroActorCritic` 30-epoch BC 同时作为 `--init/--bc-anchor`，
  `kl_coef=1.0`、`ent_floor=0.08`、`ent_coef=0.02`，并把战斗 shaping
  权重从 0.5 降到 0.25、己方损失权重从 1.5 降到 1.0。
  3-update 门禁结果：`ret_mean -1.31 → -3.53 → -2.77`，
  `ent 0.179 → 0.106 → 0.057`，`kl 0.005 → 0.061 → 0.009`。
  相比未修复版的 `-6` 级别明显稳定，但仍未达到“不退化”的晋升线；
  checkpoint 为 `runs\native_ppo\ppo_bcppo_f0anchor_18432.pt`。

### 13.9 路线调整 rev2：LAN 对手改为公平层级指挥官（2026-10-19）

- **旧 12 类单头动作标记为 legacy**：它无法表达“哪支部队去哪个方向、
  打哪个目标、哪个队列生产什么”，继续堆 10k/阵营只会复制教师上限。
- **新主线**：`ai\docs\route-2026.md`；动作契约代码在
  `ai\env\commander_contract.py`，包含 **8 个 head**：
  `mode/group/unit_slot/target_slot/target_x/target_y/item_id/queue`。
  `unit_slot` 选己方单位，`target_slot` 选攻击目标，二者不能混用。
- **架构**：己方视野实体+空间观测 → 层级指挥官 → Native 执行器
  （寻路/移动/战斗/放置/采矿）→ 原版 LAN 玩家进程。
- **依据**：2026 OpenRA-Bot 的 D4 residual PPO 在固定四目标动作空间
  达到上限，作者明确要求新 action/observation surface；OpenRA-RL 的
  LLM baseline combat=0；ALERT 使用固定 skill harness + 语言指挥官。
- **路线修正 rev3**：先做 NativeCommanderAdapter + 同快照 mask（P0），
  再做公平己方视野观测（P1）；2k-5k 只作 BC warm start，DAgger 必须在
  晋升门禁前介入；固定开局/经济 harness 和全 mode 覆盖完成后，才把
  第一阵营扩到 10k、再谈 10 阵营约 100k；最后才启动 KL anchor +
  entropy floor 的 residual PPO。旧 `bc_f0_*` 数据只作为 legacy/教师
  数据，不作为新动作面的最终训练集。
- **P0 ✅（2026-10-19）**：`env\native_commander_adapter.py` 已实现 8-head
  mask/同快照 slot 解析/命令环翻译；离线测试通过。env127 Native 冒烟
  **300 步、reject=0、38 条命令全部被消费、errors=0**，capabilities=127，
  无新增 EXCEPT。
- **P1 ✅（基础版）**：DLL 增加 per-object `DiscoveredByCurrentPlayer/
  DiscoveredByComputer` 标志，并增加按帧慢速更新的 explored-cell 位图；
  `env\fair_observation.py` 默认 fail-closed。env127 冒烟中可见目标 49、
  known cells 462→556，仍 0 拒绝。策略不会直接读取未发现敌人。
  - 定版 DLL md5 `d10626d9…`，已部署 env0-15 + env127；总映射
    `3,951,712 B`。
- **P2 ✅（2k PoC 样本）**：`env\commander_teacher.py`、
  `env\record_commander.py`、`env\commander_observation.py`、
  `env\collect_commander_batch.py` 已完成；5 个场景（4/6/8/12 兵、
  2/1/0 难度）采到 **2650 条合法样本**，落在
  `runs\commander_f0_poc2k.npz`；追加 2000 条低兵防守样本后合并为
  `runs\commander_f0_balanced2k.npz`（**4650 条**；ATTACK 2650 /
  DEFEND 2000）。这仍不是 10k 正式数据，只证明采集、mask、场景切换和
  fair view 对齐。
- **P3 ✅ 基础模式门禁 / ⚠️ 正式数据未满**：
  `env\commander_policy.py`、`env\train_commander_bc.py`、
  `env\eval_commander_bc.py` 已跑通；4650 条样本外再加 300 条
  DAgger 纠偏，共 **4950 条**。训练后 Native 回放：
  - `units=4 / AI=2 / handicap=2`：100 步 **DEFEND=100**，group=ALL，
    reject=0；300 步同配置 **DEFEND=300**、reject=0。
  - `units=8 / AI=1 / handicap=2`：100 步 **ATTACK=100**，
    group=INFANTRY，reject=0。
  说明动作已不再固定塌缩，mode/group 能随兵力和威胁切换；但还没达到
  route 的 10k 正式数据门槛，因此不进入长 PPO。
- **P4 ⚠️ 两轮 DAgger 已跑**：`env\dagger_commander.py` 已实现；
  learner 跑 Native、教师在同一 fair 状态给纠正标签；首轮低兵 300 条，
  第二轮高兵 200 条。还需要按地图/难度分层和更多轮纠偏。

### 13.10 路线 rev3 复盘修正（2026-10-19 晚）

- **保留**：Native 执行器、己方视野、同快照 slot、8-head 兼容契约。
- **已修正**：record/eval/DAgger 统一 `units/AIPlayers/AIDifficulty/
  handicap`；观测全局特征升级 v2（旧数据训练时自动缩放）；DEFEND/
  RETREAT 目标格由 adapter 解析到最近可通行守卫格；补上 DAgger 闭环。
- **实测**：低兵配置 `DEFEND=300/300`，较高兵配置
  `ATTACK=100/100 + INFANTRY`，均 reject=0；已不是固定 ATTACK 塌缩。
- **仍未解决**：当前实际上只会 ATTACK/DEFEND 两种 mode，未覆盖
  PRODUCE/BUILD/HARVEST/RETURN/SCOUT；`target_x/target_y` 仍是两个
  独立 head，联合格合法性只能靠 dispatch 检查；没有固定开局/经济
  skill harness；数据 4950 < 10k。
- **rev3 下一步**：先做固定开局/经济 harness + mode-coverage 采集；
  契约 v2 把目标改为 joint map-cell head，并增加动作持续/重复 head；
  2 轮以上 DAgger 通过多场景门禁后才进 P5 residual PPO。
- **固定 harness 复测（2026-10-19 晚）**：新增
  `env\record_commander_harness.py`，用 `RA2Env` 执行 MCV/建筑/生产/
  placement，commander 只下高层命令。已修复 planner 完成判定（避免
  继续回退到 legacy `power-2`）：AI0 200 步测试在 step≈150 达到
  `opening_done=True`，采集 **8/8 mode**（各 11 条），但 harness 单局
  group 仍全是 ALL；group 覆盖由既有场景提供。新增
  `commander_harness_opening2.npz`（88 条），合并覆盖数据后候选集
  `commander_f0_coverage5038.npz`（5038 条）。覆盖模型暂时未通过
  P3 晋升（低兵回放仍偏 ATTACK），最佳基础 checkpoint 仍是
  `commander_bc_f0_dagger1_v2.pt`。
- **第二轮 DAgger（2026-10-20）**：从 `commander_bc_f0_dagger1_v2.pt`
  在高兵 `units=8/AI=1/handicap=2` 下纠正 200 条（教师 BUILD，
  learner ATTACK），合并为 `commander_f0_dagger2.npz`（5150 条）。
  微调模型 `commander_bc_f0_dagger2.pt` 在低兵 100 步回放为
  **BUILD=100、reject=0**，说明 DAgger 能改变 mode，但尚未证明
  策略质量；稳定基线仍保留 `commander_bc_f0_dagger1_v2.pt`。
- **rev4 契约 v2 已落盘**：`env\commander_contract_v2.py` 用 joint
  `target_cell` 替代独立 `target_x/target_y`，新增 1/4/8/16 步
  `repeat` head；`NativeCommanderAdapterV2` 已把它们翻译回现有 Native
  执行器，离线契约测试通过；`env\commander_policy_v2.py` 的 joint
  spatial cell head 也已离线形状测试通过。
- **rev4 标签修正**：`env\commander_teacher.py` 新增 `Scenario`
  和 `choose_scenario_action()`，标签改为状态条件化（低兵防守、可见
  敌人进攻、无敌人采收、载矿返回、基地威胁、生产/建造、侦察）；
  覆盖率轮换数据只用于 mask/执行器测试，不再混入 BC 晋升集。
- **当前不扩 10k**：先让 v2 policy/数据格式稳定，按 scenario 做
  held-out 评测，过门禁后才扩数据；P5 继续暂停。
- **v2 采集冒烟**：`record_commander_harness.py --contract-v2
  --scenario no_enemy_harvest` 已写出 `commander_v2_harvest_test.npz`
  （108 条，`mask_target_cell` 为 262144），格式正确；但该局仍有敌人，
  scenario teacher 全部安全回退 NOOP，因此这条不能作为 harvest 训练集。
- **v2 BC 冒烟**：`env\train_commander_bc_v2.py` 已接通 joint-cell
  coarse 64×64 loss 和 repeat loss；在 108 条 NOOP 冒烟数据上 1 epoch
  正常保存为 `runs\commander_bc_v2_smoke.pt`。这只验证训练形状，
  尚未形成有意义的 v2 策略。
- **v2 防守冒烟**：`commander_v2_defend_test.npz` 108 条全部 DEFEND、
  target_cell 有效；1 epoch 得到 `commander_bc_v2_defend_smoke.pt`。
  `eval_commander_v2.py` 50 步 Native 评估 **accepted=50、rejected=0**
  但全为 NOOP，说明 v2 闭环已通、策略质量仍未成立。
- **v2 多场景冒烟**：又采集
  `commander_v2_attack_test.npz`（120 条 ATTACK）和
  `commander_v2_produce_build_test.npz`（108 条 BUILD），合并为
  `commander_v2_scenarios_smoke.npz`（444 条）。10 epoch v2 BC
  target-cell loss 8.2→3.9，但 50 步 Native 评估仍全选 NOOP；这说明
  训练管道成立、数据量和标签质量还远不够。
- **v2 scenario context 修复**：给 444 条数据补 scenario id（DEFEND=0、
  ATTACK=1、HARVEST=2、PRODUCE_BUILD=5），v2 policy 增加 scenario
  embedding；10 epoch 后 mode loss **2.21→0.073**，说明先前 DEFEND/
  ATTACK/BUILD 的冲突标签被上下文解耦。直接提前期评测仍选 NOOP，因为
  policy 训练状态在固定 harness 完成开局之后；下一版评测也必须走固定
  harness，不能从 MCV 未展开时直接评。
- **v2 观测版本 3 修复**：发现旧 v2 数据的 `own_buildings` 特征为 0，
  与部署编码器的新建筑计数不一致；训练器对 v1/v2 旧 shard 自动从
  entity 的 building kind 重算，新采集写 `obs_version=3`。修复后
  `commander_bc_v2_scenarios_ctx_v3.pt` 在固定 harness 的低兵场景
  50 步：**accepted=50、rejected=0、commands=4，
  DEFEND=14 / NOOP=36**（repeat hold 生效）。这是 v2 首次在 Native
  回报中按场景选中 DEFEND，但还不能证明长期决策质量。

### 13.11 路线 rev5 前置改写（2026-10-21 → 10-22，三件事推翻 rev4 的前提）

rev4/rev3 的"硬门禁序列"本身不变——后一阶段能开始，靠的是**同一个 Native
构建里前一阶段的证据**，不是靠代码存在。但下面三条改写了若干条门禁的
前提，必须记在 STATUS 里，不能只留在代码注释。

- **矿车不可指挥（经济语义变了）**：矿车是零命令自循环的，买来的也一样
  （出生 mission 5→10 就自己采）。所以 `HARVEST`/`RETURN` 和一切对矿车的
  组命令不是"有用的动作"，而是**经济冻死**；执行层已封死
  （`native_commander_adapter.py` 的 `_select_units` 对包括 SLOT 在内的所有
  group mode 剔除矿车槽位）。直接后果：**rev4 标签里"无敌人采收 / 载矿返回"
  两个场景的语义作废**，13.10 的 `commander_v2_harvest_test.npz` 那 108 条
  本就只能当格式验证。`commander_fix1.npz` 里还留着 4 条陈旧 HARVEST 标签
  （4/3698 = 0.1%，已接受、不重训）。
- **`ok` ≠ 命令落地（早期数字不可当门禁证据）**：落地有阶梯
  `ok < commands>0 < 钱降 + limbo`；建筑放置只能走 gRPC，且必须跑在
  `RA2Env` 自己的 loop 上（跨 loop 要么 Queue 报错、要么静默超时，BUILD
  永远不成）。因此 13.9/13.10 里"存活 476/754/1025 步"这类数字**混着根本没
  落地的命令，跨掩码不可比**，P2/P3 那两行的通过只表示闭环通，不表示标签
  来源可信。
- **瓶颈已从"命令不落地"移到"经济与军队空转"**：target23（局部优势口袋
  `ASSAULT_CELLS=14`/`STRUCTURE_CELLS=7`）、target24（价值下限
  `ATTACK_MIN_VALUE=200`）、target25（交换比 `ATTACK_PRIZE_RATIO=0.5`）三轮
  都在修"选目标"，三道门在日志上全部兑现（target25：`bad_trade=0/115`、
  `trade_min=0.50`、`strike=115/173`），**结局一点没动**：4 臂 0 胜、
  `bld_drop=0`、`hp_drop` 只有 env1 的 344，老家在 1497–2048 决策被推平。
  死掉的臂把攻击 30/31、32/32、19/19 全花在孤立 `war_miner` 上（孤立矿车的
  口袋≈自身 1400，天然过交换比门）；唯一带着老家跑到 2450 的 env1 打的是
  `soviet_shipyard`×21，它的采购是 35 矿车 + 83 Grizzly，而死臂只有 10/11
  矿车。**打开攻击门 ≠ 突围，教师侧不该再加第四道门**（用户 2026-10-22 决定
  "收住教师"，转 BC 重训）。

当前事实基线（文件级核实，非回忆）：

- **规则知识不进张量**：读 `env/tensor_rules.full.json`（2026-10-22 17:16
  生成，配套 `env/extract_rules.py` 17:14）的是 `commander_teacher.py`、
  `extract_rules.py`、`_economy_oracle.py`、`_phase_oracle.py` 和离线测试；
  `commander_observation.py` / `fair_observation.py` 里没有
  cost/range/damage/armor 字段——造价/射程/伤害/护甲**只走掩码和标签**。
- **语料**：`runs/commander_bc2.npz` 5792 样本（10-22 03:42 采），
  `runs/commander_bc2.pt` 已训练 3 epoch。bc2 早于围城科技线
  （`build-tech`：GAAIRC→GATECH→Prism）与三道攻击门；构成为
  ATTACK 3057 (52.8%) / PRODUCE 2076 (35.8%) / DEFEND 445 / BUILD 158
  (2.7%) / DEPLOY 52 / HARVEST 4，BUILD 仍低于它自己定的 >5% 门禁。
  bc2 的逐局 npz 已不在 `runs/`，无法按结局重切，只能重采。
- **采集脚本就绪、未开**：`runs/_collect_bc3.sh`（4 臂 env1/2/3/5 × 4 局 ×
  6000 决策，判据 #90-95，时长账 20–70 分钟）。本轮按"只改文档、不开局不
  重训"没有启动。
- **内置 AI 只当对手/课程/建造先验**：`env/builtin_ai.py` 无任何代码引用
  （仅 `env/ra2_env.py:178` 的注释把它当先验来源标注），本日晚些查出并修的是
  其中两处误读键（`AutocreateTime` 是平均对局分钟数、`WarRatio` 是车厂占基地
  比例）。`ai/docs/ai-prior-table.md` §0 已把口径钉死：`AI*` 赋值行 144 行里
  **104 行是逐单位脚本标记**（`AIBasePlanningSide` 53 + `AIBuildThis` 51），
  真正的全局/半全局旋钮只有 40 行。

rev5 的下一步只有三件有价值（严格序，其余都是重复）：

1. **把规则知识喂进观测**并重训（造价/射程/伤害/护甲进张量）。
2. **重采一版干净数据**：剔除 `HARVEST`/`RETURN` 这类"不可指挥"的动作，
   掩码按净额语义，标签只用可诊断的规则老师。这是数据卫生，不是为了变强。
3. 之后才谈 **P5 残差 PPO / P6 课程与联盟**：用 `AIDifficulty` 当课程阶梯、
   按结局筛自博弈数据。

0 胜不是模仿的天花板，是归因还没走完——教师是我们自己写的规则老师，
它的标签质量本身就是被判据的对象；门禁表见 `ai/docs/route-2026.md` rev 5。
