# RA2 原生训练课程（固定口径）

目标：4 worker ×4 env（16 games）先稳定采样，再逐档增加压力。每一档只改变一个主要变量，避免“地图、阵营、难度、超级武器一起变”导致无法归因。

## 1. 档位

| 档位 | episode-max | 超级武器 | 箱子 | 短局 | HouseHandicaps | AIDifficulty | 地图/阵营 |
|---|---:|---:|---:|---:|---:|---:|---|
| `basic` | 1500 | 关 | 关 | 开 | `2`（AI 约 20k） | `2` | 固定 `arctic_circle`；玩家 `Side=1`，AI `Multi2=6` |
| `mid` | 2000 | 开 | 关 | 开 | `1` | `2` | 先固定；稳定后启用 2 图轮换 |
| `hard` | 3000 | 开 | 开 | 开 | `0`（AI 约 100k） | `2` | 3+ 图轮换 + 多阵营配对 |

固定项：`AIPlayers=1`、`UnitCount=12`、`Credits=20000`、`GameSpeed=1`、`ShortGame=True`、`SkipScore=yes`、`MCVRedeploy=True`、`Bases=Yes`。`AIDifficulty` 暂不随档位变化，避免和 `HouseHandicaps` 混在一起归因；`episode-max` 是训练地平线，不代表游戏模式。

## 2. 升档判据

以“新增 env-steps”计数，不按墙钟时间：

- `basic → mid`：新增至少 **100k steps**（16 env ×128 steps ≈ 49 updates），且训练稳定；固定评测 20 局胜率 **≥30%** 或平均存活长度连续两个评测周期上升。
- `mid → hard`：再新增至少 **150k steps**，固定评测胜率 **≥50%**。
- `hard`：继续训练到固定评测胜率 **≥60%** 或连续 100k steps 无提升；不要仅因“时间到了”升档。

稳定性硬门槛（任一不满足则停留在当前档）：4/4 worker 正常、16/16 games 在线、无 Traceback/OOM、checkpoint 连续、fallback 不超过近期 episode 的 10%。

## 3. 地图与阵营

- `basic`：固定地图、固定国家，先让策略学会完整对局；`episode-max=1500`。2026-10-18 诊断中 300 步只有 timeout，1500 步下两局分别在 810/1442 步真实战败，因此 300 步不能作为 basic 训练地平线。
- `mid`：地图池先用 `arctic_circle` / `dry_heat`，每 N 局覆盖各实例的 `spawnmap.ini`；阵营仍固定。已验证 `spawnmap.ini` 可在 in-place 换局时热换（7/7 次，bounds 237↔121）。
- `hard`：地图池扩到 3-5 张，玩家/AI 国家按配对池轮换。`spawn.ini` 的阵营改动还没有“in-place 热换”证据，优先用整进程重启；不要假设它和 `spawnmap.ini` 一样能热切换。

## 4. 升档操作

1. 停掉训练和全部游戏进程，确认 `train=0 games=0`。
2. 备份当前 `instances/envN/spawn.ini`、`spawnmap.ini`、`ra2yrcpp.json`。
3. 统一配置：`python env\normalize_instance_configs.py --profile mid`（或 `basic`/`hard`）。
4. 地图轮换尚未接入当前 `ppo_train_multi_mp.py`；在接入前保持固定 `spawnmap.ini`。
5. 从最新检查点以 **4 worker ×4 env** 起新 run；日志和检查点换新 tag，不在同一 run 混档。
6. 先跑 8-10 个 update 做 smoke，确认 16/16 games、4/4 workers、无 fallback 风暴，再转长训。

## 5. 已落地的工具

- `env\normalize_instance_configs.py --profile basic|mid|hard`：统一 env0-15 的训练口径、端口、GameID、地图和 profile 标记。
- `make_spawn_ini.py --superweapons on|off --short-game on|off --crates on|off`：生成单实例 spawn.ini 时暴露遭遇战开关。
- 当前 `long4x4` 基线使用 **basic**；后续不要直接手改某一个 env，否则会重新引入口径漂移。

## 6. P3.6 终局换局修复

`GameLoopBegin` defeat 检测 + 5 秒等待曾通过 8-update 小样本，但长训 soak 失败：longbasic5 的 27 updates 出现 **26 fallback、13 retry、1 partial**（8 次 loss）。该方案仍是竞态猜测，不能算稳定；训练已停，**P3.6 仍需确定性修复**，在 20+ 次 loss/连续换局 0 fallback 前不得升 mid。

旧方案（只放宽 timeout、只在 `ExitGameLoop` 重启、固定 sleep 窗口）都不够：终局请求存在竞态，且服务清理后 WebSocket 可能不恢复。worker 的单次 in-place 重试保留作兜底，不再作为主修复。

当前新方案（P3.6-auto，单实例 soak 已通过）：DLL 在 defeat/winner 时发布 faststate 的 `terminal_seq`，并直接执行同线程 in-place restart；timeout 走共享内存 `request_seq`。Python 只读终局世代判断 loss/win，`reset_inplace` 等 `restart_seq`、`restart_pending` 清除与新局帧。单实例 `--losses 20` 结果：**20 loss、2 timeout、0 fallback、3 次计划内进程回收、最大换局 15.1s**；下一步是 16 games soak，未过前仍保持停机。

## 7. 2026-10-18 评测结论：basic 地平线必须覆盖真实终局

`ppo_longbasic8_675775.pt` 在固定 basic 20 局、`episode-max=300` 下得到
**20 timeout / 0 win / 0 loss**。训练日志同样显示 episode 全是 timeout，
`ret_mean` 长期约 `-3 ~ -4.7`，价值损失接近 0。

延长到 `episode-max=1500` 后，2 局分别在 **810 / 1442 步真实战败**：

- 动作统计以 `NOOP` 为主，第一局 `ATTACK=402, NOOP=408`，第二局
  `ATTACK=114, NOOP=1328`。
- 局末玩家 HP=0、建筑=0，敌方 HP 仍约 19k-24k，说明问题不是换局，
  而是 300 步没有胜负样本，策略只学会了被动存活。
- 20k 初始资金若套用旧的 8k idle 门槛，会从第一步起持续吃惩罚；
  1500 步累计可主导回报。现已将 idle 门槛提高到 30k，并降低缩放、
  设上限，避免压过战斗与终局奖励。
- `find_type()` 曾把阵营前缀套到单位类型上，导致 `G.I.`、
  `Grizzly Battle Tank`、`Chrono Miner` 全部查不到；建筑能建、单位永远
  不生产。现在只对 BuildingType 应用阵营前缀，生产周期也包含步兵。
  旧 checkpoint 来自该坏环境，下一轮必须从零起新 run，不做 warm-start。
- 单位正则同时改为锚定真实名称，避免命中 `Chrono Miner(noback)` 等内部
  变体；`place_pending` 放宽到 15×15、12 次真实放置尝试。600 步 NOOP
  验收已确认步兵/矿车/坦克都能 `code=0`，且重工正常落地。

因此后续 basic 训练使用 **1500 步**；训练稳定并重新评测后，才讨论升 mid。
