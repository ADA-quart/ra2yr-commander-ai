# 红警 AI 训练 —— 业界做法调研与本项目适配方案

> 目标：**参考别人的算法设计，但不照搬**。
> 本文记录：谁做过类似的事、他们的设计取舍、我们打算怎么改。

---

## 1. 参考项目清单

| 项目 | 是什么 | 对我们的价值 |
|---|---|---|
| **[linether/RA2_RL](https://github.com/linether/RA2_RL)** | 同样针对尤里的复仇的 RL 环境项目（MIT，2026-09，Phase 0/1） | **最直接参考**：Gymnasium 封装、观测/动作/奖励设计、踩坑记录 |
| **[yxc20089/OpenRA-RL](https://github.com/yxc20089/OpenRA-RL)** | 基于 OpenRA 引擎的 Python RL/LLM 环境（PyPI 包，有排行榜） | **高效训练路线**：无头、可快进、可并行；训练用它，保真验证用原版 |
| **[shmocz/ra2yrcpp](https://github.com/shmocz/ra2yrcpp)** + **[pyra2yr](https://github.com/shmocz/pyra2yr)** | 原版游戏进程桥（protobuf over WebSocket） | **我们正在用的桥**（已跑通） |
| **Stable-Baselines3** | RL 算法库（PPO 等） | 训练后端 |

---

## 2. RA2_RL 的设计（值得借鉴的部分）

### 2.1 分层架构（和我们一致）
```
Training (SB3/PPO) → RA2Env (Gymnasium) → ra2yrcpp/pyra2yr → gamemd.exe
```

### 2.2 观测空间 —— **分阶段**（关键取舍）

| 阶段 | 设计 |
|---|---|
| **Phase 1（最小）** | **扁平向量**：资金、电力供给/需求、当前帧、**按单位类型聚合的己方/敌方数量**、按建筑类型聚合的己方数量、科技标志位 |
| Phase 3（扩展） | 128×128 多通道网格（地形/己方/敌方/建筑/战争迷雾）+ 实体列表 |

> **启发**：**先用扁平向量跑起来**，别一上来就上大网格。我们的 `observation.py` 已经做了 9×64×64 网格 + 10 维全局，**可以两者并存**（网格喂 CNN，全局向量喂 MLP 分支）。

### 2.3 动作空间 —— **宏观动作 + Action Masking**（最重要的借鉴点）

| 阶段 | 设计 |
|---|---|
| **Phase 1（最小）** | `Discrete(10~15)`：**建造**(电厂/矿场/兵营/重工) + **生产**(步兵/坦克) + **指令**(全军进攻/防守基地/无操作) |
| Phase 3 | 建筑放置坐标、编队选择与控制、Action Masking |

> **启发**：这比"每帧选一个单位移动到某个格子"**容易学得多**，而且**语义清晰**——"AI 决定造什么、什么时候打"。我们采用这个路线。

### 2.4 奖励函数 —— 三项加权

$$R = w_{win}\cdot R_{outcome} + w_{combat}\cdot R_{combat} + w_{eco}\cdot R_{eco}$$

| 组件 | 类型 | 定义 |
|---|---|---|
| `R_outcome` | 稀疏 | 胜利 +1 / 失败 −1 |
| `R_combat` | 稠密 | **敌方受损价值 − 己方受损价值**（按单位造价加权） |
| `R_eco` | 稠密 | **资源投入产出比；囤积未消费资金给负惩罚** |

**Curriculum**：初期稠密奖励权重大（学得快），后期逐步提高胜负奖励权重。

> **启发**："囤钱惩罚"很关键——否则 AI 学会一毛不拔。**战斗损失按造价加权**也合理（丢一个基地车 ≠ 丢一个动员兵）。

### 2.5 他们踩过的坑（我们已部分遇到）

| 坑 | 我们的状态 |
|---|---|
| ra2yrcpp 依赖 **纯净版 YR 1.001**，Ares/Phobos 会导致字段偏移错位 | ⚠️ 我们跑在 CnCNet 客户端（带 Ares/Phobos）上，**基本功能可用但有 `unknown TypeClass` 报错**。计划：训练环境另建纯净副本 |
| 无操作时一局很长（3000 tick 分不出胜负） | ✅ 我们用 `GameSpeed=0`（最快）+ 短局设置 |
| 原版游戏训练慢 | ✅ 参考他们的双轨：**快训练用 OpenRA，保真验证用原版** |
| 完整 episode 要能自动重启 | ✅ 我们的 `game_manager.py` 已实现 |

---

## 3. 我们与他们的差异（不能照搬的地方）

| 维度 | RA2_RL | **我们** |
|---|---|---|
| 硬件 | 未说明（猜测云） | **本机 Xeon + V100 16G**（本地训练） |
| 目标 | 通用 RL 研究环境 | **陪练机器人**——要打得"像人"、"有趣"，不是刷榜最优 |
| 游戏副本 | 纯净版 YR 1.001 | CnCNet 客户端（含 Ares/Phobos）+ 局域网联机能力 |
| 对手 | 内置 AI | **内置 AI + 未来局域网里的人类玩家** |
| 联机 | 未涉及 | **已跑通**（CnCNet 客户端 + 本机 tunnel） |

**结论**：**架构照抄**（Gym 接口 / 宏观动作 / 三项奖励），**实现自己写**
（我们的 `env/` 目录已有 game_manager / observation / build_bot，可直接演进）。

---

## 4. 我们的实施方案（Phase 1）

### 4.1 环境接口
```python
class RA2Env(gymnasium.Env):
    observation_space = spaces.Dict({
        "grid":   spaces.Box(0, 1, (9, 64, 64), np.float32),   # 我们的 observation.py
        "global": spaces.Box(-5, 5, (12,), np.float32),        # 金钱/电力/单位数/...
    })
    action_space = spaces.Discrete(12)   # 见 4.2
```

### 4.2 动作表（12 个宏观动作）
| # | 动作 | 实现 |
|---|---|---|
| 0 | 无操作 | — |
| 1-4 | 建造 电厂 / 矿场 / 兵营 / 重工 | `produce_and_place`（已验证 ✅） |
| 5-6 | 生产 步兵 / 坦克 | `start_production`（兵营/重工） |
| 7 | 全军进攻敌方基地 | `attack_move` 至敌方建筑坐标 |
| 8 | 全军防守基地 | `attack_move` 至建造厂 |
| 9 | 撤退回防 | 同 8，但用于低血量时 |
| 10 | 侦察 | 派最便宜的部队去未探索方向 |
| 11 | 集结待命 | `stop` / 原地 Guard |

**Action Masking**：不可用的动作（钱不够/前置建筑缺失/无可动单位）→ mask 掉。

### 4.3 奖励（照搬三项，权重自己调）
```
r = 0.02 * combat_delta          # 单位价值差（按造价）
  + 0.01 * eco_delta             # 采矿/消费
  - 0.005 * idle_money           # 囤钱惩罚
  + (1.0 / -1.0) on win/lose     # 稀疏
```

### 4.4 训练
- **算法**：SB3 PPO（`MlpPolicy` + 自定义 CNN 特征提取器处理 grid）
- **并行**：**多个游戏实例**（`spawn.ini` 用不同端口，我们的 GameManager 可扩展）
- **课程**：先打"简单 AI + 大初始资金"，再逐步收紧
- **验收**：能用 PPO 打败"简单"难度内置 AI

---

## 5. 参考链接

- RA2_RL 架构：<https://github.com/linether/RA2_RL/blob/main/docs/architecture.md>
- RA2_RL 路线图（含踩坑）：<https://github.com/linether/RA2_RL/blob/main/docs/roadmap.md>
- OpenRA-RL：<https://github.com/yxc20089/OpenRA-RL>
- SB3 PPO 文档：<https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html>
