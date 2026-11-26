# 目标（权威全文）：公平的、能在局域网打赢用户的学习型指挥官

> 注册进 goal 系统的那条文本被截断了（只到"缺一不"）。本文件是完整版本，
> 后续回合应以本文件为目标定义；goal 指针指向这里。
> 建立时间：2026-10-23 02:40（用户入睡后由用户要求重建为"最开始的目标"）。

## 目标

造出一个**在原生 RA2/YR 引擎上、作为普通局域网玩家进程、以公平方式正面打赢用户**的学习型指挥官 AI。
判据不是"像会玩"，是赢。

## 非目标（不要往这些方向优化）

* 不是像素级端到端 agent；
* 不是 co-op 伴侣 / 助手 AI / 陪练脚本；
* 不是"能跑起来给人看"的演示；
* 不靠特权信息、额外资源、handicap、修改规则赢；
* 不扩老单头 12 动作面（`route-2026.md` 已将其定为 legacy baseline）。

## 公平性的可检查定义

1. 学习与部署吃**同一份观测张量与同一套动作掩码**：`env/commander_observation.py` +
   `env/fair_observation.py` + `entity_mask`，可审计，不靠构造保证；
2. 对手作为**普通 LAN 玩家进程**运行，使用与训练相同的 DLL、rules、地图文件与观测契约；
3. 不读未探索地形、不用隐藏信息，不给金钱/handicap（采集与评测默认 `--handicap 0`）；
4. 上报胜率、存活时间、非法命令数、崩溃数，而不是只报 `ret_mean`。

## 验收（三条全部满足才算达成，缺一条就不算）

1. 对 `AIDifficulty=0`（最 harsh 档）在 **6000+ 决策**的长局中**稳定取胜**（不是单局偶然）；
2. 对 `AIDifficulty=2`（mild 档）**至少 1 胜**；
3. **一局连续约 3 小时不重启**（#63），且起—打—重开—退出无进程泄漏。

难度顺序以实测为准：`2 (mild) -> 1 -> 0 (harsh)`。

## 路线位置（rev-5 硬门禁序列，不得跳门）

规则进掩码/标签 → 教师冻结 → 规则知识进观测（#88）→ 干净语料重采 → 三档验证 →
P5 先验 → P6/league（#60，需先核对"特权 critic 在我们的可观性划分下是否合法"）→ LAN 发布。

当前实测状态（2026-10-23）：`episode_outcome` 与 ATTACK 的 `target_cell` 已在记录器落地；
多样性消融批正在跑（`ai/runs/abl/ablation_20261023.log`，判据 #217–#220）；
0 胜归因已被改写四次，禁止在没有排除"配方塌陷 / 标签覆盖 / 多样性是否单独测过"之前说"模仿到顶"。

## 今晚（无追问可用）的推进路径

1. 等采集批自然结束，逐条给 #217/#218/#219/#220 判定，每条附日志测量行原文（`ABL_CRIT*`）；
2. 按判定分支：#220 PASS 才把"加地图/难度"写进 `route-2026.md`；`<0.02` 则判多样性也不是瓶颈，
   把 #79（ARMY_CAP×收入档位）/#48（DEPLOY+MCV）提为下一瓶颈，只写文档不启新引擎批；
   #218 不达标先离线诊断 slot→cell 失败构成，不为此自行重采；
3. **无条件**完成 Task 6：在 `ai/runs/commander_bc3c.npz` 上 `--no-balance --epochs 20 --lr 3e-4`
   重训 P5 先验，`ai/runs/_abl_eval.py` 三档分开报（top1 + top5 + `ABL_COV` + 塌缩度），
   验收线 `collapse < 0.75`、逐模式直方图差 `<= 0.10`、`ce_mode < 0.95`；
4. 采集批彻底退出后，跑**一次** 300 决策原生回放核对（`env/eval_commander_v2.py --instance env1
   --steps 300 --scenario none`）：判据 = 不是单一模式、`rejected == 0`、无 stale target；
   `accepted/rejected/commands` 只是机械检查，**不得**当泛化证据引用；
5. `route-2026.md` 的 Implementation status：Clean corpus 标"部分完成"（outcome 已通、
   HARVEST/RETURN 已 0、target_cell 覆盖率按 #218 实测填），并落 #220 的归因结论；
6. #88 开工前先做那条判据：规则特征若能全部由"已入库数组 + `tensor_rules.full.json` 静态表"
   推出（loader 侧加列 + `obs_version` 递增），则不需要重采；推不出才允许排一次重采。

## 硬约束（全程有效）

* 采集批在跑时 `ai/env/*.py` 只读；
* 解释器只用 `C:\Users\Alpha\.conda\envs\ra2ai\python.exe`（默认 `C:\Python314` 缺 `ra2yrproto`，会秒退伪装成引擎故障）；
* 起局前校验各实例 `libra2yrcpp.dll` md5 == `406943897aba300b8f0ad354eca653e3`，且 `gamemd-spawn-ra2yrcpp` 残留进程数为 0；
* `ai/runs/commander_bc3.npz` 只读（md5 `b4f8e6a31494c67931939811668356bb`）；任何 npz 读取禁止 `allow_pickle=True`；
* `GameSpeed=1`；不为了保活/演示/留个可看的局面凭空起局；用户说"暂停/停止"后不得自行重开；
* 不启动 PPO（#60 等 P5 验收 + 特权 critic 合法性核对）；
* 防死循环：同一命令/同一工具调用最多 2 次，第二次返回相同即停并给结论；空输出是有效答案；
  连续 3 次相同输出 = 卡住，停下写"已完成 / 卡在哪 / 需要什么"；
* 监控：单轮 ≤5 次检查，检查之间用一条 `Start-Sleep -Seconds 300`，禁止 5~10 秒短轮询，日志只用 `-Tail`，不全量读 `runs/*.out.log`；
* 凡涉及"原版内容 vs mod 原创 vs 其他 C&C 作品"的事实结论必须联网核实并附可点击链接，查不到就写"未核实"；
* 论文引用必须先按 arXiv id 取到标题/摘要才能进文档，只拿到标题的标"正文未读"且不得作为任务依据；
* 遇不可逆操作、需要杀游戏进程、或某条路径只能靠猜：停止该分支，把状态写进台账
  `ai/runs/_sdd/plan-2026-10-23-recorder-labels-diversity/progress.md`，不自行扩大范围。

## 交付物（醒来能看到的东西）

四条判据判定（附测量行原文）、P5 三档数字（top1/top5/覆盖率/塌缩度）、原生回放是否落地、
最终复核遗留 findings 清单，以及"距离验收三条还差哪几步"的一句话结论。
