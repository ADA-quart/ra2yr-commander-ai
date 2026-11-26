## Task 6: 重训 P5 先验并按三档 + 原生回放核对

**Files:**
- 只产出工件：`runs/commander_p5.pt`（数据源 = `runs/commander_bc3.npz`，或 Task 4 判定后的 `commander_bc3c.npz`）

- [ ] **Step 1: 训练（GPU，判据：预测模式跟住标签模式）**

```
C:\Users\Alpha\.conda\envs\ra2ai\python.exe -u env/train_commander_bc_v2.py \
  --data runs/commander_bc3.npz --out runs/commander_p5.pt \
  --no-balance --epochs 20 --lr 3e-4
```

耗时参照上一轮同档（`runs/abl3/long.log`），预计 ≤25 分钟。

- [ ] **Step 2: 离线三档评估**

用 Task 3 后的 `_abl_eval.py`；`--val` 传 in-corpus / near / held-out（held-out 由 Task 5 的 c4 提供；
若 Task 5 尚未跑完，本步骤先只报 in-corpus + near-map，并把缺档写进结论）。
通过条件：`collapse < 0.75`，`ABL_MIX` 的预测模式直方图与标签直方图逐模式差 ≤ 0.10，
`ce_mode < 0.95`。

- [ ] **Step 3: 原生回放核对（300 决策，1 个实例）**

```
C:\Users\Alpha\.conda\envs\ra2ai\python.exe -u env/eval_commander_v2.py \
  --model runs/commander_p5.pt --instance env1 --steps 300 --scenario none
```

起局前照例 md5 + 残留进程校验。读 `COMMANDER_V2_EVAL_RESULT ... modes=`（`:298-300` 已按压模式直方图）：
判据 = **不是单一模式**、`rejected == 0`、无 stale target。
注意：`accepted/rejected/commands` 只是 in-corpus 机械检查，按 rev-5 **不得**当泛化证据引用。

- [ ] **Step 4: 更新门禁状态**

`docs/route-2026.md` 的 Implementation status 表：把"Clean corpus"标为
**部分完成**（`episode_outcome` 已通、`HARVEST`/`RETURN` 已 0、target_cell 覆盖率按 #218 实测填），
并把 #220 的多样性归因结论写进去。**不要在 P5 之前恢复 #60 PPO**。

---

## 排期里唯一的真实风险：#88（规则进观测）与再采一次的诱惑

route-2026 把"Rule knowledge in the tensor"列为 P5 之前的门禁，而本计划马上要采一批新语料 ——
看起来像"要采两次"。拆开看：Task 5 的语料是**测量用**（每条件 480 条的池子，回答归因问题），
不是 P5 的晋级语料；晋级语料确实要在 #88 之后采。
更关键的是：#88 大概率**不需要重采** —— npz 存的是 `entities/grid/global_` 原始数组，
规则特征（cost/range/damage/armour）可以在 loader 侧按 `type_id` 从 `env/tensor_rules.full.json`
查表追加，`obs_version` 递增即可。
所以 #88 开工前**先做一个判据**：若规则特征能全部由"已入库数组 + 静态表"推出（不依赖额外引擎状态），
则现有与后续语料都继续可用；若推不出（例如需要逐武器字段），才允许排一次重采。
本计划不含 #88 的实现，只把这条判据钉在这里。

## 不在本计划里

* #79 ARMY_CAP / 收入档位 A/B、#48 DEPLOY+MCV 重建 —— 经济与存活线，等 #220 的结论决定优先级。
* 不确定性加权采样（用模型自身 CE 代替逆频率）作为第三条消融臂 —— 文献给的方向，
  但在 `--no-balance` 已经把 mode TOP1 从 0.002 抬到 0.550 之后，它不是当前瓶颈，不预先加。
* 非对称 critic 的合法性核对（#60 前置）—— 单独一个小任务，等 P5 先验可用再做。

## 自查（写完对照 spec 的结果）

1. **门禁覆盖**：Clean corpus → Task 1+2；Evidence standard（落地阶梯）→ 未被本计划改动，
   Task 6 Step 3 显式声明 `accepted/rejected` 不算泛化证据；Three-tier → Task 3+5+6；
   多样性归因（GameScaling 两级需求）→ Task 5 #220。#88 与 PPO 明确留给下一份计划。
2. **占位符**：无 TBD；唯一"未核实"的点是 `merge_commander` 对 `episode_outcome` 的字符串列合并形状，
   已在 Task 1 Step 4 用 `py_compile` + 现有审计分支（`:206`）覆盖，若真局报错按 `np.full(n, "unknown")`
   的同种 dtype 传即可（不猜实现，跑一次看报告）。
3. **类型一致**：`label_with_target_cell(action, mask, object_cell)` 全程同一个签名；
   `outcome_column(n, verdict)` 测试与实现同式；`cov[head] = (labelled, distinct, legal_cols)`
   与打印格式 `labelled/distinct/leg%.0f` 对齐；fine cell 一律 `y*512+x`，coarse 一律
   `(y//8)*64+(x//8)`（与 `train_commander_bc_v2.coarse_cell:66-72` 一致）。
