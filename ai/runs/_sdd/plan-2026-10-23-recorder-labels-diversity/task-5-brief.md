## Task 5: 开多样性批（`runs/_ablation.sh` Phase B/C）

**Files:**
- Modify: `runs/_ablation.sh` 的 preflight 段与 header 判据段
- 其余（Phase B 采集臂、Phase C 切片与三档评估）已写好，**不动配方**

**Interfaces:**
- Consumes: Task 1/2 落定后的 `env/dagger_commander.py`
- Produces: `runs/abl/div{1,3}_{train,val}.npz`、`runs/abl/bc_div{1,3}.pt`、
  `runs/abl_diversity.log`（三档数字 + 覆盖率）

- [ ] **Step 1: preflight 加上新离线测试**

在 `runs/_ablation.sh` 现有的 `"$PY" -m env._commander_teacher_test` 同一位置后加：

```bash
"$PY" -m env._recorder_payload_test || { echo "RECORDER-TEST-FAILED-ABORT"; exit 1; }
```

并把 `py_compile` 列表补上 `env/commander_contract_v2.py`。

- [ ] **Step 2: header 追加本批判据**

```
#   217 结局入库: merge 报告里 episode_outcome 的 unknown == 0(截断局除外),
#       且 4 个条件各自 win/loss 可分。
#   218 定位有标签: label_target_cell>=0 的行数 >= 0.9 x label_target_slot>=0 的行数,
#       且 coarse 后不同值 >= 50。
#   219 数字带覆盖率: 每个进文档的 ABL_EVAL 行必须配 ABL_COV 行。
#   220 多样性归因: div3(3 条件) 在 held-out(c4 组合)上的 masked TOP1(mode) 相对
#       div1(单条件) 提升 >= 0.05, 且 in-corpus 档不回退超过 0.02 —— 才允许把
#       "加地图/难度"写进路线; 提升 < 0.02 视为"多样性也不是瓶颈", 转 #79/#48 经济线。
```

- [ ] **Step 3: 开批（无需逐次批准，判据已写明）**

预算：Phase B = 4 臂 × 2 局 × ≤4000 决策。快路（死局为主）约 22 分钟；
慢路（活到 4000）约 45 分钟。**监控按 AGENTS.md：每轮 ≤5 次检查，检查间 `Start-Sleep 300`，只读 `-Tail`。**

- [ ] **Step 4: 跑 Phase C 并读三档**

Phase C 已含 in-corpus / near-map / near-difficulty / held-out 四档评估；
按 #220 的阈值给结论，**不许把四档平均成一个数**（rev-5 门禁）。

---

