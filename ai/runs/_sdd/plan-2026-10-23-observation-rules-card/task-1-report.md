# Task 1 report — `grid[1]` 块内取最大 + `entity_flags` 精确入库

Plan: `ai/docs/plan-2026-10-23-observation-rules-card.md`, Task 1 only (Steps 1–7).
Tracker ids closed by this task: **#101** (grid[1] block-max), **#98** (raw flags column).
Ledger: `runs/_sdd/plan-2026-10-23-observation-rules-card/progress.md`（本 Task 的 `Task 1: complete` 行已追加到该文件；
plan Step 7 写的是上一个计划的 ledger 路径，按协调人指示以本计划的 ledger 为准）。

Status: **DONE_WITH_CONCERNS**（实现全绿；concern 见 §6/§7，均为"离线测不到"而非"测出问题"）。

---

## 1. 改了哪些文件（file-by-file）

| file | md5 | what changed |
|---|---|---|
| `C:\Projects\hsjj\ai\env\commander_observation.py` | `1d2fc899e620268077e8d09e4ab31e94` | 新增 `_resize_map_max`（plan 原文逐字实现，含 `np.maximum.reduceat` 两轴写法）；`grid[1]` 改用它（`:125`）；`grid[0]`/`grid[2]` 一字未动；实体循环外分配 `entity_flags = np.zeros((cfg.max_entities,), np.int32)`（`:70`），`entity_mask[i] = True` 之后 `entity_flags[i] = int(row[6])`（`:89`）；返回 dict 多一个键 `"entity_flags"`（`:162`） |
| `C:\Projects\hsjj\ai\env\dagger_commander.py` | `eec79074729494386420b67e70e510cc` | 新增模块级 `OBS_VERSION = 4`（`:56`，紧接 `REPEAT_MODES`）；`_dump()` 的 `obs_version` 改读该常量；`_dump()` 在 payload 之后堆叠 `entity_flags`（int32 `[n, max_entities]`，来源就是编码器输出 dict 的同一键），缺键样本按 `len(s["entities"])` 写零并打印 `DAGGER_FLAGS_MISSING <count>`，不抛异常。Task 0 的 `is_dead_label` 与其调用点保持原样（未回退任何东西） |
| `C:\Projects\hsjj\ai\env\merge_commander.py` | `5e3f2dbee2830f1a36a8c73caf4a3f02` | 各局 `entity_flags` 走既有 `np.concatenate(axis=0)` 路径；缺列的源补 `np.zeros((kept_rows, width), np.int32)` 并打印 `MERGE_FLAGS missing=<count>`（新增私有 `_flags_width(chunks)`，宽度取任一存在分片的 `shape[1]`）；合并输出的 `obs_version` 改为 `max(out_obs, shard obs_version)`，使 v4 不被压回 3 |
| `C:\Projects\hsjj\ai\env\test_obs_fairness.py` | `55e6799ef0037823b1bf742208f11445` | 新建：grid[1] 块内取最大 4 条数值断言 + `entity_flags` 逐位入库断言 + encode 接线断言 + `map_grid is None` 路径断言（真 `assert`，失败即非零退出） |
| `C:\Projects\hsjj\ai\runs\_fair_check_corpus.py` | `8029d6206b326a9ede2f0963d7e45818` | 新建：只读离线复核，`--npz`，打印 `FAIR_CHECK rows_enemy=… discovered_set=… leaked=… obs_version=…`；无 `entity_flags` 列 → `FAIR_CHECK_UNAVAILABLE npz=…` 退出 0 |

未改动（明确保持原状）：`env/train_commander_bc_v2.py`（Task 2/3 的文件；`obs_version < 3` 分支未动，实测新键不影响加载，见 §3）、`env/native_commander_adapter.py`、`env/fair_observation.py`、`env/record_commander_harness.py`、`runs/commander_bc3.npz`（md5 复核仍为 `b4f8e6a31494c67931939811668356bb`，只读、未被写回）。

`ENTITY_DIM` 保持 10，`grid` 通道数保持 4 → 策略结构与旧 checkpoint 不受影响（R30 判据）。

---

## 2. TDD 顺序与命令输出（逐条原样）

解释器统一 `/c/Users/Alpha/.conda/envs/ra2ai/python.exe`（Python 3.11, conda env `ra2ai`）。

**Step 1–2 失败先行**（实现前跑）：

```
$ /c/Users/Alpha/.conda/envs/ra2ai/python.exe env/test_obs_fairness.py
ImportError: cannot import name '_resize_map_max' from 'env.commander_observation' (C:\Projects\hsjj\ai\env\commander_observation.py)
EXIT=1
```
与 plan Step 2 的 Expected 完全一致。

**Step 4 实现后 + 既有回归**：

```
TEST_FAIRNESS centre-sample-misses   got=0.0 want=0.0 ok
TEST_FAIRNESS block-max-finds-it     got=1.0 want=1.0 ok
TEST_FAIRNESS block-max-offset       got=1.0 want=1.0 ok
TEST_FAIRNESS no-spread              got=2.0 want=2.0 ok
TEST_FAIRNESS flags=[1, 257, 0] grid1=2.0
TEST_FAIRNESS_OK n=4
EXIT=0
```

```
PYCOMPILE_OK                      # -m py_compile 五个文件全过
COMMANDER_POLICY_V2_OK 8 cell_logits 4096        (env/_commander_policy_v2_test.py, EXIT=0)
COMMANDER_POLICY_OK entity_dim (16, 10) grid (4, 64, 64) heads 8   (env/_commander_policy_test.py, EXIT=0)
TEST_DAGGER_LABEL_OK n=8                          (env/test_dagger_labels.py, EXIT=0)
FAIR_OBSERVATION_OK visible_objects=2             (env/_fair_observation_test.py, EXIT=0)
NATIVE_COMMANDER_ADAPTER_OK generation=77 calls=8 (env/_native_commander_adapter_test.py, EXIT=0)
RECORDER_PAYLOAD_TEST OK                          (python -m env._recorder_payload_test, EXIT=0)
b4f8e6a31494c67931939811668356bb *runs/commander_bc3.npz   # 只读复核，未被写
```

`env/_commander_policy_test.py` 用 32×32 地图 + `grid_size=64`，`yi` 因此**含重复下标**，正是 `reduceat` 的退化分支——它通过，说明重复下标不崩（块内单元素），plan 要求的实现原样保留。

**Step 5/6 链路验证**（一次性脚本在仓库外 `$TEMP/_t1_verify.py`，跑完已删除，含产物目录；仓库内未留任何临时文件）：

```
FAIR_CHECK rows_enemy=0 discovered_set=0 leaked=0 obs_version=4          (v4 合成局)
FAIR_CHECK_UNAVAILABLE npz=C:\Projects\hsjj\ai\runs\commander_bc3.npz    RC=0
MERGE_FLAGS missing=1
COMMANDER_MERGE_OK samples=6 dropped=0 contract=2
FAIR_CHECK rows_enemy=0 discovered_set=0 leaked=0 obs_version=4          (合并后)
MERGE_FLAGS missing=1
FAIR_CHECK rows_enemy=3 discovered_set=0 leaked=3 obs_version=4   RC=1   (混入无 flags 且有敌方行的旧局 → 假阳性，见 §6)
loaded merged.npz rows=6 / loaded a.npz rows=3 / loaded b.npz rows=3      (CommanderBCDatasetV2)
VERIFY_OK
```
断言内容：合并输出含 `entity_flags`、dtype int32、shape `(2N, max_entities)`、缺列分片确实全零、`obs_version==4`；v4（带 flags）与 v3（不带 flags）都能被 `CommanderBCDatasetV2` 加载（`allow_pickle=False`）。

---

## 3. loader（`env/train_commander_bc_v2.py`）为什么没改

`obs_version < 3` 分支（`:91-100`）原样可用：v4 文件走"不重算"路径，与 v3 一致。npz 多一个键对 `CommanderBCDatasetV2` 是惰性的（它按键显式读取），实测 v4-with-flags / v3-without-flags / 合并文件三种都加载成功（§2 最后三行）。**因此没有加任何代码**——按"scope guard: 不加 Task 1 文本之外的东西"，此处保持零改动，Task 2 再动这个文件。

---

## 4. 自查三条（协调人点名）

* **(a) `map_grid is None` 仍返回 `entity_flags`**：`entity_flags` 在实体循环里填，先于 `if map_grid is not None:` 段；测试里 `enc.encode(snap, None, …)` 断言键存在、dtype int32、非存活行全零、存活行原字不变（`[1, 257]`）。通过。
* **(b) `merge_commander.py` 遇缺列不崩**：合成缺 `entity_flags` 的分片两次（敌方行/无敌方行），合并均 `MERGE_FLAGS missing=1` + `COMMANDER_MERGE_OK`，返回码 0，零填充正确。通过。
* **(c) 新测试是真断言**：4 条数值比对（不等即 `return 1`）+ 12 条 `assert`（dtype/shape/逐位原字/None 路径），无 print-only；失败退出码非零，可直接钉进 preflight。

---

## 5. 与 plan 的偏差（每条给理由）

1. **常量名**：plan 写 `OBJECT_FLAGS_DISCOVERED`，仓库里不存在这个名字；实际单一来源是 `env/native_commander_adapter.py:80` 的 `OBJECT_DISCOVERED = 1 << 8`（`env/faststate.py:91` 的 `OBJECT_FLAGS["discovered"]` 是同位的另一写法）。按"不得重新硬编码字面量"的要求，`runs/_fair_check_corpus.py` 直接 `from env.native_commander_adapter import OBJECT_DISCOVERED`。编码器本身不需要该位（它只存原字），所以没有引入别名。
2. **plan 测试里的 `block[7, 5]` 改成 `block[5, 7]`**：fixture 是 `known[8*5+5, 8*7+4]`，注释自己写"inside coarse block (5, 7)"，numpy 行轴在前 → 块坐标就是 `(5, 7)`；plan 断言的 `(7, 5)` 与其自身 fixture 矛盾，**照抄永远不会绿**。保留 fixture 与检查名 `block-max-offset`，只把下标改对。这是 plan 的笔误，不是实现问题。
3. **`_fair_check_corpus.py` 的退出码**：plan 只规定旧语料退出 0。按 Global Constraints"离线脚本要能被 preflight 直接调用（非零退出即拦截）"与批前门禁 #4（`FAIR_CHECK … leaked=0`），`leaked>0` → 退出 1，`entities/entity_mask/entity_flags` 形状不一致 → 打印 `FAIR_CHECK_SHAPE …` 并退出 2（数据损坏与"确有泄漏"要能区分）。
4. **`merge_commander.py` 多改一行 `out_obs = max(out_obs, obs_version)`**：原代码对 contract==2 硬编码写 3，会把 v4 语料合并后标成 `obs_version=3`——版本递增就失去意义，且 #66 批前门禁要读的正是这个数。旧数据不受影响（bc3：obs 3 / contract 2 → 仍是 3，实测合并输出为 4 只因为分片本身是 4）。
5. **`entity_flags` 作为独立 int32 数组**（plan 的 Interfaces），而不是 #98  tracker 原文说的"第 11 个实体列"：这样 `ENTITY_DIM` 保持 10，旧 checkpoint 与策略结构不动（R30 判据）。plan 与 tracker 文案的差异按 plan 执行。
6. **ledger 路径**：Step 7 指向上一个计划的 `plan-2026-10-23-recorder-labels-diversity/progress.md`，按协调人给的"真实 ledger"改为本计划的 `plan-2026-10-23-observation-rules-card/progress.md`。
7. `test_obs_fairness.py` 在 plan 片段之外补了 `if __name__ == "__main__": raise SystemExit(main())`（plan 片段没写入口，缺它就退出码恒 0），并把 flags 断言按 plan Step 1 第二段的要求补进同一文件。

---

## 6. 需要 reviewer 知道的后果（都不阻塞 Task 1）

* **`global[5]`（`known_frac`）的值变了**：它现在是块内取最大后的均值（`grid[1].mean()`），系统性 ≥ 旧的 centre 采样值。这正是 R27 想要的"已知通道不再自相矛盾"，但**新旧语料的 `global[5]` 不可直接比较**，也再次说明必须靠 `obs_version` 区分。列在 Task 1 文本之外的语义后果。
* **`env/record_commander_harness.py` 不在 Task 1 的文件清单里**，它仍写 `obs_version=3`（`:211`）且不写 `entity_flags`，可它的 `grid` 来自同一个编码器 → 真用该记录器产出的语料会是"v4 的 grid[1] 值 + v3 的标号 + 无 flags 列"。FAIR_CHECK 对它报 `UNAVAILABLE`（退出 0，不误报泄漏），但公平性也就无法复验。`_collect_bc3.sh` 用的是 `env/dagger_commander.py`（`:80`/`:89`），所以 #66 重采路径不受影响；若哪天要改用 harness 记录器，需要同一批把它的 obs_version/列一起接上。
* **混采合并的假阳性**：若某一批把"有 flags 的 v4 局"和"没有 flags 的旧局"合到一起，旧局的敌方行被零填充 → FAIR_CHECK 会算成 leaked（§2 倒数第二行正是这一情形，`leaked=3`）。这是 plan 指定"补零 + 打印 `MERGE_FLAGS missing=N`"的直接后果；实际每个采集批都用同一个记录器，判据是：**看到 `MERGE_FLAGS missing>0` 就别拿 FAIR_CHECK 的 leaked 数当结论**。
* **PPO 侧**：`env/train_commander_ppo_v2.py:436-438` 把 obs dict 的每个键都拷进 transition，现在多一个 `entity_flags`（被 cast 成 float32，仅作占位）。所有读取点（`:177-181`、`:359-363`、`:575-581`）都按显式键取，行为不变；代价约 2 KB/条 transition。属惰性影响，记录备查。

---

## 7. 未能验证的（诚实清单）

1. **真实一局的 `_dump()`**：`_dump` 是 `main()` 内的闭包，离线调不动（本 Task 禁止起引擎进程）。新键的 dtype/shape 语义是用同布局的合成 npz 在 merge + loader 上验的，`_dump` 本身只有源码级检查。仓库里对 `_dump` 的既有做法是 `env/_recorder_payload_test.py` 的 `ast` 接线断言——**建议**给它补一条"`_dump` 必须把 `entity_flags` 存进 payload 且早于 `np.savez_compressed`"（与现有 `episode_outcome` 检查同构），但那是 Task 1 文件清单之外的改动，我没动它。
2. **真实地图上的 grid[1]**：只验了 512×512 合成 mask（含 8 对齐与块内单点两种情形）。真实 238×238 / 122×122 图的 `known` 通道与 `explore_rate` 统计没测——那是开批后的事。
3. **`row[6]` 里的 `discovered` 位确实由 CANON DLL 置上**：这条只有间接证据（`native_commander_adapter.py:444` 的 `require_discovered` 门 + `fair_observation.py` fail-closed + ledger R26）。Task 1 证的是"编码器原字入库、离线可复核"，第一次真值要等 #66 的 `FAIR_CHECK … leaked=0`。
4. **int32 溢出边界**：`entity_flags[i] = int(row[6])` 存进 int32；若引擎将来在第 31 位放标志，会回绕。plan 指定 int32，未改。当前观测到的位最高到 `1<<9`。
