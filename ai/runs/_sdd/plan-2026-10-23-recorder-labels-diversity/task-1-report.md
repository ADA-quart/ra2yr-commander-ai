# Task 1 报告：记录器写入真 `episode_outcome`

- **Plan:** `plan-2026-10-23-recorder-labels-diversity`
- **Brief:** `task-1-brief.md`
- **Status:** DONE
- **Date:** 2026-10-23
- **Commits:** 无（`C:\Projects\hsjj` 不是 git 仓库，任务卡明确要求不跑任何 git 命令）

## 1. 实现内容

两处改动，全部使用 brief 原文代码，逐字照抄，无改写、无扩展。

### 1.1 新建 `C:\Projects\hsjj\ai\env\_recorder_payload_test.py`

brief Step 1 的完整代码：模块 docstring + `outcome_column()` + `main()` 四条断言
（`win` / `loss` / `-` / `stall`）+ `RECORDER_PAYLOAD_TEST OK` + `raise SystemExit(main())`。
29 行，只 import `numpy`，不碰引擎栈（按裁决 R5：测试与记录器共用同一表达式，
副本是刻意的，因为 `dagger_commander.py` 会 import `pyra2yr`/gRPC/torch，离线测试导不动）。

### 1.2 修改 `C:\Projects\hsjj\ai\env\dagger_commander.py`

改动共 2 个 hunk、+11 行，无删除行：

1. **模块级 `outcome_column()`，`:72-74`**（紧挨 `teacher_to_v2`，`:57-69` 之后，
   `async def main()` 之前）—— brief Step 3 的第二段代码，一字不差。
   `import numpy as np` 已在 `:19`，不需要新 import。
2. **`_dump()` 里写入列，`:308-313`** —— 插在 `payload = {...}` 字面量结束（`:307` 的 `}`）
   之后、`for i, name in enumerate(HEADS):`（`:314`）之前，brief Step 3 第一段代码原样插入：

   ```python
               payload["episode_outcome"] = outcome_column(
                   len(samples), term_verdict)
   ```

   缩进 12 空格，与 `_dump()` 体内其余语句一致。

未新增 `episode_return`（brief 硬边界：记录器里没有 reward 流）；未动
`merge_commander.py`（只做 `py_compile` 校验）；未加依赖 / CLI 参数 / 重构。

## 2. 命令与真实输出

全部用指定解释器 `C:\Users\Alpha\.conda\envs\ra2ai\python.exe`，
工作目录 `C:\Projects\hsjj\ai`（`python -m env._recorder_payload_test` 才能解析；
`env/` 无 `__init__.py`，靠命名空间包解析，与同目录 29 个 `_xxx_test.py` 一致）。

### Step 2（接线前跑测试）

```
$ cd /c/Projects/hsjj/ai && C:/Users/Alpha/.conda/envs/ra2ai/python.exe -m env._recorder_payload_test
RECORDER_PAYLOAD_TEST OK
exit=0
```

**这一步按裁决 R6 是"基线"，不是 RED**：被测表达式在 Step 1 就同时写进了测试文件，
接线前必然通过。它证明的是表达式本身的正确性（尤其是 `-`/`stall` 必须保持 `unknown`
这条"不许猜"的约束），不证明记录器已经接上——后者由 Step 4 + 下面的第 3 节证明。
没有为了凑 TDD 仪式去编一个假失败测试。

### Step 4（静态校验，brief 原命令）

```
$ cd /c/Projects/hsjj/ai && C:/Users/Alpha/.conda/envs/ra2ai/python.exe -m py_compile env/dagger_commander.py env/merge_commander.py && C:/Users/Alpha/.conda/envs/ra2ai/python.exe -m env._recorder_payload_test
RECORDER_PAYLOAD_TEST OK
exit=0
```

`py_compile` 无输出（= 编译通过，符合 brief 的 Expected），测试 `OK`，退出码 0。

## 3. 自查：额外验证与结论

用一段一次性 inline 脚本（只在 `%TEMP%` 建临时 npz，**未在仓库留下任何文件**）验了
brief 的 dtype 硬约束和闭包重贴语义：

```
verdict=win     dtype=<U3   object=False
verdict=loss    dtype=<U4   object=False
verdict=unknown dtype=<U7   object=False
verdict=-       dtype=<U7   object=False
restamped rows=500 uniq=['win'] dtype=<U3
```

逐条自查结论：

1. **R3 已实测确认**：brief 的 Interfaces 行写 `<U5` 确实是文档笔误——真实宽度按取值浮动
   （`<U3` / `<U4` / `<U7`）。真正的约束是"定宽 unicode、绝不能 object"，已满足；
   按裁决没有加 `dtype=` 去强行凑宽度。`np.load(..., allow_pickle=False)` 读取成功，
   下游 `CommanderBCDatasetV2` 不会被逼开 `allow_pickle`。
2. **闭包时机正确**（这是本改动的核心机制）：`_dump()` 每次从 `samples` 整体重建 payload，
   并且 `term_verdict` 是 `main()` 的局部变量、被 `_dump` 作为闭包自由变量读取（`_dump`
   内不对它赋值，所以不需要 `nonlocal`），语言层面保证读到调用时的最新值。因此
   终局边之后那次落盘会把之前所有行一起重贴成 `win`/`loss`。上面 `restamped rows=500`
   那行就是这个行为的实证。落盘点：`:678`（每 200 决策的 checkpoint）与 `:693`（循环后收尾），
   两处都在 `term_verdict` 初始化 `:283` 之后。
3. **不会跨局贴错标签**（本来准备报 concern，查完排除）：担心的是"一局内引擎重启后，
   新局的行被上一局的 verdict 贴上"。实读代码：`samples = []` 只出现在 `:128`（循环前，
   全程不清空），而 `DAGGER_RESTART`（`:362`，帧号回退）与 `DAGGER_DEAD_INSTANCE`
   （`:378`，stall>=25）两条路径都立刻 `break` 出循环（`:366` / `:381`），随后只有收尾那一次
   `_dump()`。所以一个 npz 永远不会跨两场对局累积样本，不存在污染。
4. **下游消费方安全**（全仓 grep `episode_outcome`）：
   - `env/merge_commander.py:35` 在 `DEFAULT_FILLS` 里，但填充只在"该 shard 缺这一列"时触发
     （`:169-176`：`chunks` 只对实际存在的键建行，`_fill_default` 仅补 `value is None` 的
     shard 索引）→ 现在列真实存在，值原样透传，`:206-209` 的审计分支直接给出 win/loss 计数。
   - `env/train_commander_bc_v2.py:119-120` 用 `"episode_outcome" in data.files` 守卫，
     `select(keep)` / `--win-only` / `--drop-died` 立刻可用。
   - **既有先例**：`env/record_commander_harness.py:224` 早就在用
     `np.full(len(samples), outcome)` 写同一列——本任务把 v2 DAgger 记录器补齐，
     两个记录器的列形状/dtype 从此一致。
5. **范围与卫生**：只碰了允许的两个文件（`dagger_commander.py` 改、`_recorder_payload_test.py`
   新建）；测试纯离线、无引擎依赖、无 sleep、无残留进程；`py_compile` 在 `env/__pycache__`
   留下 `.pyc`，属正常构建产物，非源码改动。
6. **没有过度建造**：Task 2 的 ATTACK `target_cell` 一点没碰（#91 仍 pending）；
   没加 `episode_return`；没加 flag；没重构；没"顺手"改 `merge_commander.py`。
   代码风格：新增行最长 83 列，该文件本来已有 42 行超 79 列（`:23`/`:25`/`:38`/`:102` 等），
   且仓库无 `pyproject.toml`/`setup.cfg`/`.flake8`/`ruff.toml`，不构成新违例。

## 4. Step 5 记账（判据 #217）

#217 原文（`task-5-brief.md:25`）：
`217 结局入库: merge 报告里 episode_outcome 的 unknown == 0(截断局除外), 且 4 个条件各自 win/loss 可分。`

- **本任务的交付**：记录器已在 `_dump()` 写入 `episode_outcome`，取值 `win|loss|unknown`，
  每行一个，来自 DLL 在终局边给出的 `term_verdict`（`:337` `kind == 2 → win`，否则 `loss`；
  从未到达终局边则保持 `-` → `unknown`，不猜）。
- **判据的落点不在本任务**：#217 是一个"合并报告"级别的判据，只能在下一批（Task 5）
  用新记录器采完并 `merge_commander.py` 合并后测量。届时验收条件：
  1. merge 报告 `episode_outcome` 段里 `unknown` 计数 **= 0**；
  2. `win|loss` 覆盖每局的全部行（因为 `_dump` 每次整体重建，终局边之后的落盘会把
     终局边之前写的行一起重贴，所以"部分行 unknown"只可能出现在整局 unknown 的情况）；
  3. 若某局被截断（rc=5/6 重试、200 行就停的 env3 ep4 那类分片、stall/restart 提前 break），
     该局**允许**整段 `unknown`，但必须在结论里点名是哪一局哪一分片——不许含糊过去。
- **给 Task 5 的必要条件（重要）**：一个批次的 shard 必须**全部**由修好的记录器采集。
  旧 shard（本次改动之前采的）没有这一列，`merge_commander` 会按 `DEFAULT_FILLS` 给它们
  填 `unknown`，#217 就必然不达标。混批（新旧同批）请直接把 unknown 归因到旧 shard 并点名，
  不要当成"结局判定坏了"。

## 5. 遗留 / 关注点

1. **列的值目前只能到"整局一个 verdict"粒度**：`term_verdict` 是标量，一局内所有行同标签。
   这是 brief 的设计（一列一 verdict），不是缺陷；若以后要按段区分，需要行级 timestamp 化，
   超出本任务范围。
2. **`--drop-died` / `--win-only` 的实际收益要等 Task 5 的批**：现在列有了，但当前语料
   （4090 行）仍是 `unknown` 填充，因为那些 shard 是修之前采的。不要用旧语料去验 #217。
3. **`episode_return` 仍然缺失，`--min-return` 仍然不可用**（brief 明确要求）：
   `merge_commander._fill_default("episode_return")` 继续填 `NaN`。这一列要等真有 reward 定义，
   用 `money` 之类代理填会让 `--min-return` 语义变成猜谜。
4. **未做真局验证**：本任务的验证面是静态编译 + 离线表达式测试 + 代码路径推演。
   `dagger_commander.py` 导入引擎栈（`pyra2yr`/gRPC/torch），离线跑不动，也不该为一个
   三行改动单开一局去"演示"。真局证据由 Task 5 采集批自然产生（届时看 merge 审计即可）。

---

# Task 1 修复报告（round 1 / 5，2026-10-23）

- **修复范围**：只改 `C:\Projects\hsjj\ai\env\_recorder_payload_test.py`（31 行 → 164 行，
  LF，唯一超 79 列的是 brief 原文 docstring 第 6 行 80 列，与上一轮一致未动）。
  `env/dagger_commander.py` **一行未动**：收尾复核 md5 = `5e39d5d234f2b4db717c7dbae09c1533`，
  `outcome_column`（`:72-74`）与 `_dump()` 写入（`:312-313`）两处 hunk 原样在位，
  `py_compile` 通过。`env/collect_commander_batch.py` / `env/merge_commander.py` 属
  finding 3，不归本修复，未触碰。
- **裁决**：控制器已撤销"副本可接受"的裁决（前提是"离线导不动"，评审实测为伪）；
  本轮按评审方向执行。

## F1 测试改为验"出厂代码"而不是副本

1. **删掉本地 `outcome_column` 副本**，改成 import 生产实现，并沿用同目录
   `env/_commander_contract_v2_test.py:9-16` 的头（`AI = Path(__file__).resolve().parents[1]`
   + `sys.path.insert(0, str(AI))` + `# noqa: E402`）：

   ```python
   AI = Path(__file__).resolve().parents[1]
   sys.path.insert(0, str(AI))

   from env.dagger_commander import outcome_column  # noqa: E402
   ```

   好处：`-m` 之外（直接 `python env/_recorder_payload_test.py`、任意 CWD）也能解析，
   实测从 `C:\Users\Alpha` 直接执行脚本文件同样 OK。

2. **接线断言 `recorder_wiring_error(text)`（`ast` 静态检查，不需要引擎/对局）**。
   `_dump()` 是 `main()` 里的闭包、离开活对局跑不起来，所以检查语义而不是跑函数：
   - 必须存在名为 `_dump` 的函数（没了 → `AssertionError`）；
   - `_dump` 体内必须有键恰为 `"episode_outcome"` 的写入（`payload[...] = ...`
     与 dict 字面量条目两种写法都接受，reformat 不会误报）；
   - 写入的值必须是 **调用 `outcome_column`**（换成内联 `np.full(...)` 也算失败——
     那会丢掉 `-`→`unknown` 的判定）；
   - 第 1 参必须含 `len(` 和 `samples`，第 2 参必须是 `term_verdict`
     （支持位置参数与 `n=`/`verdict=` 关键字两种写法）；
   - 写入的行号必须早于 `np.savez_compressed(...)`（写在 save 之后 = 落不到文件）。

   函数签名收 **源码文本**（`main()` 传 `RECORDER.read_text(...)`），所以"删掉写入会不会红"
   可以在内存/临时副本上证，不需要动出厂文件。

## F2 dtype 护栏（Minor 2）

`check_dtype()` 对 `win` 与 `unknown`（`"-"`）两条分支都断言 `arr.dtype.kind == "U"`，
并额外做一次 `np.savez_compressed` → `np.load(..., allow_pickle=False)` 内存往返，
把这条硬约束的**理由**也钉住（object 列在这一步会直接炸，而不是静默逼下游开 pickle）。
docstring 写清：语料处处 `allow_pickle=False`，object dtype 等于给数据文件开反序列化执行面。

## 实测：import 代价与副作用（决定能否当 pre-batch 门）

探针（临时脚本，跑完已删）在 `C:\Projects\hsjj\ai` 用 ra2ai 解释器 import
`env.dagger_commander`，冷启动与热启动各一次，两次结果一致：

```
IMPORT_SECONDS 5.77        # 热 5.75，差不到 0.03 s：耗时几乎全是 torch
CAPTURED_OUTPUT_BYTES 0    # stdout+stderr 都被劫持计数过：0 字节噪声
ENV_ADDED ['PYGAME_HIDE_SUPPORT_PROMPT', 'RA2YRCPP_FASTBRIDGE',
           'RA2YRCPP_FASTCMD', 'RA2YRCPP_POC_SAVELOAD']
HEAVY_PRESENT ['torch', 'pyra2yr', 'ra2yrproto', 'gymnasium']
MAIN_IS_COROUTINE <class 'function'>     # 没有被执行；只是定义
```

- **无副作用风险**：模块级可执行语句只有 `sys.path.insert` 与三条
  `os.environ.setdefault("RA2YRCPP_*")`（`PYGAME_HIDE_SUPPORT_PROMPT` 来自 gymnasium）。
  全 process-local、`setdefault` 不覆盖已有值、不写盘。`pyra2yr` 只在 `main()` 里
  懒 import（`:133`），import 阶段不开端口、不起进程、不连 gRPC、无 sleep。
- **代价 ~6 s**：`_ablation.sh:38` 已 `cd /c/Projects/hsjj/ai`，门只在 Phase B preflight
  跑一次，相对"起 4 个对局 + 每局 4000 决策"是零头；可接受。
- **失败模式**：若哪天 torch/gRPC 装了坏的，门会以 ImportError 非零退出**响着失败**，
  而不是像副本那样静默绿——这正是门的正确行为。

## 跑过的测试与真实输出

```
$ cd /c/Projects/hsjj/ai && C:/Users/Alpha/.conda/envs/ra2ai/python.exe -m py_compile env/dagger_commander.py env/merge_commander.py; echo "py_compile exit=$?"; C:/Users/Alpha/.conda/envs/ra2ai/python.exe -m env._recorder_payload_test; echo "test exit=$?"
py_compile exit=0
RECORDER_PAYLOAD_TEST OK
test exit=0
```

```
$ time C:/Users/Alpha/.conda/envs/ra2ai/python.exe -m env._recorder_payload_test
RECORDER_PAYLOAD_TEST OK
real    0m6.845s
```

输出卫生：`stdout_bytes=26 stderr_bytes=0`（就是 `RECORDER_PAYLOAD_TEST OK\n` 一行）。
`real 6.845s` 是 import 的代价，见上节。

## 接线断言"会红"的证明（出厂文件未被改动）

对出厂源码做**内存变异**（`SRC.replace(...)` 后喂给 `recorder_wiring_error`），
基线返回 `None`，八种变异返回：

```
baseline (shipped file)            -> None
1 write deleted                    -> _dump() never stores payload['episode_outcome']
2 key misspelled                   -> _dump() never stores payload['episode_outcome']
3 verdict hardcoded                -> payload['episode_outcome'] verdict at line 312 is '"win"', not term_verdict
4 row count constant               -> payload['episode_outcome'] row count at line 312 is '512', not len(samples)
5 inline np.full (no helper)       -> payload['episode_outcome'] at line 312 is built by full(), not outcome_column()
6 outcome_column renamed           -> payload['episode_outcome'] at line 312 is built by outcome_row(), not outcome_column()
7 write moved after save           -> payload['episode_outcome'] is written after np.savez_compressed(), so it never reaches the file
8 whole _dump renamed              -> AssertionError: dagger_commander.py no longer defines _dump()
DTYPE fixed-width U (shipped)        kind=U -> loads fine, dtype=<U3
DTYPE object (the forbidden build)   kind=O -> ValueError: Object arrays cannot be loaded when allow_pickle=False
```

再跑一次**端到端**负证明：把去掉 `:312-313` 两行的记录器源码写进 `%TEMP%` 临时副本，
把 `t.RECORDER` 指过去再调出厂 `main()`：

```
shipped recorder md5 untouched: 5e39d5d234f2b4db717c7dbae09c1533
FAILED AS EXPECTED (exit path=AssertionError)
  message: _dump() never stores payload['episode_outcome']
  File "C:\Projects\hsjj\ai\env\_recorder_payload_test.py", line 158, in main
    assert error is None, error
AssertionError: _dump() never stores payload['episode_outcome']
python exit was 1
restored -> C:\Projects\hsjj\ai\env\dagger_commander.py main() again: 0   # RECORDER_PAYLOAD_TEST OK
```

即：删掉记录器的 payload 写入 → 门退出码 1（`_ablation.sh` 里就会打
`RECORDER-TEST-FAILED-ABORT` 并中止），不是"照样绿"。临时副本与探针脚本已删除，
仓库里除 `env/__pycache__/*.pyc` 外无残留。

## 给 Task 2 的接缝

`main()` 现在是三行顺序调用（`check_values()` / `check_dtype()` /
`recorder_wiring_error(...)` 断言），Task 2 的四个 `label_with_target_cell` 用例
（计划原文是 `test_*` 函数 + 顶部 `from env.commander_contract_v2 import ...`）
只需各自加一个函数名进 `main()`，不会撞车。本轮**没有**提前写 Task 2 的内容（#91 仍 pending）。

## 遗留/风险（本轮新增部分）

1. 接线检查读的是**闭包里的变量名** `samples` / `term_verdict`。若将来把样本列表改名
   （`dagger_commander.py:128`）或把 verdict 拆成行级时间戳，门会红，需要人来看一眼
   再同步测试——这是刻意的：那种改动本来就要重新确认结局列的语义。
2. `check_values()` 现在验的是出厂实现，Step 1/Step 2 的"表达式基线"与 Step 3 的接线
   不再是两份代码的巧合一致，而是同一份代码 + 一条写入门。#217 的回归面到此为止，
   真局证据仍要等 Task 5 的批。
3. 门多花约 6 s（torch import）。若以后想把 preflight 压到秒级，正确做法是把
   `outcome_column` 下沉到零依赖模块（如 `commander_contract_v2`），不是回到副本。

