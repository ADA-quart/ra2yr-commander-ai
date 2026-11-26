# Task 5b report — `runs/_ablation.sh` script-preparation half

STATUS: **DONE_WITH_CONCERNS** (the edits are complete and verified offline; the concerns are
(a) two premises in `task-5-brief.md` that are false about this script as it actually is, and
(b) one artifact-management mistake I made with the `_diff.sh` snapshot — disclosed below, not hidden).

Scope respected: only `runs/_ablation.sh` was edited. No `runs/_ablation.sh` execution, no engine
process, no collection batch, no training. `bash -n` + extracted-region dry-runs + synthetic
corpora in the OS temp dir were the substitutes.

---

## 1. Regions changed (5 hunks, all intended)

| # | Region | What landed |
|---|--------|-------------|
| 1 | header comment, after the #210 line (base l.34-40 → new l.37-52) | criteria block `#217-220` with the controller's **rebased** numbers, incl. `0.85` and the note that the brief's `0.9` is void; one line stating the preflight gate is now a hard `exit 1` |
| 2 | after `===== ABLATION START` (new l.69-84) | the criteria are **printed** into the log (`cat <<'CRIT'`), each line naming its own measurement row (`ABL_CRIT217..220`) — comments never reach the artifact |
| 3 | Phase A3 (new l.112-116) | `COV` added to the eval grep; `ABL_CRIT219 phase=A eval_lines=/cov_lines=/verdict=` |
| 4 | Phase B1 preflight (new l.120-146) | offline gates first; per-check flags `MD5_FAIL/GAMEMD_FAIL/COMPILE_FAIL`; a distinct `PREFCHECK-n-…-FAILED` line per failure; hard `exit 1` before any launch; `PREFLIGHT-OK` line on success |
| 5 | Phase B2 merge echo (new l.188) | `merge_$n via=env/merge_commander.py … report=…` so the log proves which merger produced the corpus |
| 6 | Phase B hygiene python heredoc (new l.190-262) | `ABL_CRIT217` (unknown-row count + which episodes) and `ABL_CRIT218` (cell/slot coverage ratio + coarse distinct) per condition npz; the existing `ABL_HYGIENE` line is byte-unchanged |
| 7 | Phase C3 eval + new C4 verdict (new l.285-318) | extra `--val bc3-before=runs/commander_bc3.npz`; `COV` in the eval grep; `ABL_CRIT219 phase=C`; `top1m()` helper; `ABL_CRIT220` with held-out delta, in-corpus delta and a three-way verdict |
| 8 | roll-up (new l.323-330) | `COV` in both remaining greps; tier section renamed away from "three tiers"; a recap pointer telling the reader to `grep ABL_CRIT` |

Interpreter unchanged: `PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe` (conda `ra2ai`, not
`C:\Python314`) — every new gate reuses `"$PY"`.

## 2. Exact command lines added

Preflight gate (all four abort lines, in file order):

```bash
"$PY" -m env._commander_teacher_test || { echo "TEACHER-TEST-FAILED-ABORT"; exit 1; }
"$PY" -m env._recorder_payload_test || { echo "RECORDER-TEST-FAILED-ABORT"; exit 1; }
"$PY" -m py_compile env/dagger_commander.py env/commander_teacher.py \
  env/native_commander_adapter.py env/merge_commander.py \
  env/commander_contract_v2.py env/_recorder_payload_test.py || COMPILE_FAIL=1
[ "$FAIL" -eq 0 ] || { echo "PHASE-B-PREFLIGHT-FAILED: 不启动对局，只交 A 的结论 (failed_checks=$FAIL)"; exit 1; }
```

The recorder line is the binding item's text verbatim. The teacher line was **added by me** because
the brief assumed it already existed and it does not (see §5). The process-residue check keeps the
script's existing call, tightened from `[ "${N:-9}" -eq 0 ]` (arithmetic, errors on non-numeric
output) to a string compare `[ "x${N:-9}" = "x0" ]`, and now sets its own flag instead of the shared
`FAIL`; it only reports and aborts — it never kills anything.

Merge (item 5): the script **already** merged through `env/merge_commander.py`; I only labelled the
echo. Exact line, unchanged from base except the echo:

```bash
    "$PY" -u env/merge_commander.py --data "runs/dagger_${TAG}_${i}_ep"*.npz \
      --out "$DIR/$n.npz" --report "$DIR/$n.report.json" > "$DIR/merge_$n.log" 2>&1
```

Read of `env/merge_commander.py` confirms that is the right merger for #217: `DEFAULT_FILLS` carries
`episode_outcome` (filled with `np.full(n, "unknown")` for shards that lack the column) and the audit
JSON writes an `episode_outcome` counter. Per condition (`n` = c1..c4), i.e. 4 merges; the corpora are
not concatenated across conditions — the 480-per-member diversity pools are built by
`runs/_abl_slice.py --pool div3:c1,c2,c3:480`, which preserves the per-row `episode_outcome`.

Phase C eval (item 6, added tier only):

```bash
    --val bc3-before=runs/commander_bc3.npz \
```

Cheap and it does land in the same log: `runs/commander_bc3.npz` is 7.9 MB / 4090 rows; scoring 456
rows took ~1 s in `runs/abl3/eval_D.log`, so this adds roughly ~10 s × 3 models. Resident cost is the
4090×262144 int8→bool `mask_target_cell` (~1-2 GB transient) against 53 GB free physical, and
`_abl3_recipe.sh` already trained on a 3634-row pool through the same loader, so the shape is proven.
Measured on bc3 now: `slot_cov=0.5291, cell_cov=0.0355, ratio=0.0670, distinct coarse cell=2` → the
`target_cell=145/1/…` DEGENERATE before-picture will print next to the after-picture.

## 3. Raw verification output

```
$ cd /c/Projects/hsjj/ai
$ bash -n runs/_ablation.sh && echo "SYNTAX-OK"
SYNTAX-OK
```

```
$ grep -n "ABL_" runs/_ablation.sh
18:#   203 切分是按局的: ABL_GROUPS 的 groups>=8 (bc2 是 16 局)，val 行与 train 行
25:#   206 多样性: div1 与 div3 行数相同 (ABL_POOL per_member 打印)，两者在 in-corpus
28:#   207 三档分开报: 每个模型每个 tier 一行 ABL_EVAL，禁止平均 (rev5 新增门禁的第一
40:#       (测量行 ABL_CRIT217)。
43:#       >= 50 (测量行 ABL_CRIT218)。0.85 不是猜的: 现有语料 runs/commander_bc3.npz
46:#   219 数字带覆盖率: 每个进文档的 ABL_EVAL 行必须配一行 ABL_COV; 缺覆盖率的数字
47:#       不可解释 (测量行 ABL_CRIT219, eval_lines 与 cov_lines 必须相等)。
52:#       不是瓶颈, 转 #79/#48 经济线 (测量行 ABL_CRIT220)。四档分开报, 禁止平均。
70:echo "===== ACCEPTANCE CRITERIA #217-220 (rebased 2026-10-23) ====="
73:#                    行上留 unknown, 结论必须点名) -> 测量行 ABL_CRIT217
76:#                    >= 50 (上限实测 0.8715, 故取 0.85 不是 0.9) -> 测量行 ABL_CRIT218
77:#   219 数字带覆盖率: 每条 ABL_EVAL 必须配一条 ABL_COV, 否则该数字不可解释
78:#                    -> 测量行 ABL_CRIT219 (eval_lines == cov_lines)
81:#                    >0.02 作废, <0.02 转 #79/#48 -> 测量行 ABL_CRIT220
112:grep -E "^ABL_(VAL|EVAL|COV|CE|MIX)" "$DIR/eval_A.log"
113:# #219: 每条 ABL_EVAL 必须配一条 ABL_COV(覆盖率), 缺了这行数字就不可解释。
114:EVA=$(grep -c "^ABL_EVAL " "$DIR/eval_A.log" 2>/dev/null)
115:CVA=$(grep -c "^ABL_COV " "$DIR/eval_A.log" 2>/dev/null)
116:echo "ABL_CRIT219 phase=A eval_lines=${EVA:-0} cov_lines=${CVA:-0} verdict=$( [ "${EVA:-0}" = "${CVA:-0}" ] && echo PASS || echo FAIL)"
197:    print("ABL_CRIT218 coarse_cell-import-FAILED %s" % exc, flush=True)
203:        print("ABL_HYGIENE src=%s MISSING %s" % (n, exc))
204:        print("ABL_CRIT217 src=%s UNMEASURABLE verdict=FAIL" % n, flush=True)
205:        print("ABL_CRIT218 src=%s UNMEASURABLE verdict=FAIL" % n, flush=True)
215:    print("ABL_HYGIENE src=%s n=%d episodes=%d harvest=%d return=%d modes=%s"
229:        print("ABL_CRIT217 src=%s rows=%d outcomes=%s unknown_rows=%d "
237:        print("ABL_CRIT217 src=%s MISSING-column=episode_outcome unknown_rows=-1 "
253:        print("ABL_CRIT218 src=%s rows=%d slot_cov=%.4f cell_cov=%.4f ratio=%.4f "
260:        print("ABL_CRIT218 src=%s MISSING-column=label_target_cell/slot "
297:  grep -E "^ABL_(VAL|MODEL|EVAL|COV|CE|MIX)" "$DIR/eval_C.log"
298:  EVC=$(grep -c "^ABL_EVAL " "$DIR/eval_C.log" 2>/dev/null)
299:  CVC=$(grep -c "^ABL_COV " "$DIR/eval_C.log" 2>/dev/null)
300:  echo "ABL_CRIT219 phase=C eval_lines=${EVC:-0} cov_lines=${CVC:-0} verdict=$( [ "${EVC:-0}" = "${CVC:-0}" ] && echo PASS || echo FAIL)"
303:    grep -E "^ABL_EVAL model=$1 tier=$2 " "$DIR/eval_C.log" 2>/dev/null \
309:    echo "ABL_CRIT220 UNMEASURABLE: held-out 档缺 div1/div3 的 ABL_EVAL 行(c4 语料没采到或 eval 失败)"
313:    echo "ABL_CRIT220 metric=masked_top1_mode(不判胜负) tier=held-out div1=$H1 div3=$H3 delta=$HD | tier=in-corpus div1=${I1:-NA} div3=${I3:-NA} delta=$ID | 其余档禁止与这两档平均"
315:      if (d+0 >= 0.05 && r+0 >= -0.02) print "ABL_CRIT220 verdict=PASS(多样性买到的是迁移, 允许把加地图/难度写进路线)";
316:      else if (d+0 < 0.02) print "ABL_CRIT220 verdict=多样性也不是瓶颈 -> 转 #79/#48 经济线";
317:      else print "ABL_CRIT220 verdict=INCONCLUSIVE(held-out 提升在 0.02~0.05, 或 in-corpus 回退 >0.02 使对比无效)"; }'
325:grep -E "^ABL_(EVAL|COV|MIX) .*tier=incorpus" "$DIR/eval_A.log" 2>/dev/null
327:grep -E "^ABL_(EVAL|COV|MIX)" "$DIR/eval_C.log" 2>/dev/null
329:echo "  ABL_CRIT217/218(合并语料结局与定位标签)、ABL_CRIT219/220(配对与多样性)都打在"
330:echo "  本日志正文里; 收批时用 grep ABL_CRIT 一次取全, 不要只读 ABL_EVAL。"
```

Item 4 count: there were **exactly four** `grep -E "^ABL_(…)"` alternations (base l.79/186/193/195 →
now l.112/297/325/327); all four now include `COV`. No `grep -o 'ABL_\(…\)'` form exists in this
file. (`runs/_abl3_recipe.sh` l.86 has the same gap but is out of my write scope and is not this
batch's driver.)

```
$ grep -n "md5\|libra2yrcpp\|gamemd-spawn\|_recorder_payload_test\|py_compile\|merge_commander\|#21[0-9]" runs/_ablation.sh
30:#   208 卫生: 采集期间 env/*.py 不动 (preflight/批末都打 teacher_md5，不一致就报
37:# 判据 (#217-220, 2026-10-23 多样性批, 控制器已 rebase; 与 #203-210 同时生效):
70:echo "===== ACCEPTANCE CRITERIA #217-220 (rebased 2026-10-23) ====="
113:# #219: 每条 ABL_EVAL 必须配一条 ABL_COV(覆盖率), 缺了这行数字就不可解释。
122:"$PY" -m env._recorder_payload_test || { echo "RECORDER-TEST-FAILED-ABORT"; exit 1; }
124:echo "teacher_md5_start=$(md5sum env/commander_teacher.py | cut -d' ' -f1)"
128:  m=$(md5sum "instances/$i/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
129:  echo "$i md5=${m:-MISSING} $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH)"
133:N=$(powershell -NoProfile -Command '(Get-Process gamemd-spawn-ra2yrcpp -ErrorAction SilentlyContinue | Measure-Object).Count' | tr -d '\r')
137:"$PY" -m py_compile env/dagger_commander.py env/commander_teacher.py \
138:  env/native_commander_adapter.py env/merge_commander.py \
139:  env/commander_contract_v2.py env/_recorder_payload_test.py || COMPILE_FAIL=1
141:[ "$MD5_FAIL" -eq 0 ] || echo "PREFCHECK-1-DLL-MD5-FAILED: 有实例的 libra2yrcpp.dll 不等于规范构建 $CANON (逐实例 md5 见上面)"
142:[ "$GAMEMD_FAIL" -eq 0 ] || echo "PREFCHECK-2-GAMEMD-RESIDUE-FAILED: 仍有残留 gamemd-spawn-ra2yrcpp 进程 gamemd_before=${N:-unknown}; 本脚本不代杀, 交回人工"
143:[ "$COMPILE_FAIL" -eq 0 ] || echo "PREFCHECK-3-PYCOMPILE-FAILED: py_compile 未通过 (Task 2 的新函数在 env/commander_contract_v2.py)"
146:echo "PREFLIGHT-OK dll-md5+no-residue+offline-tests+py_compile 全过, 起局 $(date)"
183:  echo "teacher_md5_end=$(md5sum env/commander_teacher.py | cut -d' ' -f1)"
186:    "$PY" -u env/merge_commander.py --data "runs/dagger_${TAG}_${i}_ep"*.npz \
188:    echo "merge_$n via=env/merge_commander.py rc=$? report=$DIR/$n.report.json rows=$(ls -l "$DIR/$n.npz" 2>/dev/null | awk '{print $5}') bytes"
195:    # #218 的 coarse 口径只允许一个来源(训练器的), 导入失败就明说测不了, 不自己复刻。
218:    # #217 合并语料的 episode_outcome: unknown 行数必须为 0。episode 序号是**条件内**
239:    # #218 定位标签: cell 覆盖率对 slot 覆盖率的比例 + coarse(64x64)后不同格数。
328:echo "[criteria recap #217-220]"
```

### Dry-run of the extracted preflight gate (real, offline, nothing launched)

The B1 region was cut out with awk (stopping before `run_worker()`) and sourced with the script's own
`PY/CANON/CONDS`. Current tree passes the gate end to end:

```
--- B1 preflight Fri Oct 23 01:44:49     2026 ---
ADAPTER_BAN item=G.I. cost=200 money0=2000 money=2000 qfull=0 fails=3
ADAPTER_BAN item=War Miner cost=1400 money0=4500 money=4500 qfull=0 fails=3
COMMANDER_TEACHER_OK
RECORDER_PAYLOAD_TEST OK
PREFLIGHT-OFFLINE-TESTS-OK Fri Oct 23 01:44:57     2026
teacher_md5_start=b86f555234cc9a8911c5113810e6a558
env1 md5=406943897aba300b8f0ad354eca653e3 OK
env2 md5=406943897aba300b8f0ad354eca653e3 OK
env3 md5=406943897aba300b8f0ad354eca653e3 OK
env5 md5=406943897aba300b8f0ad354eca653e3 OK
gamemd_before=0
PREFLIGHT-OK dll-md5+no-residue+offline-tests+py_compile 全过, 起局 Fri Oct 23 01:44:59     2026
```

Failure branches, forced in the extracted copy only (bogus `CANON`; then `N=4` + a nonexistent module):

```
env1 md5=406943897aba300b8f0ad354eca653e3 MISMATCH
PREFCHECK-1-DLL-MD5-FAILED: 有实例的 libra2yrcpp.dll 不等于规范构建 deadbeef… (逐实例 md5 见上面)
PHASE-B-PREFLIGHT-FAILED: 不启动对局，只交 A 的结论 (failed_checks=1)   [exit status 1]

PREFCHECK-2-GAMEMD-RESIDUE-FAILED: 仍有残留 gamemd-spawn-ra2yrcpp 进程 gamemd_before=4; 本脚本不代杀, 交回人工
PREFCHECK-3-PYCOMPILE-FAILED: py_compile 未通过 (Task 2 的新函数在 env/commander_contract_v2.py)
PHASE-B-PREFLIGHT-FAILED: 不启动对局，只交 A 的结论 (failed_checks=2)   [exit status 1]
```

Both messages fire independently; the code after the gate is unreachable.

### #217/#218 measurement code, run as-written against synthetic corpora

The heredoc body was extracted from the file itself (71 lines, no hand-copying) and run in a temp
dir with fabricated `runs/abl/c{1,2,3}.npz` (2 episodes each, recovered from `frame` resets) and no
c4. Repo untouched, temp deleted afterwards.

```
ABL_HYGIENE src=c1 n=150 episodes=2 harvest=0 return=0 modes={1: 48, 2: 57, 0: 45}
ABL_CRIT217 src=c1 rows=150 outcomes={'win': 100, 'loss': 50} unknown_rows=0 truncated_episodes=[] mixed_episodes=[] verdict=PASS
ABL_CRIT218 src=c1 rows=150 slot_cov=0.4333 cell_cov=0.3733 ratio=0.8615 ratio_gate=0.85 coarse_distinct=57 coarse_distinct_labeled=56 distinct_gate=50 verdict=PASS
ABL_CRIT217 src=c2 … unknown_rows=50 truncated_episodes=[1] mixed_episodes=[] verdict=NAMED-TRUNCATION
ABL_CRIT217 src=c3 … unknown_rows=20 truncated_episodes=[] mixed_episodes=[1] verdict=FAIL-MIXED-OUTCOME
ABL_HYGIENE src=c4 MISSING [Errno 2] No such file or directory: 'runs/abl/c4.npz'
ABL_CRIT217 src=c4 UNMEASURABLE verdict=FAIL
ABL_CRIT218 src=c4 UNMEASURABLE verdict=FAIL
```

### #219/#220 verdict logic, run as-written against a fabricated `eval_C.log`

Region extracted from the file (21 lines) and sourced with `DIR` pointed at temp logs.

```
===== scenario A: diversity wins, all ABL_EVAL paired =====
ABL_CRIT219 phase=C eval_lines=4 cov_lines=4 verdict=PASS
--- C4 diversity verdict (#220) … ---
ABL_CRIT220 metric=masked_top1_mode(不判胜负) tier=held-out div1=0.020 div3=0.080 delta=0.060 | tier=in-corpus div1=0.030 div3=0.028 delta=-0.002 | 其余档禁止与这两档平均
ABL_CRIT220 verdict=PASS(多样性买到的是迁移, 允许把加地图/难度写进路线)
===== scenario B: flat held-out + a missing ABL_COV line =====
ABL_CRIT219 phase=C eval_lines=4 cov_lines=3 verdict=FAIL
ABL_CRIT220 … delta=0.010 …
ABL_CRIT220 verdict=多样性也不是瓶颈 -> 转 #79/#48 经济线
```

`top1m` correctly picks `top1_mode=` and never `top5_mode=`; the pairing check catches an
unpaired ABL_EVAL.

## 4. Diff

**I destroyed my own baseline and I did not fake a new one in its place.** I ran `snap 5b`
correctly *before* the first edit (197-line file), then later typed the `snap` command again inside a
status-checking command; `snap` overwrites, so
`runs/_sdd/…/snap/t5b/runs#_ablation.sh` now holds the **post-edit** file (18544 bytes, 01:46) and
diffing against it yields nothing. The snapshot slot is contaminated — please delete or re-snap it
before any other task reuses id `5b`.

I therefore did **not** run `_diff.sh pkg 5b`: with the contaminated base it would have written
`task-5b-package.md` containing an empty, actively misleading diff (and that file is outside my write
permission anyway). Instead I reconstructed the pre-edit text from my full read of the file taken
before any edit, wrote it to `C:\tmp\base_ablation_5b.sh` (**outside the repo**), and diffed:

```
$ diff -u --label a/runs/_ablation.sh --label b/runs/_ablation.sh \
    /c/tmp/base_ablation_5b.sh runs/_ablation.sh
diff_rc=1   (236 lines, 5 hunks)
@@ -34,7 +34,25 @@     header: #217-220 criteria block + "preflight 现在是硬中止" note
@@ -48,6 +66,21 @@     printed ACCEPTANCE CRITERIA (cat <<'CRIT')
@@ -76,24 +109,41 @@   A3 grep +COV, ABL_CRIT219 phase=A, rewritten B1 preflight
@@ -135,23 +185,80 @@   merge echo, ABL_CRIT217/218 inside the hygiene heredoc
@@ -176,21 +283,49 @@   C3 --val bc3-before, grep +COV, ABL_CRIT219/220, roll-up
```

Self-check that the reconstruction is exact: the diff contains **only** the five regions I edited.
Any transcription or trailing-whitespace drift in an untouched line would have shown up as its own
hunk; none did. Full diff body is reproduced verbatim in §6 below (it is the review artifact).

## 5. Concerns / brief-vs-reality conflicts

1. **Brief Step 1 is false about this script.** It says to append the recorder test "在现有的
   `"$PY" -m env._commander_teacher_test` 同一位置后" — that line **does not exist** in
   `runs/_ablation.sh` (it exists in `_collect_bc3.sh`, `_teacher_target2*.sh`). Neither the teacher
   test nor any other offline suite was ever a gate here: the base preflight was only `teacher_md5`
   echo + dll md5 + process count + `py_compile`, and `_commander_teacher_test` is a gate the plan
   (docs line 389-390) wanted for this batch. I added both, teacher first, in the same aborting
   style. If you want the teacher gate gone, it is one line (l.121).
2. **Controller's framing "with `set -euo pipefail`-like guards" is false.** There is no `set -e`,
   no `set -u`, no `set -o pipefail` anywhere in the file; failures are handled by `|| echo` and
   explicit `FAIL` flags, and greps that match nothing just print nothing. I did **not** add
   `set -e` — it would change the meaning of ~10 existing `|| echo`/`grep` sites and could abort the
   batch on a benign empty grep. Consequence for review: my new `exit 1` gates are the only real
   aborts in the script; everything else is best-effort reporting.
3. **The preflight gate used to be non-aborting** (`{ echo …; }` with no `exit`), relying on the
   `if [ "$FAIL" -eq 0 ]` guard further down to keep the workers from starting. Binding item 1 demands
   an abort, so it is now `exit 1`. Trade-off: on a preflight failure the final `--- roll-up ---`
   (which re-greps Phase A) no longer prints in that same run. Nothing is lost — A's numbers were
   already echoed right after A3 and live in `runs/abl/eval_A.log` — but a reader expecting the
   roll-up on an aborted run won't see it. The dead `if [ "$FAIL" -eq 0 ]` guard at l.175 was left in
   place as belt-and-braces.
4. **`#218` threshold conflict resolved in favour of the binding item.** Brief says `0.9`; the
   rebinding says `0.85` (measured block-legality ceiling 0.8715). The script uses **0.85** and the
   header states that the brief's 0.9 is void. On the existing corpus the "before" number is
   `ratio=0.0670`, so 0.85 is a genuine after-fix test, not a giveaway.
5. **`#217` dropped the brief's clause "4 个条件各自 win/loss 可分".** The binding item defines #217
   as `unknown == 0` in the merged corpus, and #209/#216 in this same script forbid judging anything
   by win/loss (economy and idling still pollute outcomes). Those two readings of #217 are in
   conflict; I implemented the binding item. The measurement prints the full outcome histogram per
   condition anyway, so if you *do* want the separability clause you can read it off the log without
   a code change.
6. **#220 kept the brief's numeric gates (>=0.05 / in-corpus regression <=0.02 / <0.02 → not the
   bottleneck) on top of the rebinding's "the verdict is the held-out masked-TOP1 delta, not win
   count".** Not a conflict, an addition; the line explicitly prints `metric=masked_top1_mode(不判胜负)`.
7. **`--no-balance` is NOT used by Phase C's div1/div3 trainings** (l.279-283, unchanged from base,
   and `_abl3_recipe.sh`'s #212/#213 verdict is that balance is what broke the prior). Your framing
   said Phase C "trains with `--no-balance`"; the script as written does not, and the brief says
   不动配方 (don't touch the recipe), so I left it. **If the batch is meant to measure diversity on
   the *usable* recipe, that one flag should be added before launch** — it is a recipe decision, so I
   am flagging rather than changing it. As it stands, div1/div3 both inherit balanced sampling, which
   makes them comparable to each other (the #220 contrast is still valid) but not to the `nobal`
   numbers in `runs/abl3/eval_D.log`.
8. **Wall-clock is larger than the script's own #210 budget, honestly stated.** `runs/abl/` today
   holds the Phase A pools (`pool_v*.npz`, `val_bc2.npz`) but **no `bc_v*.pt`**, so A1 skips and all
   five Phase A BC trainings re-run (~18 min). Phase B at the measured throughput (one 1500-decision
   native episode ≈ 241 s/instance, 4 instances in parallel, `--sample-every 8` → 185-445 labels/
   episode): an episode that survives to `--steps 4000` is ≈241×4000/1500 ≈ **643 s ≈ 10.7 min**, and
   each arm plays `EPS=2` sequentially, so a slow arm ≈ **21.4 min**; all four arms run in parallel →
   **~22 min** ceiling. Dead-early episodes (the common outcome at diff 0/2 with `--handicap 0`) put
   the fast path nearer **6-12 min**. Phase C adds the fresh 480-row slice (~2 min), two BC trainings
   (~3 min), and a 5-tier × 3-model eval (~2-3 min, incl. the new `bc3-before` tier).
   **Total: roughly 25-30 min fast, 45-50 min slow** — i.e. the slow path can exceed the #210
   "<=45 分钟" budget by ~5-10 min purely because Phase A must retrain. Also note #210's
   "任一阶段超 1.5x 预算即中止" is a human rule; the script enforces no timeout.
9. **Nothing stale on disk right now**: no `runs/dagger_abl_*` shards, no `runs/abl/c*.npz`, no
   `pool_div*.npz`, no `bc_div*.pt`, `gamemd-spawn-ra2yrcpp` count = 0, and env1/env2/env3/env5 DLLs
   all match `406943897aba300b8f0ad354eca653e3`. Two latent hazards for future runs of this same
   script (pre-existing, not introduced, and left alone as out of scope): the merge glob
   `runs/dagger_abl_${i}_ep*.npz` will silently swallow shards from an earlier aborted `abl` batch,
   and `runs/dagger_${TAG}_*.out.log` in B2 matches previous runs too. Delete `runs/dagger_abl_*`
   before relaunching after a partial failure.
10. **Side effects of my verification** (no source files touched): running the extracted gate created
    bytecode under `env/__pycache__/*.pyc` for the modules the gate itself compiles, and created/deleted
    temp dirs under `/tmp` and `C:\tmp` (the reconstruction + diff live at
    `C:\tmp\base_ablation_5b.sh`, `C:\tmp\diff5b.txt` for your spot-check).

## 6. Full diff (reconstructed base → working tree)

```diff
--- a/runs/_ablation.sh
+++ b/runs/_ablation.sh
@@ -34,7 +34,25 @@
 #       B ~10-22 分钟 (4 臂并行 x 2 局 x <=4000 决策，4000 决策 = 643s，死局 ~4 分钟)，
 #       C ~5 分钟。合计 <=45 分钟; 任一阶段超 1.5x 预算即中止并汇报。
 #
+# 判据 (#217-220, 2026-10-23 多样性批, 控制器已 rebase; 与 #203-210 同时生效):
+#   217 结局入库: 合并语料 runs/abl/c{1,2,3,4}.npz 里 episode_outcome 的 unknown
+#       行数必须 == 0; 截断局只允许在自己那几行上留 unknown, 且结论必须点名是哪几局
+#       (测量行 ABL_CRIT217)。
+#   218 定位有标签: 每个条件 npz 上 mean(label_target_cell>=0) >=
+#       0.85 x mean(label_target_slot>=0), 且 distinct(coarse_cell(label_target_cell))
+#       >= 50 (测量行 ABL_CRIT218)。0.85 不是猜的: 现有语料 runs/commander_bc3.npz
+#       的块合法上限实测 0.8715, 判据写 0.9 就不可达 —— 以 rebase 后的 0.85 为准,
+#       task-5-brief 里的 0.9 作废。
+#   219 数字带覆盖率: 每个进文档的 ABL_EVAL 行必须配一行 ABL_COV; 缺覆盖率的数字
+#       不可解释 (测量行 ABL_CRIT219, eval_lines 与 cov_lines 必须相等)。
+#   220 多样性归因: 判据是 2 图 x 2 难度语料 (div3) 相对 1 图 x 1 难度语料 (div1)
+#       在 **held-out 档** masked TOP1 上的差, 不是"这批赢了几局"(#209 仍然有效)。
+#       阈值: top1_mode(div3)-top1_mode(div1) 在 held-out >= 0.05 才允许把"加地图/
+#       难度"写进路线; in-corpus 档回退超过 0.02 视为无效; 提升 < 0.02 = 多样性也
+#       不是瓶颈, 转 #79/#48 经济线 (测量行 ABL_CRIT220)。四档分开报, 禁止平均。
+#
 # Phase B 失败不影响 A/C 已有结论: 只有 B 段做 preflight 门，A 是纯离线。
+# preflight 门现在是硬中止 (exit 1)：任何一条不过都不启动对局。
 cd /c/Projects/hsjj/ai || exit 1
 PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
 CANON=406943897aba300b8f0ad354eca653e3
@@ -48,6 +66,21 @@
 
 echo "===== ABLATION START $(date) ====="
 
+# 本批判据落进日志 (注释不进 artifacts, 所以重打一遍; 每条都写了它的测量行名)。
+echo "===== ACCEPTANCE CRITERIA #217-220 (rebased 2026-10-23) ====="
+cat <<'CRIT'
+#   217 结局入库   : 合并语料 episode_outcome 的 unknown 行数 == 0 (截断局只在自己的
+#                    行上留 unknown, 结论必须点名) -> 测量行 ABL_CRIT217
+#   218 定位有标签 : 每条件 npz: mean(label_target_cell>=0) >= 0.85 x
+#                    mean(label_target_slot>=0), 且 distinct(coarse_cell(label_target_cell))
+#                    >= 50 (上限实测 0.8715, 故取 0.85 不是 0.9) -> 测量行 ABL_CRIT218
+#   219 数字带覆盖率: 每条 ABL_EVAL 必须配一条 ABL_COV, 否则该数字不可解释
+#                    -> 测量行 ABL_CRIT219 (eval_lines == cov_lines)
+#   220 多样性归因 : div3(2 图 x 2 难度) 与 div1(1 图 x 1 难度) 在 held-out 档
+#                    masked TOP1 的差, 不判胜负; >=0.05 才写进路线, in-corpus 回退
+#                    >0.02 作废, <0.02 转 #79/#48 -> 测量行 ABL_CRIT220
+CRIT
+
 # ---------- Phase A: 数据量轴 (离线) ----------
 echo "--- A1 slice $(date) ---"
 if [ -f "$DIR/pool_vfull.npz" ]; then
@@ -76,24 +109,41 @@
   --model vfull="$DIR/bc_vfull.pt" \
   --val incorpus="$DIR/val_bc2.npz" > "$DIR/eval_A.log" 2>&1
 echo "eval_A rc=$?"
-grep -E "^ABL_(VAL|EVAL|CE|MIX)" "$DIR/eval_A.log"
+grep -E "^ABL_(VAL|EVAL|COV|CE|MIX)" "$DIR/eval_A.log"
+# #219: 每条 ABL_EVAL 必须配一条 ABL_COV(覆盖率), 缺了这行数字就不可解释。
+EVA=$(grep -c "^ABL_EVAL " "$DIR/eval_A.log" 2>/dev/null)
+CVA=$(grep -c "^ABL_COV " "$DIR/eval_A.log" 2>/dev/null)
+echo "ABL_CRIT219 phase=A eval_lines=${EVA:-0} cov_lines=${CVA:-0} verdict=$( [ "${EVA:-0}" = "${CVA:-0}" ] && echo PASS || echo FAIL)"
 
 # ---------- Phase B: 采四档条件 (真局) ----------
 echo "--- B1 preflight $(date) ---"
+# 离线门先跑: 便宜, 且在任何一个引擎进程被拉起之前。env/*.py 坏了就没必要占机器。
+"$PY" -m env._commander_teacher_test || { echo "TEACHER-TEST-FAILED-ABORT"; exit 1; }
+"$PY" -m env._recorder_payload_test || { echo "RECORDER-TEST-FAILED-ABORT"; exit 1; }
+echo "PREFLIGHT-OFFLINE-TESTS-OK $(date)"
 echo "teacher_md5_start=$(md5sum env/commander_teacher.py | cut -d' ' -f1)"
-FAIL=0
+MD5_FAIL=0
 for C in $CONDS; do
   i=$(echo "$C" | cut -d: -f1)
-  m=$(md5sum "instances/$i/libra2yrcpp.dll" | cut -d' ' -f1)
-  echo "$i md5=$m $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH-ABORT)"
-  [ "$m" = "$CANON" ] || FAIL=1
+  m=$(md5sum "instances/$i/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
+  echo "$i md5=${m:-MISSING} $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH)"
+  [ "$m" = "$CANON" ] || MD5_FAIL=1
 done
+GAMEMD_FAIL=0
 N=$(powershell -NoProfile -Command '(Get-Process gamemd-spawn-ra2yrcpp -ErrorAction SilentlyContinue | Measure-Object).Count' | tr -d '\r')
 echo "gamemd_before=${N:-unknown}"
-[ "${N:-9}" -eq 0 ] || FAIL=1
+[ "x${N:-9}" = "x0" ] || GAMEMD_FAIL=1
+COMPILE_FAIL=0
 "$PY" -m py_compile env/dagger_commander.py env/commander_teacher.py \
-  env/native_commander_adapter.py env/merge_commander.py || FAIL=1
-[ "$FAIL" -eq 0 ] || { echo "PHASE-B-PREFLIGHT-FAILED: 不启动对局，只交 A 的结论"; }
+  env/native_commander_adapter.py env/merge_commander.py \
+  env/commander_contract_v2.py env/_recorder_payload_test.py || COMPILE_FAIL=1
+# 每条门单独报一行, 读日志的人不用反推是哪一项把批挡在门外。
+[ "$MD5_FAIL" -eq 0 ] || echo "PREFCHECK-1-DLL-MD5-FAILED: 有实例的 libra2yrcpp.dll 不等于规范构建 $CANON (逐实例 md5 见上面)"
+[ "$GAMEMD_FAIL" -eq 0 ] || echo "PREFCHECK-2-GAMEMD-RESIDUE-FAILED: 仍有残留 gamemd-spawn-ra2yrcpp 进程 gamemd_before=${N:-unknown}; 本脚本不代杀, 交回人工"
+[ "$COMPILE_FAIL" -eq 0 ] || echo "PREFCHECK-3-PYCOMPILE-FAILED: py_compile 未通过 (Task 2 的新函数在 env/commander_contract_v2.py)"
+FAIL=$((MD5_FAIL + GAMEMD_FAIL + COMPILE_FAIL))
+[ "$FAIL" -eq 0 ] || { echo "PHASE-B-PREFLIGHT-FAILED: 不启动对局，只交 A 的结论 (failed_checks=$FAIL)"; exit 1; }
+echo "PREFLIGHT-OK dll-md5+no-residue+offline-tests+py_compile 全过, 起局 $(date)"
 
 run_worker() {
   local INST=$1 NAME=$2 MAP=$3 DIFF=$4
@@ -135,23 +185,80 @@
     i=$(echo "$C" | cut -d: -f1); n=$(echo "$C" | cut -d: -f2)
     "$PY" -u env/merge_commander.py --data "runs/dagger_${TAG}_${i}_ep"*.npz \
       --out "$DIR/$n.npz" --report "$DIR/$n.report.json" > "$DIR/merge_$n.log" 2>&1
-    echo "merge_$n rc=$? rows=$(ls -l "$DIR/$n.npz" 2>/dev/null | awk '{print $5}') bytes"
+    echo "merge_$n via=env/merge_commander.py rc=$? report=$DIR/$n.report.json rows=$(ls -l "$DIR/$n.npz" 2>/dev/null | awk '{print $5}') bytes"
   done
   "$PY" -u - <<'PYEOF'
 import numpy as np, collections
+try:
+    from env.train_commander_bc_v2 import coarse_cell
+except Exception as exc:
+    # #218 的 coarse 口径只允许一个来源(训练器的), 导入失败就明说测不了, 不自己复刻。
+    coarse_cell = None
+    print("ABL_CRIT218 coarse_cell-import-FAILED %s" % exc, flush=True)
+
 for n in ("c1", "c2", "c3", "c4"):
     try:
         d = np.load("runs/abl/%s.npz" % n, allow_pickle=False)
     except Exception as exc:
         print("ABL_HYGIENE src=%s MISSING %s" % (n, exc))
+        print("ABL_CRIT217 src=%s UNMEASURABLE verdict=FAIL" % n, flush=True)
+        print("ABL_CRIT218 src=%s UNMEASURABLE verdict=FAIL" % n, flush=True)
         continue
     lab = d["label_mode"]
     fr = np.asarray(d["frame"], dtype=np.int64)
     groups = 1 + int((fr[1:] < fr[:-1]).sum()) if len(fr) else 0
+    starts = np.ones(len(fr), dtype=bool)
+    if len(fr):
+        starts[1:] = fr[1:] < fr[:-1]
+    gid = np.cumsum(starts) - 1
     c = collections.Counter(lab[lab >= 0].tolist())
     print("ABL_HYGIENE src=%s n=%d episodes=%d harvest=%d return=%d modes=%s"
           % (n, len(lab), groups, c.get(4, 0), c.get(5, 0), dict(c)),
           flush=True)
+    # #217 合并语料的 episode_outcome: unknown 行数必须为 0。episode 序号是**条件内**
+    # 的 (merge 按 ep1,ep2 顺序拼), 截断局只允许整局 unknown, 且必须被点名。
+    if "episode_outcome" in d.files:
+        oc = np.asarray(d["episode_outcome"]).astype(str)
+        per_ep = collections.defaultdict(set)
+        for g, o in zip(gid.tolist(), oc):
+            per_ep[int(g)].add(str(o))
+        truncated = sorted(ep for ep, s in per_ep.items() if s == {"unknown"})
+        mixed = sorted(ep for ep, s in per_ep.items()
+                       if "unknown" in s and len(s) > 1)
+        unk_rows = int((oc == "unknown").sum())
+        print("ABL_CRIT217 src=%s rows=%d outcomes=%s unknown_rows=%d "
+              "truncated_episodes=%s mixed_episodes=%s verdict=%s"
+              % (n, len(oc), dict(collections.Counter(oc)), unk_rows,
+                 truncated, mixed,
+                 "PASS" if unk_rows == 0 else
+                 ("FAIL-MIXED-OUTCOME" if mixed else "NAMED-TRUNCATION")),
+              flush=True)
+    else:
+        print("ABL_CRIT217 src=%s MISSING-column=episode_outcome unknown_rows=-1 "
+              "verdict=FAIL" % n, flush=True)
+    # #218 定位标签: cell 覆盖率对 slot 覆盖率的比例 + coarse(64x64)后不同格数。
+    if ("label_target_cell" in d.files and "label_target_slot" in d.files
+            and len(lab)):
+        ts = np.asarray(d["label_target_slot"], dtype=np.int64)
+        tc = np.asarray(d["label_target_cell"], dtype=np.int64)
+        slot_cov = float((ts >= 0).mean())
+        cell_cov = float((tc >= 0).mean())
+        ratio = cell_cov / slot_cov if slot_cov > 0 else 0.0
+        if coarse_cell is not None:
+            cc = coarse_cell(tc)
+            dist_all = int(np.unique(cc).size)
+            dist_valid = int(np.unique(cc[cc >= 0]).size)
+        else:
+            dist_all = dist_valid = -1
+        print("ABL_CRIT218 src=%s rows=%d slot_cov=%.4f cell_cov=%.4f ratio=%.4f "
+              "ratio_gate=0.85 coarse_distinct=%d coarse_distinct_labeled=%d "
+              "distinct_gate=50 verdict=%s"
+              % (n, len(tc), slot_cov, cell_cov, ratio, dist_all, dist_valid,
+                 "PASS" if (ratio >= 0.85 and dist_all >= 50) else "FAIL"),
+              flush=True)
+    else:
+        print("ABL_CRIT218 src=%s MISSING-column=label_target_cell/slot "
+              "verdict=FAIL" % n, flush=True)
 PYEOF
 fi
 
@@ -176,21 +283,49 @@
     echo "train_$P rc=$?"
   done
   echo "--- C3 eval $(date) ---"
+  # 多加一档 bc3-before: 指向回填前的旧语料 runs/commander_bc3.npz, 只为让
+  # "before" 的 target_cell=145/1(DEGENERATE) 和这批"after"的数字落在同一个日志里。
+  # 纯离线打分(上一轮 456 行档位 ~1s), 不占引擎时间。
   "$PY" -u runs/_abl_eval.py \
     --model div1="$DIR/bc_div1.pt" --model div3="$DIR/bc_div3.pt" \
     --model vfull_bc2="$DIR/bc_vfull.pt" \
     --val in-corpus="$DIR/val_c1.npz" --val near-map="$DIR/val_c2.npz" \
     --val near-diff="$DIR/val_c3.npz" --val held-out="$DIR/val_c4.npz" \
+    --val bc3-before=runs/commander_bc3.npz \
     > "$DIR/eval_C.log" 2>&1
   echo "eval_C rc=$?"
-  grep -E "^ABL_(VAL|MODEL|EVAL|CE|MIX)" "$DIR/eval_C.log"
+  grep -E "^ABL_(VAL|MODEL|EVAL|COV|CE|MIX)" "$DIR/eval_C.log"
+  EVC=$(grep -c "^ABL_EVAL " "$DIR/eval_C.log" 2>/dev/null)
+  CVC=$(grep -c "^ABL_COV " "$DIR/eval_C.log" 2>/dev/null)
+  echo "ABL_CRIT219 phase=C eval_lines=${EVC:-0} cov_lines=${CVC:-0} verdict=$( [ "${EVC:-0}" = "${CVC:-0}" ] && echo PASS || echo FAIL)"
+  echo "--- C4 diversity verdict (#220) $(date) ---"
+  top1m() {
+    grep -E "^ABL_EVAL model=$1 tier=$2 " "$DIR/eval_C.log" 2>/dev/null \
+      | grep -o "top1_mode=[0-9.]*" | cut -d= -f2 | head -1
+  }
+  H1=$(top1m div1 held-out); H3=$(top1m div3 held-out)
+  I1=$(top1m div1 in-corpus); I3=$(top1m div3 in-corpus)
+  if [ -z "$H1" ] || [ -z "$H3" ]; then
+    echo "ABL_CRIT220 UNMEASURABLE: held-out 档缺 div1/div3 的 ABL_EVAL 行(c4 语料没采到或 eval 失败)"
+  else
+    HD=$(awk -v a="$H3" -v b="$H1" 'BEGIN{printf "%.3f", a-b}')
+    ID=$(awk -v a="${I3:-0}" -v b="${I1:-0}" 'BEGIN{printf "%.3f", a-b}')
+    echo "ABL_CRIT220 metric=masked_top1_mode(不判胜负) tier=held-out div1=$H1 div3=$H3 delta=$HD | tier=in-corpus div1=${I1:-NA} div3=${I3:-NA} delta=$ID | 其余档禁止与这两档平均"
+    awk -v d="$HD" -v r="$ID" 'BEGIN{
+      if (d+0 >= 0.05 && r+0 >= -0.02) print "ABL_CRIT220 verdict=PASS(多样性买到的是迁移, 允许把加地图/难度写进路线)";
+      else if (d+0 < 0.02) print "ABL_CRIT220 verdict=多样性也不是瓶颈 -> 转 #79/#48 经济线";
+      else print "ABL_CRIT220 verdict=INCONCLUSIVE(held-out 提升在 0.02~0.05, 或 in-corpus 回退 >0.02 使对比无效)"; }'
+  fi
 else
   echo "PHASE-C-SKIPPED: 没有采集到的条件语料"
 fi
 
 echo "--- roll-up $(date) ---"
 echo "[volume curve]"
-grep -E "^ABL_(EVAL|MIX) .*tier=incorpus" "$DIR/eval_A.log" 2>/dev/null
-echo "[diversity, three tiers apart]"
-grep -E "^ABL_(EVAL|MIX)" "$DIR/eval_C.log" 2>/dev/null
+grep -E "^ABL_(EVAL|COV|MIX) .*tier=incorpus" "$DIR/eval_A.log" 2>/dev/null
+echo "[diversity, every tier apart (#207/#220: 禁止平均)]"
+grep -E "^ABL_(EVAL|COV|MIX)" "$DIR/eval_C.log" 2>/dev/null
+echo "[criteria recap #217-220]"
+echo "  ABL_CRIT217/218(合并语料结局与定位标签)、ABL_CRIT219/220(配对与多样性)都打在"
+echo "  本日志正文里; 收批时用 grep ABL_CRIT 一次取全, 不要只读 ABL_EVAL。"
 echo "===== ABLATION DONE $(date) ====="
```
