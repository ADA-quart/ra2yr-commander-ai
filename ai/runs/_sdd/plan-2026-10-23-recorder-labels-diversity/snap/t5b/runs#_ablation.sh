#!/bin/bash
# 三轴消融 (2026-10-22): 判"当前瓶颈是数据量还是老师质量"，不判胜负。
#
# 为什么是这条实验 (用户 2026-10-22 的口径): GameScaling 那篇能借的不是权重，是
# "数据量 / 数据多样性 / 模型大小"三轴分开的做法。我们的先验只有 5792 样本
# (runs/commander_bc2.npz)，从未做过"固定两轴、扫一轴"，所以 0 胜既可能是老师标签
# 不行，也可能是数据离拐点还远 —— 两者的修法相反，必须量出来。
#
# 三轴各自的处置:
#   数据量  : Phase A，纯离线。bc2 按"局"分组切 in-corpus val，再嵌套抽 500/1000/
#             2000/4000/全量五档，同一 eval 集打分。
#   多样性  : Phase B 真局采四档条件 (2 图 x 2 难度)，Phase C 在**同样样本数**下
#             比 c1-only 与 c1,c2,c3 混采，并把 c4 当 held-out。
#   模型大小: 不做。只有一个网络结构，且它的证据方向 (单世界训练时大模型不帮忙甚至
#             有害) 与"先别谈容量"一致。
#
# 判据 (#203-210):
#   203 切分是按局的: ABL_GROUPS 的 groups>=8 (bc2 是 16 局)，val 行与 train 行
#       不来自同一局 —— 逐行随机切会把"同一局差 8 决策"的邻居当验证集。
#   204 数据量曲线: 五档在同一 val 上的 top1_mode / ce_mode 单调不降，且给出末档
#       增益。
#   205 判决规则: top1_mode(全量) - top1_mode(2000) >= 5 个点 => 还在有用段，
#       瓶颈是数据量，不动老师; < 2 个点 => 已饱和，瓶颈是标签质量，先修 #88/教师;
#       2-5 个点 => 两者都占，按 rev5 顺序 (先 #88 再重采)。
#   206 多样性: div1 与 div3 行数相同 (ABL_POOL per_member 打印)，两者在 in-corpus
#       上不应差; 差在 near/held-out 上 —— 若 near 档 div3 > div1 >= 3 点，多样性
#       买到的是迁移，不是同分布分数。
#   207 三档分开报: 每个模型每个 tier 一行 ABL_EVAL，禁止平均 (rev5 新增门禁的第一
#       次实际使用)。
#   208 卫生: 采集期间 env/*.py 不动 (preflight/批末都打 teacher_md5，不一致就报
#       废); label_mode 里 HARVEST(4)/RETURN(5) 计数为 0; 本批不跑 PPO。
#   209 不以胜负判定本批任何结论 (经济与空转仍污染结局)。
#   210 时长账: A ~18 分钟 (5 次 BC 训练，bc2 全量 3 epoch 实测 ~4 分钟)，
#       B ~10-22 分钟 (4 臂并行 x 2 局 x <=4000 决策，4000 决策 = 643s，死局 ~4 分钟)，
#       C ~5 分钟。合计 <=45 分钟; 任一阶段超 1.5x 预算即中止并汇报。
#
# 判据 (#217-220, 2026-10-23 多样性批, 控制器已 rebase; 与 #203-210 同时生效):
#   217 结局入库: 合并语料 runs/abl/c{1,2,3,4}.npz 里 episode_outcome 的 unknown
#       行数必须 == 0; 截断局只允许在自己那几行上留 unknown, 且结论必须点名是哪几局
#       (测量行 ABL_CRIT217)。
#   218 定位有标签: 每个条件 npz 上 mean(label_target_cell>=0) >=
#       0.85 x mean(label_target_slot>=0), 且 distinct(coarse_cell(label_target_cell))
#       >= 50 (测量行 ABL_CRIT218)。0.85 不是猜的: 现有语料 runs/commander_bc3.npz
#       的块合法上限实测 0.8715, 判据写 0.9 就不可达 —— 以 rebase 后的 0.85 为准,
#       task-5-brief 里的 0.9 作废。
#   219 数字带覆盖率: 每个进文档的 ABL_EVAL 行必须配一行 ABL_COV; 缺覆盖率的数字
#       不可解释 (测量行 ABL_CRIT219, eval_lines 与 cov_lines 必须相等)。
#   220 多样性归因: 判据是 2 图 x 2 难度语料 (div3) 相对 1 图 x 1 难度语料 (div1)
#       在 **held-out 档** masked TOP1 上的差, 不是"这批赢了几局"(#209 仍然有效)。
#       阈值: top1_mode(div3)-top1_mode(div1) 在 held-out >= 0.05 才允许把"加地图/
#       难度"写进路线; in-corpus 档回退超过 0.02 视为无效; 提升 < 0.02 = 多样性也
#       不是瓶颈, 转 #79/#48 经济线 (测量行 ABL_CRIT220)。四档分开报, 禁止平均。
#
# Phase B 失败不影响 A/C 已有结论: 只有 B 段做 preflight 门，A 是纯离线。
# preflight 门现在是硬中止 (exit 1)：任何一条不过都不启动对局。
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=abl
EPS=2
STEPS=4000
DIR=runs/abl
mkdir -p "$DIR" || exit 1
# instance:condition:map:ai-difficulty  (c4 = dry_heat x diff2 = held-out)
CONDS="env1:c1:arctic_circle:0 env2:c2:dry_heat:0 env3:c3:arctic_circle:2 env5:c4:dry_heat:2"

echo "===== ABLATION START $(date) ====="

# 本批判据落进日志 (注释不进 artifacts, 所以重打一遍; 每条都写了它的测量行名)。
echo "===== ACCEPTANCE CRITERIA #217-220 (rebased 2026-10-23) ====="
cat <<'CRIT'
#   217 结局入库   : 合并语料 episode_outcome 的 unknown 行数 == 0 (截断局只在自己的
#                    行上留 unknown, 结论必须点名) -> 测量行 ABL_CRIT217
#   218 定位有标签 : 每条件 npz: mean(label_target_cell>=0) >= 0.85 x
#                    mean(label_target_slot>=0), 且 distinct(coarse_cell(label_target_cell))
#                    >= 50 (上限实测 0.8715, 故取 0.85 不是 0.9) -> 测量行 ABL_CRIT218
#   219 数字带覆盖率: 每条 ABL_EVAL 必须配一条 ABL_COV, 否则该数字不可解释
#                    -> 测量行 ABL_CRIT219 (eval_lines == cov_lines)
#   220 多样性归因 : div3(2 图 x 2 难度) 与 div1(1 图 x 1 难度) 在 held-out 档
#                    masked TOP1 的差, 不判胜负; >=0.05 才写进路线, in-corpus 回退
#                    >0.02 作废, <0.02 转 #79/#48 -> 测量行 ABL_CRIT220
CRIT

# ---------- Phase A: 数据量轴 (离线) ----------
echo "--- A1 slice $(date) ---"
if [ -f "$DIR/pool_vfull.npz" ]; then
  echo "A1 SKIP: pools already in $DIR"
else
  "$PY" -u runs/_abl_slice.py --in bc2=runs/commander_bc2.npz --out-dir "$DIR" \
    --pool v500:bc2:500 --pool v1000:bc2:1000 --pool v2000:bc2:2000 \
    --pool v4000:bc2:4000 --pool vfull:bc2:0 || echo "PHASE-A-SLICE-FAILED"
fi

for N in 500 1000 2000 4000 full; do
  if [ -f "$DIR/bc_v$N.pt" ]; then
    echo "A2 SKIP v$N (checkpoint exists)"; continue
  fi
  echo "--- A2 train v$N $(date) ---"
  "$PY" -u env/train_commander_bc_v2.py --data "$DIR/pool_v$N.npz" \
    --out "$DIR/bc_v$N.pt" --epochs 3 --batch-size 8 --lr 1e-4 \
    > "$DIR/train_v$N.log" 2>&1
  echo "train_v$N rc=$? $(grep -c COMMANDER_V2_BC_EPOCH "$DIR/train_v$N.log") epochs"
done

echo "--- A3 eval $(date) ---"
"$PY" -u runs/_abl_eval.py \
  --model v500="$DIR/bc_v500.pt" --model v1000="$DIR/bc_v1000.pt" \
  --model v2000="$DIR/bc_v2000.pt" --model v4000="$DIR/bc_v4000.pt" \
  --model vfull="$DIR/bc_vfull.pt" \
  --val incorpus="$DIR/val_bc2.npz" > "$DIR/eval_A.log" 2>&1
echo "eval_A rc=$?"
grep -E "^ABL_(VAL|EVAL|COV|CE|MIX)" "$DIR/eval_A.log"
# #219: 每条 ABL_EVAL 必须配一条 ABL_COV(覆盖率), 缺了这行数字就不可解释。
EVA=$(grep -c "^ABL_EVAL " "$DIR/eval_A.log" 2>/dev/null)
CVA=$(grep -c "^ABL_COV " "$DIR/eval_A.log" 2>/dev/null)
echo "ABL_CRIT219 phase=A eval_lines=${EVA:-0} cov_lines=${CVA:-0} verdict=$( [ "${EVA:-0}" = "${CVA:-0}" ] && echo PASS || echo FAIL)"

# ---------- Phase B: 采四档条件 (真局) ----------
echo "--- B1 preflight $(date) ---"
# 离线门先跑: 便宜, 且在任何一个引擎进程被拉起之前。env/*.py 坏了就没必要占机器。
"$PY" -m env._commander_teacher_test || { echo "TEACHER-TEST-FAILED-ABORT"; exit 1; }
"$PY" -m env._recorder_payload_test || { echo "RECORDER-TEST-FAILED-ABORT"; exit 1; }
echo "PREFLIGHT-OFFLINE-TESTS-OK $(date)"
echo "teacher_md5_start=$(md5sum env/commander_teacher.py | cut -d' ' -f1)"
MD5_FAIL=0
for C in $CONDS; do
  i=$(echo "$C" | cut -d: -f1)
  m=$(md5sum "instances/$i/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
  echo "$i md5=${m:-MISSING} $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH)"
  [ "$m" = "$CANON" ] || MD5_FAIL=1
done
GAMEMD_FAIL=0
N=$(powershell -NoProfile -Command '(Get-Process gamemd-spawn-ra2yrcpp -ErrorAction SilentlyContinue | Measure-Object).Count' | tr -d '\r')
echo "gamemd_before=${N:-unknown}"
[ "x${N:-9}" = "x0" ] || GAMEMD_FAIL=1
COMPILE_FAIL=0
"$PY" -m py_compile env/dagger_commander.py env/commander_teacher.py \
  env/native_commander_adapter.py env/merge_commander.py \
  env/commander_contract_v2.py env/_recorder_payload_test.py || COMPILE_FAIL=1
# 每条门单独报一行, 读日志的人不用反推是哪一项把批挡在门外。
[ "$MD5_FAIL" -eq 0 ] || echo "PREFCHECK-1-DLL-MD5-FAILED: 有实例的 libra2yrcpp.dll 不等于规范构建 $CANON (逐实例 md5 见上面)"
[ "$GAMEMD_FAIL" -eq 0 ] || echo "PREFCHECK-2-GAMEMD-RESIDUE-FAILED: 仍有残留 gamemd-spawn-ra2yrcpp 进程 gamemd_before=${N:-unknown}; 本脚本不代杀, 交回人工"
[ "$COMPILE_FAIL" -eq 0 ] || echo "PREFCHECK-3-PYCOMPILE-FAILED: py_compile 未通过 (Task 2 的新函数在 env/commander_contract_v2.py)"
FAIL=$((MD5_FAIL + GAMEMD_FAIL + COMPILE_FAIL))
[ "$FAIL" -eq 0 ] || { echo "PHASE-B-PREFLIGHT-FAILED: 不启动对局，只交 A 的结论 (failed_checks=$FAIL)"; exit 1; }
echo "PREFLIGHT-OK dll-md5+no-residue+offline-tests+py_compile 全过, 起局 $(date)"

run_worker() {
  local INST=$1 NAME=$2 MAP=$3 DIFF=$4
  local LOG=runs/dagger_${TAG}_${NAME}_${INST}.out.log
  : > "$LOG"
  for EP in $(seq 1 "$EPS"); do
    echo "===== ${TAG} ${NAME} ${INST} ${MAP} diff=${DIFF} ep=${EP} =====" >> "$LOG"
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 "$PY" -u env/dagger_commander.py \
      --instance "$INST" --map "$MAP" --exec teacher \
      --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
      --ai-difficulty "$DIFF" --handicap 0 \
      --scenario none --frame-skip 10 \
      --out "runs/dagger_${TAG}_${INST}_ep${EP}.npz" >> "$LOG" 2>&1
    rc=$?
    if [ "$rc" -eq 5 ] || [ "$rc" -eq 6 ]; then
      echo "===== ${TAG} ${NAME} ep=${EP} opening_rc=$rc RETRY =====" >> "$LOG"
      RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 "$PY" -u env/dagger_commander.py \
        --instance "$INST" --map "$MAP" --exec teacher \
        --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
        --ai-difficulty "$DIFF" --handicap 0 \
        --scenario none --frame-skip 10 \
        --out "runs/dagger_${TAG}_${INST}_ep${EP}.npz" >> "$LOG" 2>&1
      rc=$?
    fi
    echo "===== ${TAG} ${NAME} ep=${EP} exit=$rc =====" >> "$LOG"
  done
}

if [ "$FAIL" -eq 0 ]; then
  for C in $CONDS; do
    run_worker "$(echo "$C" | cut -d: -f1)" "$(echo "$C" | cut -d: -f2)" \
      "$(echo "$C" | cut -d: -f3)" "$(echo "$C" | cut -d: -f4)" &
  done
  wait
  echo "--- B2 collected $(date) ---"
  grep -h "DAGGER_OK samples" runs/dagger_${TAG}_*.out.log
  echo "teacher_md5_end=$(md5sum env/commander_teacher.py | cut -d' ' -f1)"
  for C in $CONDS; do
    i=$(echo "$C" | cut -d: -f1); n=$(echo "$C" | cut -d: -f2)
    "$PY" -u env/merge_commander.py --data "runs/dagger_${TAG}_${i}_ep"*.npz \
      --out "$DIR/$n.npz" --report "$DIR/$n.report.json" > "$DIR/merge_$n.log" 2>&1
    echo "merge_$n via=env/merge_commander.py rc=$? report=$DIR/$n.report.json rows=$(ls -l "$DIR/$n.npz" 2>/dev/null | awk '{print $5}') bytes"
  done
  "$PY" -u - <<'PYEOF'
import numpy as np, collections
try:
    from env.train_commander_bc_v2 import coarse_cell
except Exception as exc:
    # #218 的 coarse 口径只允许一个来源(训练器的), 导入失败就明说测不了, 不自己复刻。
    coarse_cell = None
    print("ABL_CRIT218 coarse_cell-import-FAILED %s" % exc, flush=True)

for n in ("c1", "c2", "c3", "c4"):
    try:
        d = np.load("runs/abl/%s.npz" % n, allow_pickle=False)
    except Exception as exc:
        print("ABL_HYGIENE src=%s MISSING %s" % (n, exc))
        print("ABL_CRIT217 src=%s UNMEASURABLE verdict=FAIL" % n, flush=True)
        print("ABL_CRIT218 src=%s UNMEASURABLE verdict=FAIL" % n, flush=True)
        continue
    lab = d["label_mode"]
    fr = np.asarray(d["frame"], dtype=np.int64)
    groups = 1 + int((fr[1:] < fr[:-1]).sum()) if len(fr) else 0
    starts = np.ones(len(fr), dtype=bool)
    if len(fr):
        starts[1:] = fr[1:] < fr[:-1]
    gid = np.cumsum(starts) - 1
    c = collections.Counter(lab[lab >= 0].tolist())
    print("ABL_HYGIENE src=%s n=%d episodes=%d harvest=%d return=%d modes=%s"
          % (n, len(lab), groups, c.get(4, 0), c.get(5, 0), dict(c)),
          flush=True)
    # #217 合并语料的 episode_outcome: unknown 行数必须为 0。episode 序号是**条件内**
    # 的 (merge 按 ep1,ep2 顺序拼), 截断局只允许整局 unknown, 且必须被点名。
    if "episode_outcome" in d.files:
        oc = np.asarray(d["episode_outcome"]).astype(str)
        per_ep = collections.defaultdict(set)
        for g, o in zip(gid.tolist(), oc):
            per_ep[int(g)].add(str(o))
        truncated = sorted(ep for ep, s in per_ep.items() if s == {"unknown"})
        mixed = sorted(ep for ep, s in per_ep.items()
                       if "unknown" in s and len(s) > 1)
        unk_rows = int((oc == "unknown").sum())
        print("ABL_CRIT217 src=%s rows=%d outcomes=%s unknown_rows=%d "
              "truncated_episodes=%s mixed_episodes=%s verdict=%s"
              % (n, len(oc), dict(collections.Counter(oc)), unk_rows,
                 truncated, mixed,
                 "PASS" if unk_rows == 0 else
                 ("FAIL-MIXED-OUTCOME" if mixed else "NAMED-TRUNCATION")),
              flush=True)
    else:
        print("ABL_CRIT217 src=%s MISSING-column=episode_outcome unknown_rows=-1 "
              "verdict=FAIL" % n, flush=True)
    # #218 定位标签: cell 覆盖率对 slot 覆盖率的比例 + coarse(64x64)后不同格数。
    if ("label_target_cell" in d.files and "label_target_slot" in d.files
            and len(lab)):
        ts = np.asarray(d["label_target_slot"], dtype=np.int64)
        tc = np.asarray(d["label_target_cell"], dtype=np.int64)
        slot_cov = float((ts >= 0).mean())
        cell_cov = float((tc >= 0).mean())
        ratio = cell_cov / slot_cov if slot_cov > 0 else 0.0
        if coarse_cell is not None:
            cc = coarse_cell(tc)
            dist_all = int(np.unique(cc).size)
            dist_valid = int(np.unique(cc[cc >= 0]).size)
        else:
            dist_all = dist_valid = -1
        print("ABL_CRIT218 src=%s rows=%d slot_cov=%.4f cell_cov=%.4f ratio=%.4f "
              "ratio_gate=0.85 coarse_distinct=%d coarse_distinct_labeled=%d "
              "distinct_gate=50 verdict=%s"
              % (n, len(tc), slot_cov, cell_cov, ratio, dist_all, dist_valid,
                 "PASS" if (ratio >= 0.85 and dist_all >= 50) else "FAIL"),
              flush=True)
    else:
        print("ABL_CRIT218 src=%s MISSING-column=label_target_cell/slot "
              "verdict=FAIL" % n, flush=True)
PYEOF
fi

# ---------- Phase C: 多样性轴 + 三档评估 ----------
if [ -f "$DIR/c1.npz" ] && [ -f "$DIR/c4.npz" ]; then
  echo "--- C1 slice $(date) ---"
  if [ -f "$DIR/pool_div3.npz" ]; then
    echo "C1 SKIP: diversity pools already in $DIR"
  else
    "$PY" -u runs/_abl_slice.py --out-dir "$DIR" \
      --in c1="$DIR/c1.npz" c2="$DIR/c2.npz" c3="$DIR/c3.npz" c4="$DIR/c4.npz" \
      --pool div1:c1:480 --pool div3:c1,c2,c3:480 || echo "PHASE-C-SLICE-FAILED"
  fi
  for P in div1 div3; do
    if [ -f "$DIR/bc_$P.pt" ]; then
      echo "C2 SKIP $P (checkpoint exists)"; continue
    fi
    echo "--- C2 train $P $(date) ---"
    "$PY" -u env/train_commander_bc_v2.py --data "$DIR/pool_$P.npz" \
      --out "$DIR/bc_$P.pt" --epochs 3 --batch-size 8 --lr 1e-4 \
      > "$DIR/train_$P.log" 2>&1
    echo "train_$P rc=$?"
  done
  echo "--- C3 eval $(date) ---"
  # 多加一档 bc3-before: 指向回填前的旧语料 runs/commander_bc3.npz, 只为让
  # "before" 的 target_cell=145/1(DEGENERATE) 和这批"after"的数字落在同一个日志里。
  # 纯离线打分(上一轮 456 行档位 ~1s), 不占引擎时间。
  "$PY" -u runs/_abl_eval.py \
    --model div1="$DIR/bc_div1.pt" --model div3="$DIR/bc_div3.pt" \
    --model vfull_bc2="$DIR/bc_vfull.pt" \
    --val in-corpus="$DIR/val_c1.npz" --val near-map="$DIR/val_c2.npz" \
    --val near-diff="$DIR/val_c3.npz" --val held-out="$DIR/val_c4.npz" \
    --val bc3-before=runs/commander_bc3.npz \
    > "$DIR/eval_C.log" 2>&1
  echo "eval_C rc=$?"
  grep -E "^ABL_(VAL|MODEL|EVAL|COV|CE|MIX)" "$DIR/eval_C.log"
  EVC=$(grep -c "^ABL_EVAL " "$DIR/eval_C.log" 2>/dev/null)
  CVC=$(grep -c "^ABL_COV " "$DIR/eval_C.log" 2>/dev/null)
  echo "ABL_CRIT219 phase=C eval_lines=${EVC:-0} cov_lines=${CVC:-0} verdict=$( [ "${EVC:-0}" = "${CVC:-0}" ] && echo PASS || echo FAIL)"
  echo "--- C4 diversity verdict (#220) $(date) ---"
  top1m() {
    grep -E "^ABL_EVAL model=$1 tier=$2 " "$DIR/eval_C.log" 2>/dev/null \
      | grep -o "top1_mode=[0-9.]*" | cut -d= -f2 | head -1
  }
  H1=$(top1m div1 held-out); H3=$(top1m div3 held-out)
  I1=$(top1m div1 in-corpus); I3=$(top1m div3 in-corpus)
  if [ -z "$H1" ] || [ -z "$H3" ]; then
    echo "ABL_CRIT220 UNMEASURABLE: held-out 档缺 div1/div3 的 ABL_EVAL 行(c4 语料没采到或 eval 失败)"
  else
    HD=$(awk -v a="$H3" -v b="$H1" 'BEGIN{printf "%.3f", a-b}')
    ID=$(awk -v a="${I3:-0}" -v b="${I1:-0}" 'BEGIN{printf "%.3f", a-b}')
    echo "ABL_CRIT220 metric=masked_top1_mode(不判胜负) tier=held-out div1=$H1 div3=$H3 delta=$HD | tier=in-corpus div1=${I1:-NA} div3=${I3:-NA} delta=$ID | 其余档禁止与这两档平均"
    awk -v d="$HD" -v r="$ID" 'BEGIN{
      if (d+0 >= 0.05 && r+0 >= -0.02) print "ABL_CRIT220 verdict=PASS(多样性买到的是迁移, 允许把加地图/难度写进路线)";
      else if (d+0 < 0.02) print "ABL_CRIT220 verdict=多样性也不是瓶颈 -> 转 #79/#48 经济线";
      else print "ABL_CRIT220 verdict=INCONCLUSIVE(held-out 提升在 0.02~0.05, 或 in-corpus 回退 >0.02 使对比无效)"; }'
  fi
else
  echo "PHASE-C-SKIPPED: 没有采集到的条件语料"
fi

echo "--- roll-up $(date) ---"
echo "[volume curve]"
grep -E "^ABL_(EVAL|COV|MIX) .*tier=incorpus" "$DIR/eval_A.log" 2>/dev/null
echo "[diversity, every tier apart (#207/#220: 禁止平均)]"
grep -E "^ABL_(EVAL|COV|MIX)" "$DIR/eval_C.log" 2>/dev/null
echo "[criteria recap #217-220]"
echo "  ABL_CRIT217/218(合并语料结局与定位标签)、ABL_CRIT219/220(配对与多样性)都打在"
echo "  本日志正文里; 收批时用 grep ABL_CRIT 一次取全, 不要只读 ABL_EVAL。"
echo "===== ABLATION DONE $(date) ====="
