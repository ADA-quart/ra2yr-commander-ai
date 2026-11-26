#!/bin/bash
# bc4 先验重训（#66 后半段）—— 干净语料落地后的第一套 BC 先验，判据在数据之前写死。
#
# 为什么还要再来一次三种子：#88 的 A/B 证明了本项目的单抽样抖动大于要判的效应
# （对照臂 item 0.496 vs 线上 0.623；PRODUCE 两臂区间重叠）。任何"这版先验比 P5 好"
# 的说法都必须读 3 种子的均值±散布，否则不算结论。
#
# 判据（in-corpus = train 切分，held-out = 按局分组的另一批局；阈值按已记录的 P5 实测定，
# 不许在看完结果之后改）：
#   O1 无单类塌陷：每个标签里出现过的 mode，|预测占比 - 标签占比| <= 0.15。
#      P5 的病不是整头塌成多数类，而是单类塌（top1_mode 0.760 但 PRODUCE 召回近 0）。
#   O2 NOOP 学得会：in-corpus 预测 NOOP 占比 >= 0.5 x 标签 NOOP 占比。
#      这条是 #100（NOOP 免于死标签过滤）的唯一兑现检验；P5 在原生回放里 NOOP=0/1433。
#   O3 不是背题：held-out top1_mode >= in-corpus top1_mode - 0.10。
#   O4 PRODUCE 不再被饿死：in-corpus 预测 PRODUCE 占比 >= 0.5 x 标签 PRODUCE 占比。
#      P5 是 0.102/0.262 = 0.39 倍；0.5 倍是"标签补齐后至少要有方向性改善"的下限，
#      真正的 PRODUCE 判据在原生回放（P8 N2），不在这里。
#   只报不判（INFO）：held-out 各 head top1，含 target_cell。cell 头在 bc3c 上有监督
#   （2031 行/58 个粗目标）却只有 0.006，这一档不作门槛，免得又把它算成胜负原因。
#
# 四条全过才授权 P8 原生回放（runs/_p8_replay_bc4.sh）；任一不过就报数字并停下。
# 配方与 P5/A 臂一致：batch 8、lr 3e-4、--no-balance（均衡配方会把稀有模式顶成掩码
# argmax，见 ra2-bc-balance-recipe-collapse）、--rule-card none（卡片 A/B 判负，
# 主干保留但不作为本轮变量）。epochs=8：bc4 约 1.6 万行，8 epoch 的优化步数与
# P5 在 4090 行上跑 20 epoch 同量级（~1.6 万步）。
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
TAG=bc4
CORPUS=runs/commander_${TAG}.npz
EPOCHS=8
BATCH=8
LR=3e-4
SEEDS="0 1 2"
TRAIN=runs/abl/train_${TAG}.npz
VAL=runs/abl/val_${TAG}.npz
EVAL_LOG=runs/${TAG}_prior_eval.log

say() { echo "===== ${TAG}PRIOR $* $(date '+%H:%M:%S') ====="; }

[ -f "$CORPUS" ] || { say "NO_CORPUS $CORPUS"; exit 2; }
say "GATES first (fail>0 就不许训练；这一步也防住波次 A 的临时合并)"
"$PY" runs/_check_corpus_gates.py --npz "$CORPUS"
[ $? -eq 0 ] || { say "BLOCKED corpus fails gates"; exit 3; }

say "SPLIT (按局分组，seed 7)"
"$PY" runs/_abl_slice.py --in "${TAG}=${CORPUS}" --val-frac 0.15 --seed 7 \
  || { say "SPLIT_FAIL"; exit 4; }

for S in $SEEDS; do
  say "TRAIN seed=$S -> runs/${TAG}_prior_s${S}.pt"
  "$PY" -u env/train_commander_bc_v2.py --data "$TRAIN" \
    --out "runs/${TAG}_prior_s${S}.pt" --epochs "$EPOCHS" --batch-size "$BATCH" \
    --lr "$LR" --no-balance --rule-card none --seed "$S" \
    > "runs/_${TAG}_prior_s${S}.out.log" 2>&1
  rc=$?
  say "TRAIN seed=$S rc=$rc"
  [ -f "runs/${TAG}_prior_s${S}.pt" ] || { say "NO_OUT seed=$S rc=$rc"; exit 5; }
done

say "EVAL"
ARGS=()
for S in $SEEDS; do ARGS+=("--model" "s${S}=runs/${TAG}_prior_s${S}.pt"); done
ARGS+=("--model" "p5_ref=runs/commander_p5.pt")
"$PY" runs/_abl_eval.py "${ARGS[@]}" \
  --val "in-corpus=${TRAIN}" --val "held-out=${VAL}" \
  --batch-size 64 > "$EVAL_LOG" 2>&1
rc=$?
say "EVAL rc=$rc log=$EVAL_LOG"
[ $rc -eq 0 ] || { grep -a "Traceback\|Error" "$EVAL_LOG" | tail -10; exit 6; }

"$PY" - "$EVAL_LOG" "$SEEDS" <<'PYEOF'
import ast
import collections
import re
import statistics
import sys
from pathlib import Path

log_path, seeds = sys.argv[1], sys.argv[2].split()
mix: dict[tuple[str, str], dict] = {}
top1: dict[tuple[str, str], dict] = {}
for line in Path(log_path).read_text(errors="replace").splitlines():
    parts = line.split()
    if len(parts) < 4:
        continue
    model = tier = None
    for p in parts[:4]:
        if p.startswith("model="):
            model = p.split("=", 1)[1]
        elif p.startswith("tier="):
            tier = p.split("=", 1)[1]
    if model is None or tier is None:
        continue
    if line.startswith("ABL_MIX "):
        lm = re.search(r"label=(\{[^{}]*\})", line)
        pm = re.search(r"pred=(\{[^{}]*\})", line)
        if lm and pm:
            mix[(model, tier)] = {"label": ast.literal_eval(lm.group(1)),
                                  "pred": ast.literal_eval(pm.group(1))}
    elif line.startswith("ABL_EVAL "):
        for p in parts:
            if p.startswith("top1_mode="):
                top1.setdefault((model, tier), {})["mode"] = float(
                    p.split("=", 1)[1])

MAX_GAP, MIN_NOOP, MIN_PRODUCE, MAX_GEN_LOSS = 0.15, 0.5, 0.5, 0.10


def per_seed(fn):
    out = [fn(mix[("s%s" % s, "in-corpus")]) for s in seeds
           if ("s%s" % s, "in-corpus") in mix]
    if not out:
        return None
    return statistics.mean(out), max(out) - min(out), len(out)


def ratio(m, mode):
    return m["pred"].get(mode, 0.0) / max(1e-9, m["label"].get(mode, 0.0))


bars = collections.OrderedDict()
got = per_seed(lambda m: max((abs(m["pred"].get(k, 0.0) - v)
                              for k, v in m["label"].items()), default=0.0))
if got:
    bars["O1_no_single_class_collapse"] = (
        got[0] <= MAX_GAP,
        "mean=%.3f spread=%.3f n=%d  bar: max|pred-label| <= %.2f"
        % (got[0], got[1], got[2], MAX_GAP))
for name, mode, want in (("O2_pred_vs_label_NOOP", "NOOP", MIN_NOOP),
                         ("O4_pred_vs_label_PRODUCE", "PRODUCE", MIN_PRODUCE)):
    got = per_seed(lambda m, mo=mode: ratio(m, mo))
    if got:
        bars[name] = (got[0] >= want,
                      "mean=%.3f spread=%.3f n=%d  bar: pred/label >= %.1f"
                      % (got[0], got[1], got[2], want))
gen = []
for s in seeds:
    a = top1.get(("s%s" % s, "in-corpus"), {}).get("mode")
    b = top1.get(("s%s" % s, "held-out"), {}).get("mode")
    if a is not None and b is not None:
        gen.append(b - a)
if gen:
    bars["O3_heldout_minus_inc"] = (
        statistics.mean(gen) >= -MAX_GEN_LOSS,
        "mean=%+.3f spread=%.3f n=%d  bar: >= -%.2f"
        % (statistics.mean(gen), max(gen) - min(gen), len(gen), MAX_GEN_LOSS))

fails = 0
for name, (ok, detail) in bars.items():
    fails += 0 if ok else 1
    print("BC4_PRIOR_BAR %-26s %s %s" % (name, "PASS" if ok else "FAIL", detail))
ref = mix.get(("p5_ref", "in-corpus"))
if ref:
    print("BC4_PRIOR_REF p5_noop_ratio=%.3f p5_produce_ratio=%.3f (P5 is the "
          "number these bars were set against)"
          % (ratio(ref, "NOOP"), ratio(ref, "PRODUCE")))
for tier in ("in-corpus", "held-out"):
    for s in seeds:
        m = mix.get(("s%s" % s, tier))
        if m:
            print("BC4_PRIOR_MIX seed=%s tier=%-9s label=%s pred=%s"
                  % (s, tier, m["label"], m["pred"]))
for s in seeds:
    if ("s%s" % s, "held-out") in top1:
        print("BC4_PRIOR_INFO seed=%s heldout_top1_mode=%.3f "
              "cell/head top1 只报不判（见 ABL_EVAL）"
              % (s, top1[("s%s" % s, "held-out")]["mode"]))
print("BC4_PRIOR_VERDICT bars=%d fail=%d" % (len(bars), fails))
sys.exit(1 if fails or not bars else 0)
PYEOF
VRC=$?
if [ $VRC -ne 0 ]; then
  say "STOP: 先验未过预注册判据（阈值不许事后改），不授权 P8"
  exit $VRC
fi
echo "next: bash runs/_p8_replay_bc4.sh   # 原生回放 N1-N4，env127，--handicap 0"
say "DONE"
