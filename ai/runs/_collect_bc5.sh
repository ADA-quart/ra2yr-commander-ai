#!/bin/bash
# bc5 教师语料重采 (#66) —— v2 target_cell 掩码与教师空闲动作修复后的第一套干净语料。
#
# 为什么 bc4 作废（不是"数据少一点"，是动作空间把教师的核心动作判成非法）：
#   * v2 的 target_cell 掩码是 passable ∩ known，而教师的 SCOUT 故意选"最远的
#     可通行格"，那个格子几乎必然未探索 → 每一条 SCOUT 都被判非法。采集器
#     316/316、P7 评测 631/631，一比一吻合。
#   * 非法教师动作被静默换成默认 NOOP、且不计入样本（dagger_commander.py:441-442），
#     于是 bc4 里既没有 SCOUT 标签、也没有 NOOP 标签；P7 那个"教师 NOOP 42%"
#     就是这 631 条被吞掉的 SCOUT。
#
# 本批的修复（已离线验证）：
#   * native_commander_adapter.v2_cell_valid：已知格按通行性、未知格一律可点。
#     点进迷雾是合法操作（引擎自己寻路），既不该禁侦察，也不该用隐藏地形去判。
#   * _order_cell_ok：执行器接受迷雾格命令，规则侧选目标仍用真实通行性。
#   * commander_teacher：空闲时 SCOUT 每 40 帧（窗口 10）重发一次，其余空闲
#     决策走 hold-no-target → 真正的 NOOP 标签。
#   单局探针（300 决策）实测：98 行里 SCOUT 23 / NOOP 31 / BUILD 38 / PRODUCE 6，
#   98/98 全部 mask 内可监督，exec==teacher 98/98。
#
# 因此本批判据仍是**语料形状**（阈值不因本批结果改动）：
#   runs/_check_corpus_gates.py 必须 fail=0，且合并后 SCOUT 监督行 > 0。
#
# 教师/采集器本批期间只读，md5 硬钉（漂移即 ABORT）：
#   commander_teacher.py        7a5724f3f42007d99231807eb94f4377
#   native_commander_adapter.py ca2da441f94e01e4bb0d1a6707c87614
#   dagger_commander.py         d9f90e932b60f5caca20fa7a78c0a544
#   commander_observation.py    f3c3aba0e7a9081f7a42bedab37e0a0f
#   merge_commander.py          5e3f2dbee2830f1a36a8c73caf4a3f02
# 基线：runs/commander_bc3.npz md5=b4f8e6a31494c67931939811668356bb（只读，不许改）。
#
# 配方与 bc3/bc4 完全一致（--exec teacher --sample-every 8 --units 8 --ai-players 1
# --ai-difficulty 0 --handicap 0 --scenario none --frame-skip 10，
# RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1），只有臂/局数与标签形状变。
#
# 时长账（1500 决策 = 241s，4 臂并行，每臂 4 局串行、每局独立进程）：
#   * 快路：死局为主 → 每局 240-330s，整批 ~22 分钟。
#   * 慢路：有臂活到 6000 决策 → 每局 ~964s，整批 ~65 分钟。
#   预算 70 分钟封顶。--sample-every 8 的去重守卫比的是未加 cell 的 correction.tuple()，
#   若合并行数 > 40000 就是这个假设破了，先停下查采样点。
#
# 开批需要手动武装：touch runs/_bc5_armed（TaskStop 只杀子进程，驱动 bash 会活着
# 开下一臂，所以每次起工前都重新查这个标记 + _instance_guard）。
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=bc5
EPS=4
STEPS=6000
MAX_ROWS=40000
ARMED=runs/_${TAG}_armed
ARMS=${ARMS:-"env1:arctic_circle env2:dry_heat env3:arctic_circle env5:dry_heat"}
PIN_TEACHER=7a5724f3f42007d99231807eb94f4377
PIN_ADAPTER=ca2da441f94e01e4bb0d1a6707c87614
PIN_COLLECTOR=d9f90e932b60f5caca20fa7a78c0a544
PIN_OBS=f3c3aba0e7a9081f7a42bedab37e0a0f
PIN_MERGE=5e3f2dbee2830f1a36a8c73caf4a3f02

say() { echo "===== ${TAG} $* $(date '+%H:%M:%S') ====="; }
md5() { md5sum "$1" | cut -d' ' -f1; }
need_armed() {
  [ -f "$ARMED" ] || { say "DISARMED: touch $ARMED 才会继续（本臂未起）"; exit 1; }
}

say "PREFLIGHT"
need_armed
for P in env/commander_teacher.py:$PIN_TEACHER \
         env/native_commander_adapter.py:$PIN_ADAPTER \
         env/dagger_commander.py:$PIN_COLLECTOR \
         env/commander_observation.py:$PIN_OBS \
         env/merge_commander.py:$PIN_MERGE; do
  f=${P%%:*}; want=${P##*:}; got=$(md5 "$f")
  echo "md5 ${f#env/}=$got $([ "$got" = "$want" ] && echo PINNED || echo DRIFT-ABORT)"
  [ "$got" = "$want" ] || exit 1
done
echo "md5 record_commander_harness.py=$(md5 env/record_commander_harness.py)"

for A in $ARMS; do
  i=${A%%:*}
  m=$(md5 "instances/$i/libra2yrcpp.dll")
  echo "$i dll=$m $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH-ABORT)"
  [ "$m" = "$CANON" ] || exit 1
  "$PY" runs/_instance_guard.py --instance "$i" || { say "GUARD_BUSY $i"; exit 1; }
done
N=$(powershell -NoProfile -Command '(Get-Process gamemd-spawn-ra2yrcpp -ErrorAction SilentlyContinue | Measure-Object).Count' | tr -d '\r')
echo "gamemd_before=$N"
[ "${N:-9}" -eq 0 ] || { echo "RESIDUAL-GAMEMD-ABORT ($N alive)"; exit 1; }

# 批前门禁：五个离线测试 + 体检脚本自测必须全绿（它们各自的断言就是这轮修补的定义）。
# `runs/_gates_selftest.py` 是"体检工具的体检"：它证明门禁能对一份形状正确的 v4
# 语料全绿（否则 70 分钟的引擎时间会被脚本 bug 假报警拦死），也能抓到真泄漏。
# `env/test_fog_target_cell.py` 是本轮新增：未知格可点、已知阻挡仍禁、掩码位数。
"$PY" -m py_compile env/actions.py env/ra2_env.py env/dagger_commander.py \
  env/native_commander_adapter.py env/commander_teacher.py \
  env/commander_observation.py env/merge_commander.py \
  env/train_commander_bc_v2.py env/test_fog_target_cell.py || { say "COMPILE-FAIL"; exit 1; }
for T in env/test_dagger_labels.py env/test_obs_fairness.py \
         env/test_rule_card.py env/test_bc_seed.py \
         env/test_fog_target_cell.py \
         runs/_gates_selftest.py; do
  "$PY" "$T" > "runs/_${TAG}_${T##*/}.out" 2>&1 \
    && say "OFFLINE_OK $T" \
    || { say "OFFLINE_FAIL $T (见 runs/_${TAG}_${T##*/}.out)"; exit 1; }
done
"$PY" -m env._commander_teacher_test || { say "TEACHER-SUITE-FAIL"; exit 1; }
say "preflight=OK"

run_worker() {
  local INST=$1 MAP=$2
  local LOG=runs/dagger_${TAG}_${INST}.out.log
  : > "$LOG"
  for EP in $(seq 1 "$EPS"); do
    need_armed
    "$PY" runs/_instance_guard.py --instance "$INST" >> "$LOG" 2>&1 || {
      echo "===== ${TAG} ${INST} GUARD_BUSY ep=${EP} 停下 =====" >> "$LOG"; exit 1; }
    echo "===== ${TAG} ${INST} ${MAP} ep=${EP} diff=0 =====" >> "$LOG"
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 "$PY" -u env/dagger_commander.py \
      --instance "$INST" --map "$MAP" --exec teacher \
      --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
      --ai-difficulty 0 --handicap 0 \
      --scenario none --frame-skip 10 \
      --out "runs/dagger_${TAG}_${INST}_ep${EP}.npz" >> "$LOG" 2>&1
    rc=$?
    if [ "$rc" -eq 5 ] || [ "$rc" -eq 6 ]; then
      echo "===== ${TAG} ${INST} ep=${EP} opening_rc=$rc RETRY =====" >> "$LOG"
      RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 "$PY" -u env/dagger_commander.py \
        --instance "$INST" --map "$MAP" --exec teacher \
        --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
        --ai-difficulty 0 --handicap 0 \
        --scenario none --frame-skip 10 \
        --out "runs/dagger_${TAG}_${INST}_ep${EP}.npz" >> "$LOG" 2>&1
      rc=$?
    fi
    echo "===== ${TAG} ${INST} ep=${EP} exit=$rc =====" >> "$LOG"
  done
}

for A in $ARMS; do
  run_worker "${A%%:*}" "${A##*:}" &
done
wait
say "COLLECTED"
say "POSTFLIGHT teacher_md5=$(md5 env/commander_teacher.py) adapter_md5=$(md5 env/native_commander_adapter.py) collector_md5=$(md5 env/dagger_commander.py) obs_md5=$(md5 env/commander_observation.py)"
[ "$(md5 env/commander_teacher.py)" = "$PIN_TEACHER" ] || say "WARN 教师代码在批中变了"
[ "$(md5 env/native_commander_adapter.py)" = "$PIN_ADAPTER" ] || say "WARN 适配器在批中变了"
[ "$(md5 env/dagger_commander.py)" = "$PIN_COLLECTOR" ] || say "WARN 采集器在批中变了"
[ "$(md5 env/commander_observation.py)" = "$PIN_OBS" ] || say "WARN 观测编码器在批中变了"
grep -h "DAGGER_TERMINAL\|DAGGER_FLAGS_MISSING" runs/dagger_${TAG}_env*.out.log | tail -20
echo "terminal_episodes=$(grep -hc 'DAGGER_TERMINAL' runs/dagger_${TAG}_env*.out.log | awk '{s+=$1} END {print s+0}')/$((EPS * $(echo $ARMS | wc -w)))"
echo "episode_npz_count=$(ls runs/dagger_${TAG}_env*_ep*.npz 2>/dev/null | wc -l)"

"$PY" -u env/merge_commander.py \
  --data runs/dagger_${TAG}_env*_ep*.npz \
  --out runs/commander_${TAG}.npz \
  --report runs/merge_${TAG}.report.json

NROWS=$("$PY" -c "
import numpy as np
with np.load('runs/commander_${TAG}.npz', allow_pickle=False) as d:
    print(len(d['label_mode']))
" 2>/dev/null)
echo "merged_rows=$NROWS"
[ "${NROWS:-0}" -gt "$MAX_ROWS" ] && { say "采样点疑似破防 rows>$MAX_ROWS，先别训练"; exit 1; }

# bc5 专属门（写于本批数据落盘之前）：SCOUT 是这轮修复的目标动作，必须有监督行。
# NOOP 的门在 _check_corpus_gates.py 里（bc4 时已预先注册）。
"$PY" - <<'PYEOF'
import sys
import numpy as np
with np.load('runs/commander_bc5.npz', allow_pickle=False) as d:
    lab = np.asarray(d['label_mode']).astype(np.int64)
    mm = np.asarray(d['mask_mode']) > 0
sup = mm[np.arange(len(lab)), lab]
scout = int(np.count_nonzero((lab == 8) & sup))
noop = int(np.count_nonzero((lab == 0) & sup))
print("BC5_LABELS scout_supervised=%d noop_supervised=%d rows=%d"
      % (scout, noop, len(lab)))
if scout <= 0:
    print("GATE scout_labels FAIL supervised=0 (bc4 的修复没有生效)")
    sys.exit(3)
print("GATE scout_labels PASS")
PYEOF
SRC=$?
if [ "$SRC" -ne 0 ]; then
  say "BLOCKED: SCOUT 标签为 0，不许进训练"
  exit "$SRC"
fi

say "GATES (#90-95 + 本轮雾格/空闲修复，阈值写死)"
"$PY" runs/_check_corpus_gates.py --npz runs/commander_${TAG}.npz
GRC=$?
if [ "$GRC" -ne 0 ]; then
  say "BLOCKED: 语料未过门禁，不许进训练（fail 行见上）"
  exit "$GRC"
fi
echo "next: $PY -u env/train_commander_bc_v2.py --data runs/commander_${TAG}.npz \\"
echo "        --out runs/commander_${TAG}.pt --epochs 3 --no-balance --seed 0"
say "DONE"
