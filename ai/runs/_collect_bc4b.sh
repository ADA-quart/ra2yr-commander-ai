#!/bin/bash
# bc4 波次 B —— 补 env2/env3/env5 三臂。
#
# 为什么要单独一波：波次 A（runs/_collect_bc4.sh）的四臂并行被 runs/_instance_guard.py
# 自己挡死了 —— 它把"任何 live harness"当全局忙信号（那条规则原本服务单实例 env127），
# 于是 env2/3/5 在 ep=2 各自看到兄弟臂的 dagger_commander 进程就 GUARD_BUSY 停了，
# 只有 env1 活下来继续采。守卫已改为按 `--instance` 归属判定（未声明实例的旧 harness
# 仍旧全局算忙），这里只是把剩下的三臂按同一配方补上。
#
# 与波次 A 的差别只有两处：
#   1) 批前的 `gamemd_before=0` 硬中止改成"只查我这三台实例干净"（env1 在跑是预期状态）；
#   2) 不重跑离线测试（波次 A 的 preflight 已全绿，教师/观测代码本波只读，md5 逐条比对）。
# 配方、标签形状、合并与门禁与波次 A 完全一致；合并用同一个 glob，
# 所以波次 A 落在 env1 上的四个 ep 文件会一起进 commander_bc4.npz。
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=bc4
EPS=4
STEPS=6000
MAX_ROWS=40000
ARMED=runs/_${TAG}_armed
ARMS=${ARMS:-"env2:dry_heat env3:arctic_circle env5:dry_heat"}
PIN_TEACHER=b86f555234cc9a8911c5113810e6a558
PIN_ADAPTER=29a3947f95e2045ae55965a26c67adad
PIN_COLLECTOR=d9f90e932b60f5caca20fa7a78c0a544
PIN_OBS=f3c3aba0e7a9081f7a42bedab37e0a0f
PIN_MERGE=5e3f2dbee2830f1a36a8c73caf4a3f02

say() { echo "===== ${TAG}b $* $(date '+%H:%M:%S') ====="; }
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
for A in $ARMS; do
  i=${A%%:*}
  m=$(md5 "instances/$i/libra2yrcpp.dll")
  echo "$i dll=$m $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH-ABORT)"
  [ "$m" = "$CANON" ] || exit 1
  "$PY" runs/_instance_guard.py --instance "$i" || { say "GUARD_BUSY $i"; exit 1; }
done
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
grep -h "DAGGER_TERMINAL\|DAGGER_FLAGS_MISSING" runs/dagger_${TAG}_env*.out.log | tail -20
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

say "GATES (阈值写死在 runs/_check_corpus_gates.py，先于数据)"
"$PY" runs/_check_corpus_gates.py --npz runs/commander_${TAG}.npz
GRC=$?
if [ "$GRC" -ne 0 ]; then
  say "BLOCKED: 语料未过门禁，不许进训练（fail 行见上）"
  exit "$GRC"
fi
echo "next: $PY -u env/train_commander_bc_v2.py --data runs/commander_${TAG}.npz \\"
echo "        --out runs/commander_${TAG}.pt --epochs 3 --no-balance --seed 0"
say "DONE"
