# target17 停批判读 (2026-10-22, 用户指示停批改召回逻辑):
#   env2 dry_heat 两局先结束, 都是 loss (step 1951/1685, own_bld=0)。
#   决定性读盘: 两局 attack-visible-target = 0 次, attack-raider = 94/107 次;
#   army 中位距 5~14 格, enemy_bld_hp 单调 13.9K -> 22.5K。
#   即 16 格警戒圈在价值门之前无条件劫持了每一次进攻决策, 军队从未出门;
#   target17 的"中位距>24 才算投入"是鸡生蛋: 军队先被召回, 永远到不了 24。
#
# target18 改动 (commander_teacher.py):
#   * may_attack 提前到召回判断之前; may_attack 或 committed 时, 16 格 picket
#     不再召回, 只有 <=10 格破门才回防。
#   * _start_push: 每次 attack-visible 决策锁 900 帧 (~60s); 期间价值门不再
#     反悔, 交火掉到比率以下也不会被 picket 拽回家。
#   * DAGGER_DEF 增加 atk_val/def_val/atk_ok/committed, 直接看门是否打开。
#   * 未改: BlackHawk 仍然漏过 AIRCRAFT 过滤 (它是 VehicleType), 本批只观察。
#
# target18 判据 (#162-168):
#   162 召回修复生效: 8 局全部出现 attack-visible-target > 0, 记录
#       attack-raider/attack-visible 次数
#   163 军队真的出门: >=4 局 DAGGER_DEF 出现 d_army_med > 24 或 committed=1
#   164 首次建筑战果: >=1 局 enemy_bld_hp 下降 (不是回修式小跌), 或敌方
#       bld 计数下降
#   165 >=1 胜; >=2 局过 3000; >=1 局到 6000
#   166 卫生无回归: illegal_max=0, harvest=0, <=2 狗, 无 DEAD_INSTANCE,
#       ADAPTER_BAN=0 (本局生产过的类型)
#   167 门诊断: 每局记录 atk_ok=1 的步数与 attack-visible 次数是否一致; 若
#       atk_ok 从未为 1, 说明败因在价值门/经济, 不在召回
#   168 BlackHawk presses 记录 (不设通过线, 与本轮改动无关)
#
# 臂与 target14/15/16/17 相同; 每局进程重启, 开局超时重试 1 次。
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=target18
EPS=2
STEPS=6000
ARMS=${ARMS:-"env3:arctic_circle env5:dry_heat env1:arctic_circle env2:dry_heat"}

echo "===== teacher_${TAG} preflight $(date) ====="
for A in $ARMS; do
  i=${A%%:*}
  m=$(md5sum instances/$i/libra2yrcpp.dll | cut -d' ' -f1)
  echo "$i md5=$m $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH-ABORT)"
  [ "$m" = "$CANON" ] || exit 1
done
N=$(powershell -NoProfile -Command '(Get-Process gamemd-spawn-ra2yrcpp -ErrorAction SilentlyContinue | Measure-Object).Count' | tr -d '\r')
echo "gamemd_before=$N"
[ "${N:-9}" -eq 0 ] || { echo "RESIDUAL-GAMEMD-ABORT"; exit 1; }
"$PY" -m py_compile env/actions.py env/ra2_env.py env/dagger_commander.py \
  env/native_commander_adapter.py env/commander_teacher.py || exit 1
echo "compile=OK"
"$PY" env/_commander_teacher_test.py || { echo "OFFLINE-SUITE-FAILED-ABORT"; exit 1; }

run_episode() {
  local INST=$1 MAP=$2 EP=$3
  "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/dagger_${TAG}_${INST}_ep${EP}.npz"
}

run_worker() {
  local INST=$1 MAP=$2
  local LOG=runs/dagger_${TAG}_${INST}.out.log
  : > "$LOG"
  for EP in $(seq 1 "$EPS"); do
    echo "===== ${TAG} ${INST} ${MAP} ep=${EP} diff=0 =====" >> "$LOG"
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 run_episode "$INST" "$MAP" "$EP" >> "$LOG" 2>&1
    rc=$?
    if [ "$rc" -eq 5 ] || [ "$rc" -eq 6 ]; then
      echo "===== ${TAG} ${INST} ep=${EP} opening_rc=$rc RETRY =====" >> "$LOG"
      RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 run_episode "$INST" "$MAP" "$EP" >> "$LOG" 2>&1
      rc=$?
    fi
    echo "===== ${TAG} ${INST} ep=${EP} exit=$rc =====" >> "$LOG"
  done
}

for A in $ARMS; do
  run_worker "${A%%:*}" "${A##*:}" &
done
wait
echo "===== TEACHER_${TAG} DONE $(date) ====="
