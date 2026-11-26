# target16 判读 (2026-10-22, 8 局全负): #147-150/#152/#154 过, #151(>=1 胜) 0/8,
#   #153 enemy_bld_hp 只有回血式小跌. 决定性读盘:
#   * probe2: 命令路径没问题, 4 单位压到 1.0 格, sentry gun 400->107; 但守军
#     (e_units 21->32) 把突击组磨死, 建筑按 ~8hp/s 回修到 400.
#   * target16 env1 ep1: 227 次 attack-visible, 76 单位中位距 41.7 格, 0 座敌
#     建筑被毁; 敌方 bld 5->45, 兵 25->81; 最后 1/3 时段 145 次 attack-raider
#     vs 17 次 attack-visible, 基地 15->6.
#   * BlackHawk 22-43 次/局 (22k-43k 信用点), 0 结构战果.
#
# target17 改动:
#   * _attack_priority: 矿车(0) > 软建筑(1) > 防御建筑(2) > 单位(3). 打掉敌方
#     收入才能压住回修与补兵; 防御建筑放到单位同层, 避免整队撞进交叉火力.
#   * _army_committed: 中位距 >24 格且 >=8 战斗单位 = 已投入. 已投入时 16 格
#     警戒圈的 raider 不再召回全军 (只有 <=10 格的破门才回防), 攻击价值门也不
#     再把已出门的军队钉在原地.
#   * _first_item: 跳过 QueueKind.AIRCRAFT (BlackHawk 资金黑洞).
#   * 适配器: limbo 对象不进命令池/计数; _result 读一次 ring 的 settled ERROR
#     (code=90 = perform() 在缺失/limbo 指针上抛异常, 后续对象全部丢命令).
#
# target17 判据 (#155-161):
#   155 飞行器采购 presses=0 全部 8 局 (生产标签里无 "BlackHawk"/分类 AIRCRAFT)
#   156 >=4 局出现敌方建筑被毁 (enemy_bld 计数下降, 不是 hp 小幅回血)
#   157 >=1 胜
#   158 卫生无回归: ADAPTER_BAN=0(本局生产过的类型), illegal_max=0, harvest=0,
#       <=2 狗, 无 DEAD_INSTANCE
#   159 >=4 局超过 3000 决策
#   160 矿车目标生效: attack-visible 的 target 命中 Miner 的比例 >0, 且敌方
#       mobile 峰值不再单调增长 (对照 target16 25->81)
#   161 命令状态改动无回归: 每局 commands=0 的 ok 比例不高于 target16, 若出现
#       "engine error" 拒绝则记录 code
#
# 臂与 target14/15/16 相同; 每局进程重启, 开局超时重试 1 次。
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=target17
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
