# target14 判据 (2026-10-22, 4 臂 × 2 局 × 6000 决策) 结果:
#   131 零假拉黑 PASS; 132 防线 4 座近置 PASS (near 坐标全部集中在车厂边);
#   133 车厂 @1500 存活 5/8 PASS; 134 过 3000 共 2/8 (env3 3835 最长);
#   135/136 FAIL (enemy_bld_hp 从未下降, 0 胜); 137 铁律 PASS
#   138 军队在家 PASS (env3 ep1 @2500 army=79 near=74)
#
# target14 读盘根因:
#   * 采购只按"数量最多的护甲"选: 敌方步坦混编时 conscript 人数占优 -> 模态
#     护甲=步兵 -> 一直买 GI (对 heavy 仅 2.5 dps), 而 Grizzly 对 heavy 15.3。
#     env1 ep1 step 550, 39 GI 打掉敌方约 2 个, 自己剩 18, 600 车厂被拆。
#   * 攻击门槛按人头: env3 ep1 @2500 有 79 个单位在家 (near=74), 敌方约 40,
#     79 < 2.0×40 差 1 个, 永不进攻; 敌方长到 43 建筑 / 30200 HP,
#     attack-visible-target 全场只按了 6 次。
#
# target15 改动 (commander_teacher.py):
#   * HEAVY_ARMOR=4: 视野内只要有任一 heavy 及以上护甲 (4/5), 采购目标直接切
#     到 heavy 列, 不再被步兵多数票拉走。
#   * _force_value(): 双方兵力按单位造价 (credits) 计权; _attack_allowed 的
#     固定地板改 ATTACK_VALUE=6000 (30 GI 或 8.5 Grizzly), 比率 2.0 -> 1.5。
#   * judge 增加 DAGGER_PROD press= 统计, 用于看采购是否真的转向装甲。
#
# target15 判据 (#139-146):
#   139 零假拉黑: ADAPTER_BAN 不得出现本局生产过的类型; illegal_max=0
#   140 防线 4 座落地 @2500, judge place near>0 in >=2 局
#   141 车厂 @1500 存活 in >=3 局 (不倒退于 target14 的 5/8)
#   142 采购转向装甲: presses 里 "Grizzly Battle Tank" > 0 in >=2 局;
#       且 >=1 局 Grizzly 次数 >= GI/G.I. 次数
#   143 >=2 局过 3000; >=1 局到 6000
#   144 enemy_bld_hp 出现下降 in >=1 局
#   145 >=1 胜
#   146 铁律: 零 HARVEST, <=2 狗, 无 DEAD_INSTANCE, 开局超时 <=1 次/臂且重试后完成;
#       出笼: >=1 局 attack-visible-target >= 20 (target14 最高 6)
#
# 臂与 target14 相同; 每局进程重启, 开局超时重试 1 次。
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=target15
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
