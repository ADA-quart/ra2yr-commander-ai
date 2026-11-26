# target12 判据 (2026-10-22, 4 臂 × 2 局 × 6000 决策) 结果:
#   116 零 Chrono Ivan 按下: PASS (0); 零 Allied 建筑 ADAPTER_BAN: PASS
#   117 单位黑名单 <=3/局: PASS-ish, 但 4 个都是**假拉黑** (GI / Grizzly /
#       Guardian GI / IFV / Chrono Miner 全部在本局生产过, 单窗口静默即入黑名单)
#   118 bld>=8 @1500 in >=2 局: PARTIAL (env3 bld=7 @2450, 2 电厂出现)
#   119 enemy_bld_hp 降 25%: FAIL; 120 过 3000: FAIL (1528~2700); 121 胜: FAIL (0)
#   122 铁律: 基本 PASS (1 次 object not found 放置错误)
#
# target12 读盘根因:
#   * 假拉黑: 探针只有 1 个 20 决策窗口, 队列忙/矿车收入/别的采购 bump seq 都能
#     让一个真按钮在静默窗口后被永久封死。适配器已改 3 连窗口 + 已生产过永不拉黑
#     + 本类型对象计数作为证据 (离线套件 ADAPTER_BAN fails=3 通过)。
#   * 车厂/基地在 700~1350 决策被拆: 四臂终局 own_bld=0, 敌 27~40 建筑。教师
#     只有 4 角色 + 2 炼油 + 2 车厂 + depot, 没有任何静态防御。
#
# target13 改动: 静态防线 (rulesmd [GAPILL] Allied Pill Box / [NALASR] Soviet
#   Sentry Gun, 500, TechLevel 1) ×2, 排在 build-role / rescue 之后,
#   build-scale 之前; 造价+1500 预备金 <= 银行; 已 standing 按对象计数, 被拆会补。
#
# target13 判据 (#123-130):
#   123 ADAPTER_BAN 里不得出现 GI/Grizzly/IFV/Chrono Miner 等本局生产过的类型;
#       每局 illegal <=3
#   124 DAGGER_PROD bld 含 "Pill Box"/"Sentry Gun" 且 >=1 @1500 in >=2 局
#       (target=2, 放置节奏允许只落 1 座)
#   125 车厂 (Construction Yard) 存活 @1500 in >=2 局; War Factory 存活 @1500 in >=1
#   126 bld>=9 @2500 in >=2 局
#   127 >=2 局过 3000
#   128 >=1 局到 6000
#   129 >=1 胜
#   130 铁律: 零 HARVEST, <=2 狗, 无 DEAD_INSTANCE; 开局超时只允许 1 次/臂且重试后完成
#
# 臂与 target12 相同 (env4 开局放置卡死仍未修); 每局进程重启, 开局超时重试 1 次。
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=target13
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
