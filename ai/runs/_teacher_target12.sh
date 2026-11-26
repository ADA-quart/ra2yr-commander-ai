# target11 判据 (2026-10-22, 4 臂 × 2 局 × 6000 决策):
#   109 零 Howitzer 按下: PASS (0)
#   110 army>=25 @1200 且无 money>=1000/fac=0 空转: FAIL
#   111 2 炼油厂 + >=3 矿车 @1200 in >=2 局: PASS (env5 5 矿/2 厂)
#   112 袭击者被反击: PARTIAL (attack-raider 上线, 但整军被派去探图)
#   113 >=2 局过 3000, >=1 局到 6000: FAIL (2866/2616/1721+1407/开局卡死)
#   114 >=1 胜: FAIL (0)
#   115 铁律 (零 HARVEST, <=2 狗, 无开局超时/死实例): FAIL (env4 开局放置卡死)
#
# target11 读盘追加根因:
#   * Chrono Ivan (RequiresStolenSovietTech=yes, TechLevel=9) 被当成合法按钮,
#     env5 按了 401 次 / env1 343 / env3 279 —— 每局 12~24% 决策浪费在一个引擎
#     永远拒绝的按钮上, 同时把它身后的 build-scale 挡住 (_pending_press)。
#     生产探针把"任何别的采购导致的掉钱"当成它落地, 所以 20 决策窗口永远重开。
#   * 同一探针把 Allied Ore Refinery / War Factory / Service Depot 误拉黑:
#     建筑是渐进扣款, 收入可以盖住扣款, 20 决策内 money 不降 -> 永久黑名单,
#     之后第二炼油厂/第二车厂再也造不出来。
#   * SCOUT 用 GroupMode.ALL 把整支军队派到最远格, 穷的时候每决策都按。
#   * env4 开局第一个建筑后再无放置尝试 (place_attempts={}), 整臂报废。
#
# target12 改动 (判据 #116-122):
#   116 零 Chrono Ivan 按下; 零 ADAPTER_BAN item=Allied* (建筑永不拉黑)
#   117 真实单位按下数 (不含 Chrono Ivan) >= 2x target11 >=2 局;
#       单位黑名单 <=3 个/局 (死按钮 20 决策内收敛)
#   118 bld>=8 @1500 in >=2 局 (第二电厂 + 扩编真正落地)
#   119 army>=40 @2500 in >=1 局; enemy_bld_hp 从首个采样下降 >=25% in >=1 局
#   120 >=2 局过 3000, >=1 局到 6000
#   121 >=1 胜
#   122 铁律: 零 HARVEST, <=2 狗, 无 DEAD_INSTANCE; 开局超时只允许 1 次且重试后完成
#
# 臂: env4 开局放置卡死, 本批换 env2; 其余不变。每局进程重启, 开局超时重试 1 次。
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=target12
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
