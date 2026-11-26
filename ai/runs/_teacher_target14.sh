# target13 判据 (2026-10-22, 4 臂 × 2 局 × 6000 决策) 结果:
#   123 零假拉黑: PASS (8 局 ADAPTER_BAN=0, illegal_max=0)
#   124 防线落地: PASS (每局 first=100~150, max=2)
#   125 车厂 @1500 存活: 仅 env3 两局 (勉强)
#   126-129 FAIL: 最长 2370, 0 胜; 130 铁律 PASS
#
# target13 读盘根因 (决定性一条):
#   * 防线是唯一活到终局的自有建筑, 但 yard=N 时 def=2 仍在 —— actions.py
#     place_pending 用 `order = np.argsort(-d)` 把建筑放在 31×31 查询窗的**最远格**,
#     Pill Box 停在离车厂 10~15 格处, 打不到正在拆基地的部队。
#   * env1 ep2: step 300 敌军 13 个进到 4.5 格, 31 个守军在基地边; 400 时
#     "d_enemy_min=45.3" 判成空旷, 全军出门 (army_near 6/36, 中位 22 格), 下一波
#     500 决策进基地, 550 车厂被拆、600 车厂+重工全灭。10 格警戒圈是在敌人开火
#     线里面, 不是外面。
#
# target14 改动:
#   * actions.py: 防御类建筑 (Pill Box/Sentry Gun/Prism/Tesla/Flak/Gatling)
#     改为最近优先 (np.argsort(d)), 并打印 PLACE_DBG near/far=x,y 供判读;
#     普通建筑保持最远优先。
#   * commander_teacher.py: DEFENSE_TARGET 2 -> 4 (500×4, 两个方向各两座);
#     BASE_THREAT_CELLS 10 -> 16 (下一波在 16 格内就必须在家应战)。
#
# target14 判据 (#131-138):
#   131 零假拉黑: ADAPTER_BAN 不得出现本局生产过的类型; illegal_max=0
#   132 防线 4 座全部落地 (@2500 前), 且 judge 的 place near>0; near 格坐标集中在
#       车厂附近 (坐标跨度 <=8) in >=2 局
#   133 车厂 @1500 存活 in >=3 局; War Factory @1500 存活 in >=2 局
#   134 >=2 局过 3000; >=1 局到 6000
#   135 enemy_bld_hp 出现下降 (我们真的打掉东西) in >=1 局
#   136 >=1 胜
#   137 铁律: 零 HARVEST, <=2 狗, 无 DEAD_INSTANCE; 开局超时 <=1 次/臂且重试后完成
#   138 军队不再全弃家: DAGGER_DEF 采样里 army_near/army 中位数 >=0.5 (army>=8 时)
#
# 臂与 target13 相同 (env4 开局放置卡死仍未修); 每局进程重启, 开局超时重试 1 次。
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=target14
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
