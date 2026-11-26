# target21 长局批 (2026-10-22): 三项生产修复 + target18 召回解锁后的首次结局测量。
#
# 已确认的前置 (判读完毕, 本批不重复验证):
#   * target18 4 臂 8 局跑完: 分层召回 + 60s 承诺锁确实解开了 16 格警戒圈的
#     劫持 —— attack-visible-target 由 0 次变成 130/34/31 次, env1 ep2 在
#     step 2500 army=26 near=25 出了门。但三局仍全 loss (1383/2376/3017),
#     ebld_hp 单调涨到 29600 而无建筑摧毁, 自家被推平 (bld 14->8->3, yard=N)。
#   * target20 2 臂 x 600 步: 阵营预过滤生效 (faction=Alliance bit=0x2
#     blocked=4 Intruder,Attack Dog,Soviet Engineer,Yuri Engineer, 与 rulesmd
#     对 Alliance 的禁建集合逐条一致 -> house.type_array_index 位约定成立),
#     零 item=Attack Dog, 零 ADAPTER_ABI_BAN, illegal_max=0, dogs_max=2,
#     无旋翼/固定翼采购, harvest=0, dead=0。
#   * 狗按压残留缺陷已修: 4 次按压只出 2 条狗 (在途狗对 _already_producing
#     不可见 —— 探针一见扣款就清空, 兵营队列列要到交付才显示该条目),
#     DOG_PRESS_CAP 由 4 收回 2。
#
# 判据 (#177-181):
#   177 机械无回归: 每局 ADAPTER_HOUSE_FILTER 的 blocked 含 Attack Dog; 零
#       item=Attack Dog 与 ADAPTER_ABI_BAN; DAGGER_PRESS 无飞行器条目;
#       每局狗按压 <=2 (原为 4)。
#   178 军队仍出门: 每局 attack-visible-target 或 attack-raider > 0, 且
#       >=2 局 DAGGER_DEF 出现 d_army_med > 24 或 committed=1。
#   179 首杀建筑 (本批最硬一条): >=1 局敌方 bld 计数下降, 或 ebld_hp 出现
#       台阶式跌幅 (>1500 的单次下降, 排除回修式小跌); 记下哪个臂哪一局。
#   180 结局: >=1 局胜; >=2 局过 3000 决策; >=1 局到 6000。
#   181 败因归档: 自家 bld 跌破 8 的局数、首见 yard=N 的步数与当时 army/near,
#       用来分清"基地被平推"与"军队在外面看戏"。
#   卫生: illegal_max=0, harvest=0, <=2 狗, 无 DEAD_INSTANCE, bans 仅限从未
#       成功生产过的类型。
#
# 臂与 target18 相同; 每局进程重启, 开局超时重试 1 次。
# 6000 决策 ~= 16 分钟/局 (1500 决策/241s), 2 局串行, 4 臂并行 ~= 40 分钟。
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=target21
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
  env/native_commander_adapter.py env/commander_teacher.py \
  env/eval_commander_bc.py env/extract_rules.py || exit 1
echo "compile=OK"
"$PY" -m env._commander_teacher_test || { echo "OFFLINE-SUITE-FAILED-ABORT"; exit 1; }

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