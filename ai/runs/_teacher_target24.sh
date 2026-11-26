# target24 攻击目标价值下限探针 (2026-10-22): 测"只打值钱的目标"这一条。
#
# target23 读出来的事实 (本批的前提, 不重复验证):
#   * 科技线健康: 4/4 局 hq+lab 站住 (350-400 / 500-600), 4/4 局买到 Prism Tank
#     (first 474/477/560/984), 卫生全绿 (illegal_max=0 bans=[] harvest=0
#     dog_press_max=2 bad_press=-)。
#   * 局部优势门本身没起到保护作用: 159 个样本里 strike=153、pocket_min 从
#     决策 300 起恒为 0。原因是 map 上"最便宜的口袋"永远是 0 价值的东西 ——
#     rulesmd 有 360 行 Cost=0 ([TRUCKA] Truck / 路灯 / 民房), 敌方自家墙
#     ([GASAND] 25、[GAWALL]/[NAWALL] 100) 也低于任何门槛。_attack_target 按
#     优先级扫, 有价值的都打不动时就落到垃圾上。
#   * 后果量出来了: env3/env5 77 次 attack-visible-target, d_army_med_max
#     38.9/37.0, hp_drop 只有 603/45, 200 决策内掉兵 12/16, 老家 2150/2250
#     跌破 8 座; env1/env2 一次没出门, 1750/1150 就被平推。
#   * 另一个数也解释了为什么"少打"没换来存活: 全局门 atk_ok 在 159 个样本里
#     只开了 1 次 (def_val 6400->23200 单调涨, 我方 atk_val 5000-17000 反复被
#     消耗) —— 仗是在家门口被消耗掉的, 不是出门被打掉的。
#
# 教师侧新增 ATTACK_MIN_VALUE=200 (rulesmd [GI] 是敌方账本上最便宜的真实单位):
# _attack_target 先跳过自身造价低于门槛的候选, 再谈口袋。防守方在家打袭击者的
# attack-raider 分支不走这条路, 不受影响。
# DAGGER_DEF 新增 props=<低于门槛的可见目标数> tgt=<选中目标:自身造价:口袋>
# tfirst=<优先级首位>。
#
# 判据 (#193-197):
#   193 下限确实在咬: props_max>0 (洞确实在图上), 且 strike 显著低于 target23
#       的 153/159; tgt= 里不允许出现 Cost<200 或 "?"。
#   194 不为垃圾出门: d_army_med_max 应低于 target23 同臂 (env3 38.9 / env5
#       37.0); attack_visible 决策数下降但不应全线为 0 (0 就是 target17 的死守)。
#   195 存活: 本批上限 2500, 判 4 臂 horizon 与 own bld first<8 是否不早于
#       target23 (1150/1750/2150/2250); army_collapse_max < 19。
#   196 战果: hp_drop_max >= 603 且这次要落在 tgt= 真目标上; bld_drop >= 1。
#   197 不回归: 卫生四项 + 科技线 hq/lab stood >=3 局、prism 按压 >0。
#
# 2500 决策 ~= 400s/1500 -> 每局 ~11 分钟, 4 臂并行 ~= 12 分钟。
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=target24
EPS=1
STEPS=2500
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
  env/eval_commander_bc.py env/extract_rules.py runs/_target13_judge.py || exit 1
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
