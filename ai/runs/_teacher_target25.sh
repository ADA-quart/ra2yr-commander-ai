# target25 战利品/口袋交换比探针 (2026-10-22): 测"只打值得的仗"这一条。
#
# target24 读出来的事实 (本批的前提, 不重复验证):
#   * 价值下限确实咬住了: props=11-27 (图上真有 360 行 Cost=0 那类垃圾),
#     175 个样本 strike=139, 且 tgt= 选中的全是值钱目标 (war_miner /
#     shipyard / battle_bunker / tesla_coil / terror_drone / engineer),
#     没有一个 "?" 或 Cost<200。#193 过。
#   * 但"打得起"不等于"打得值"。env2 在 step 2000 读到
#     tgt=war_miner:1400:14200 —— 军队 30000 造价 (52 个单位) 满足
#     30000 >= 1.5x14200, 全局门也开了 (dv=16300), 于是全军压上一辆被一个
#     营护着的矿车: 150 决策后只剩 10 个单位, enemy_bld_hp 20256 -> 20350
#     (对面还在涨)。#194/196 的"掉兵"与"拆不动"同时成立。
#   * env2 是 4 臂里唯一带着老家跑到 2500 上限的 (bld=15, 兵营+战车工厂
#     站着, army_max=54) —— 这就是本批的存活基准。
#   * 离线把 target24 的 139 条 tgt= 样本按 造价/口袋 排序: 0.5 这条线留下
#     55 条合理交易 (孤立矿车 1400/1400 这类), 拒掉 84 条 (最差 600/8000、
#     1400/15350、500/5300)。
#
# 教师侧新增 ATTACK_PRIZE_RATIO=0.5: _attack_target 在 (a) 造价下限
# ATTACK_MIN_VALUE、(b) army >= ATTACK_RATIO x 口袋 之后, 再要求
# 目标自身造价 >= 0.5 x 口袋 —— 打的就是口袋本身 (孤立单位、脱离主体的矿车)
# 才放行; 站在重兵圈里的单兵/单车被否。三条都不过 -> None -> 不下 ATTACK,
# 也不写 push 闩锁。attack-raider (在家打袭击者) 分支不走这条路, 不受影响。
#
# 判据 (#198-202):
#   198 交换比门在咬: 4 臂 bad_trade=0、trade_min >= 0.5; tgt= 里不再出现
#       1400/14200 这类"一辆车换一个营"。
#   199 不是死守: strike > 0 且 < 样本数 (全 0 = target17 的死守, 全 1 = 门
#       没生效); attack_visible 决策数下降但 army_collapse_max <= 10。
#   200 存活: >=2 臂走到 2500 上限且 own bld 末值 >= 12 (target24 env2=15)。
#   201 战果必须来自放行交易: hp_drop_max 落在通过交换比门的时刻附近,
#       bld_drop >= 1 —— 只掉兵不掉建筑血的本批判负。
#   202 不回归: illegal_max=0 bans=[] harvest=0 dog_press_max<=2 bad_press=-;
#       科技线 hq/lab stood >=3 局、prism 按压 >0; DAGGER_DEF_ERR=0。
#
# 4 臂与 target24 相同; 每局进程重启, 开局 rc=5/6 重试 1 次。
# 2500 决策 ~11 分钟/局 (1500 决策/241s), 4 臂并行 ~= 12 分钟。
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=target25
EPS=1
STEPS=2500
ARMS=${ARMS:-"env3:arctic_circle env5:dry_heat env1:arctic_circle env2:dry_heat"}

echo "===== teacher_${TAG} preflight $(date) ====="
for A in $ARMS; do
  i=${A%%:*}
  m=$(md5sum instances/$i/libra2yrcpp.dll | cut -d' ' -f1)
  echo "$i md5=$m $([ "$m" = "$CANON" ]&& echo OK|| echo MISMATCH-ABORT)"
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
