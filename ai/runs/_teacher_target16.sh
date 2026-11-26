# target15 判读 (2026-10-22, 4 臂 × 2 局 × 6000 决策, 6 局有终局 + 2 局中途 teardown 挂死):
#   139 零假拉黑 PASS (bans=[] illegal_max=0 全部 8 局)
#   140 防线 4~5 座 PASS (max=4/4/4/4/4/5/4/5, near 坐标集中)
#   141 车厂 @1500 4/8 PASS (env3×2 env1×2)
#   142 采购转向装甲 FAIL: 采购标签仍是 GI 为主 (GI 是 Grizzly 的 2.3~2.5 倍)
#   143 过 3000 仅 1/8 (env1 ep1 3191) FAIL; 到 6000 0 局
#   144 enemy_bld_hp 下降 0/8 FAIL (attack-visible-target 升到 20~35, 但没有一次落到底)
#   145 0 胜 FAIL
#   146 铁律 PASS (harvest=0 dogs=0 dead=0 timeout=0), 出笼 PASS (env3 20 / env1 35)
#
# target15 读盘根因 (决定性一条):
#   * produce-reinvest 门槛是 money>=400, 而 _first_item 只能在"当前买得起"的条目里
#     选。银行每次到 400 就被 200 的 GI 抽干, 700 的 Grizzly 几乎从未变成合法按钮。
#     env3 ep1 step 1200 money=291 / 4 个矿车全在 mission 10; step 2450 基地已死后
#     银行反而攒到 10150 —— 钱不是没赚到, 是永远花在步兵上。
#   * attack-raider 每局 137~151 次, 把整支军队钉在 16 格警戒圈里; GI 对 heavy 只有
#     2.5 dps, 守家也守不住 (env3 ep1 @2500 车厂+重工全灭)。
#
# target16 改动 (commander_teacher.py):
#   * _enemy_heavy_seen(): 只看真 heavy 护甲列 (5, Rhino/Grizzly/Apocalypse),
#     不把中甲 (4, 敌方 War Miner) 算进来。
#   * HEAVY_MIN_DPS=8.0: 视野里有真重甲且车厂健在时, score<8 的条目和未知条目
#     一律不买 (GI/Guardian GI/IFV 都在 2.5~2.6), 让银行攒到 700 买 Grizzly;
#     车厂被拆则恢复原采购 (否则步兵断供, 基地被拆时无兵可补)。
#
# target16 判据 (#147-154):
#   147 铁律: 零 ADAPTER_BAN(本局生产过的类型), illegal_max=0, harvest=0, <=2 狗,
#       无 DEAD_INSTANCE, 开局超时 <=1 次/臂且重试后完成
#   148 采购转向: npz 采购标签里 Grizzly 次数 >= GI 次数 in >=2 局 (target15 是 1/2.5)
#   149 防线不倒退: 每局 defense max>=4, judge place near>0
#   150 车厂 @1500 存活 in >=3 局
#   151 >=2 局过 3000; >=1 局到 6000
#   152 enemy_bld_hp 出现下降 in >=1 局 (第一次真正打到敌方建筑)
#   153 >=1 胜
#   154 出笼: attack-visible-target >=20 in >=2 局且敌军 bld 有损时, 记录 attack-raider
#       与 attack-visible 的比例
#
# 臂与 target14/15 相同; 每局进程重启, 开局超时重试 1 次。
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=target16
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
