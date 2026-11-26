# target22 围城科技线探针 (2026-10-22): 只测一条新规则 `build-tech` 能否落地。
#
# 已确认的前置 (本批不重复验证):
#   * target21 4 臂 8 局: 召回分层后军队确实出门 (d_army_med 最高 44.6,
#     atk_ok 6/8 局打开), 并打出项目首座敌方建筑摧毁 (env3 ep1 step1850,
#     ebld_hp -1000, bld -1)。但 army 在 1650/2850 步被打到 0, 空家被平推,
#     敌方建筑总血全程上涨 -> 步兵在开阔地被歼, 拆不动基地。
#   * rulesmd: [SREF] 的武器是 [Comet] (Damage 100 / ROF 10 / Range 10),
#     基础防御 [Vulcan]/[Vulcan2] 只有 Range 5.5 -> 4.5 格安全窗口, 原生
#     ATTACK 会把车停在自身射程外开火, 不需要微操。
#   * 科技链与造价: [GAAIRC] 1000 (Prerequisite=GAREFN,GACNST, Power -50)
#     -> [GATECH] 2000 (Prerequisite=GAWEAP,RADAR,GACNST, Power -100; RADAR 是
#     rulesmd:487 的伪前置组 PrerequisiteRadar=GAAIRC,NARADR,AMRADR,NAPSIS)
#     -> [SREF] 1200 (TechLevel 8)。重生成后的 tensor_rules.full.json 里
#     SREF damage=100 / range=10, 光棱 36.67 dps (对混凝土) / 13.75 (对重甲),
#     高于 Grizzly (9.98/11.51) 与 GI (7.50/5.00) -> 采购排序不用改, 实验室一
#     立起来 _first_item 会自己选中它 (离线套件已断言 _first_item==Prism)。
#   * 教师侧新增 TECH_CHAIN/_tech_item: army>=10、车厂健在、已有 2 座电厂
#     ([GAPOWR] +200, 链条净增 -150, 单电厂会低电减半产量), 银行留 TECH_RESERVE
#     1500 才买; 位置在 build-defense 之后、build-scale 之前。
#
# 判据 (#182-186):
#   182 链条起头: >=2 局 DAGGER_PRESS 出现 item=Allied Airforce Command
#       Headquarters, 且 DAGGER_PROD 的 bld= 里它站住过 (stood != None)。
#   183 第二环: >=1 局出现 item=Allied Battle Lab —— 这条专门验 "RADAR 伪前置
#       由 GAAIRC 满足" 在引擎里成立; 只有 hq 没有 lab = 前置判断错了。
#   184 首台光棱: >=1 局 item=Prism Tank 按压 >0。配合 #179 的 hp_drop / bld_drop
#       看它是否真的开始掉建筑血 (target21 只有 1 次 -1000)。
#   185 卫生不回归: illegal_max=0, bans=[], 无 ADAPTER_ABI_BAN; 狗按压 <=2;
#       press 直方图无飞行器; 无死按钮风暴 (hq 单局按压 <=10, 即探针窗口内
#       每 20 决策最多一次)。
#   186 代价: 记下 tech 投入后的 bank/army 曲线与自家 bld 跌破 8 的步数, 跟
#       target21 (1650/2850) 对比 —— 4200 的科技投入是否拖垮了防守。
#   结局不作为本批评据 (探针只有 4500 步)。
#
# 臂与 target21 相同; 每局进程重启, 开局超时重试 1 次。
# 4500 决策 ~= 12 分钟/局 (1500 决策/241s), 每臂 1 局, 4 臂并行 ~= 15 分钟。
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=target22
EPS=1
STEPS=4500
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
