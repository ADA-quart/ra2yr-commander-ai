# target23 局部优势探针 (2026-10-22): 只测"攻击目标选择"这一条改动。
#
# 已确认的前置 (本批不重复验证):
#   * target22 4 臂 4 局: 科技线真的落地了 —— 4/4 局买 GAAIRC (env3 决策 350
#     就站住), >=1 局立起 GATECH, 实验室一立起来 _first_item 就选中 Prism Tank,
#     按压被引擎接受 (ok=True cmds=1, 银行 3868->3841)。卫生没回归
#     (illegal_max=0 bans=[] harvest=0 dog_press_max=2 bad_press=-)。
#   * target22 env1 把败因量清了: step1000 army=29 atk_val=14600 def_val=8600
#     atk_ok=1 committed=1 -> step1200 army=3, 200 决策里死掉 26/29, 同时
#     enemy_bld_hp 17650 -> 18350 **上涨**。原因写在 _attack_allowed 的注释里:
#     def_val 只数看得见的机动部队, 对它的 1.5x 就是"冲进基地"的命令。
#   * 教师侧新增 ASSAULT_CELLS 14 / STRUCTURE_CELLS 7 + _pocket_rows/
#     _pocket_values/_attack_target: 目标周围这些格里的敌方造价 (含建筑) 才是
#     它要回答的账; 只打 army_value >= ATTACK_RATIO x pocket 的目标, 一个都
#     打不动就不出门、不 latch push。因为 ATTACK 只能寻址整个 GroupMode
#     (矿车已在 _select_units 剔除), "不许全军压上"只能靠选目标实现。
#   离线套件已断言: 5 座 [TESLA] (1500) 围着哨兵 -> _attack_target=None 且
#   不发 ATTACK, 也不置 committed; 同一支 30 人军队 + 同一批塔, 目标挪到
#   (40,40) 孤立点 -> 打。
#
# 判据 (#187-192):
#   187 军队活过第一波: 相邻 <=200 决策样本间的最大掉兵 (army_collapse) 显著
#       小于 target22 env1 的 26; 4 臂里至少 3 臂 army_collapse <= 10。
#   188 门在拒绝: strike 样本数 < atk_ok 样本数 (确实有"能出门但不打"的窗口),
#       同时 >=2 局 strike>0 —— 全线 strike=0 就是 target17 的零进攻回来了。
#   189 孤立方仍然挨打: attack-visible-target 决策计数 >0 (至少 2 局), 且伴随
#       ebld_hp drop / bld_drop (打完确实掉东西)。
#   190 科技线不回归: hq/lab 站住局数 >= target22 (hq 4 局, lab >=1), prism
#       按压 >0; hq 单局按压 <=10 (无死按钮风暴)。
#   191 自家不回归: own bld 跌破 8 的步数不早于 target22 的 1650/2850;
#       >=1 局过 3000 决策。
#   192 卫生: illegal_max=0, bans=[], 无 ADAPTER_ABI_BAN, dog_press_max<=2,
#       bad_press=-, press 直方图无风暴。
#   胜负不作为本批评据 (4500 步探针)。
#
# 臂与 target22 相同 (同图同难度才能逐条对比); 每局进程重启, 开局超时重试 1 次。
# 4500 决策 ~= 12 分钟/局 (1500 决策/241s), 每臂 1 局, 4 臂并行 ~= 15 分钟。
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=target23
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
