# bc3 教师语料重采 (2026-10-22): 冻结 target25 之后的教师，采一整套新先验语料。
#
# 为什么 bc2 不能用 (runs/commander_bc2.npz, 今天 03:42, 5792 样本):
#   * 它早于本晚的四条教师规则: build-tech 围城链 (GAAIRC->GATECH->Prism)、
#     局部优势口袋 (_pocket_values, ASSAULT 14 / STRUCTURE 7)、价值下限
#     ATTACK_MIN_VALUE=200、交换比 ATTACK_PRIZE_RATIO=0.5。bc2 的 3057 条
#     ATTACK 标签是"看见就打"的老条令 —— 正是 target23-25 实测会把军队送掉的
#     那个行为, 不能让 PPO 的先验学它。
#   * 构成: ATTACK 3057 (52.8%) / PRODUCE 2076 (35.8%) / DEFEND 445 /
#     BUILD 158 (2.7%) / DEPLOY 52 / HARVEST 4。BUILD 仍低于 bc2 自己定的
#     #83 (>5%), 也就是说这套先验教不出扩家。
#   * 逐局 npz 已不在 runs/ (只有合并文件), 无法按结局过滤重切, 只能重采。
#
# 本批不修任何教师代码 (用户决定"收住教师"): env/*.py 在本批期间只读。
# 教师版本用 md5 钉死, 记在下面 preflight 里, 将来对不上就说明语料与规则不同源。
#
# 配方与 bc2 相同 (--exec teacher --sample-every 8 --units 8 --ai-players 1
# --ai-difficulty 0 --handicap 0 --scenario none --frame-skip 10,
# RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1), 只改两处:
#   * 臂换成今晚实测可起的 env1/env2/env3/env5 (env4 有开局 limbo 自锁的记录,
#     不进采集批); 每臂进程重启、4 局串行。
#   * 不加 bc2 的 HARVEST-mask 守卫: 当前掩码仍把 HARVEST 列为合法
#     (native_commander_adapter.py 的 mask["mode"][HARVEST]=1), 但教师没有
#     采掘规则, target23-25 全部 4 臂 harvest=0, bc2 也只有 4 条。改成用
#     #90 的量化的判据来验, 不用启动前守卫把整批卡死。
#
# 时长账 (1500 决策 = 241s, 4 臂并行):
#   * 快路: 死局为主 (target25 实测 1497/2048 终局) -> 每局 ~240-330s,
#     4 局串行/臂 ~= 22 分钟整批。
#   * 慢路: 若有臂像 env1 那样活到 6000 -> 每局 964s, 4 局串行 ~= 65 分钟。
#   预算 70 分钟封顶; 中途按 20 分钟一次看进度, 不做短轮询。
#
# 判据 (#90-95):
#   90 语料是"现在的教师": preflight 打印的 commander_teacher.py md5 与批末
#       一致, 且日志里 DAGGER_PRESS 出现 Prism Tank / hq / lab (科技链在标签里)。
#   91 卫生: 合并报告里 label_mode==4 (HARVEST) <= 8, 同 (mode,item_id) 最长
#       连续 <= 6 样本, >=3 连续占比 < 5% (fix1 是 25%)。
#   92 结局可测: 每局 npz 带 win/loss/timeout 结局列 (fix1 是 unknown 3698)。
#   93 扩家能教: BUILD 占比 > 5%, 且 DEFEND/ATTACK 不再 1:6.9。
#   94 数量: 合并语料 >= 6000 样本 (bc2 5792), 且 >= 12/16 局有真 DAGGER_TERMINAL。
#   95 存活对照: 至少 2 局走到 >= 4000 决策 (target25 env1 是 2450 的参照)。
#
# 采完立刻: env/merge_commander.py 出 runs/commander_bc3.npz + merge_bc3.report.json,
# 读报告再决定 train 的过滤档 (--win-only 现在必空, 只能用 --drop-died /
# --min-return), 训练命令在本脚本末尾打印。
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=bc3
EPS=4
STEPS=6000
ARMS=${ARMS:-"env1:arctic_circle env2:dry_heat env3:arctic_circle env5:dry_heat"}

echo "===== ${TAG} preflight $(date) ====="
echo "teacher_md5=$(md5sum env/commander_teacher.py | cut -d' ' -f1)"
echo "adapter_md5=$(md5sum env/native_commander_adapter.py | cut -d' ' -f1)"
echo "recorder_md5=$(md5sum env/dagger_commander.py | cut -d' ' -f1)"
for A in $ARMS; do
  i=${A%%:*}
  m=$(md5sum instances/$i/libra2yrcpp.dll | cut -d' ' -f1)
  echo "$i md5=$m $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH-ABORT)"
  [ "$m" = "$CANON" ] || exit 1
done
N=$(powershell -NoProfile -Command '(Get-Process gamemd-spawn-ra2yrcpp -ErrorAction SilentlyContinue | Measure-Object).Count' | tr -d '\r')
echo "gamemd_before=$N"
[ "${N:-9}" -eq 0 ] || { echo "RESIDUAL-GAMEMD-ABORT ($N alive)"; exit 1; }
"$PY" -m py_compile env/actions.py env/ra2_env.py env/dagger_commander.py \
  env/native_commander_adapter.py env/commander_teacher.py \
  env/merge_commander.py env/train_commander_bc_v2.py || exit 1
echo "compile=OK"
"$PY" -m env._commander_teacher_test || { echo "OFFLINE-SUITE-FAILED-ABORT"; exit 1; }
echo "preflight=OK"

run_worker() {
  local INST=$1 MAP=$2
  local LOG=runs/dagger_${TAG}_${INST}.out.log
  : > "$LOG"
  for EP in $(seq 1 "$EPS"); do
    echo "===== ${TAG} ${INST} ${MAP} ep=${EP} diff=0 =====" >> "$LOG"
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 "$PY" -u env/dagger_commander.py \
      --instance "$INST" --map "$MAP" --exec teacher \
      --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
      --ai-difficulty 0 --handicap 0 \
      --scenario none --frame-skip 10 \
      --out "runs/dagger_${TAG}_${INST}_ep${EP}.npz" >> "$LOG" 2>&1
    rc=$?
    if [ "$rc" -eq 5 ] || [ "$rc" -eq 6 ]; then
      echo "===== ${TAG} ${INST} ep=${EP} opening_rc=$rc RETRY =====" >> "$LOG"
      RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 "$PY" -u env/dagger_commander.py \
        --instance "$INST" --map "$MAP" --exec teacher \
        --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
        --ai-difficulty 0 --handicap 0 \
        --scenario none --frame-skip 10 \
        --out "runs/dagger_${TAG}_${INST}_ep${EP}.npz" >> "$LOG" 2>&1
      rc=$?
    fi
    echo "===== ${TAG} ${INST} ep=${EP} exit=$rc =====" >> "$LOG"
  done
}

for A in $ARMS; do
  run_worker "${A%%:*}" "${A##*:}" &
done
wait
echo "===== ${TAG} COLLECTED $(date) ====="
echo "teacher_md5_end=$(md5sum env/commander_teacher.py | cut -d' ' -f1)"

"$PY" -u env/merge_commander.py \
  --data runs/dagger_${TAG}_env*_ep*.npz \
  --out runs/commander_${TAG}.npz \
  --report runs/merge_${TAG}.report.json

echo "next: $PY -u env/train_commander_bc_v2.py --data runs/commander_${TAG}.npz \\"
echo "        --out runs/commander_${TAG}.pt --epochs 3   # after reading merge_${TAG}.report.json"
echo "===== ${TAG} DONE $(date) ====="
