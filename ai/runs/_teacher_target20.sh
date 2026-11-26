# target20 窄批复验 (2026-10-22): target19 只差阵营预过滤未生效。
#
# target19 读盘 (2 局 x 600 步, exit 0):
#   * 狗首次真正出厂: 两局 DAGGER_DEF dogs=2; 按的是 item=Allied Attack Dog,
#     钱按 200 递减; npz 将带狗实体。
#   * 飞行器零采购: 全部 DAGGER_PRESS 无旋翼/固定翼条目。
#   * ADAPTER_HOUSE_FILTER 未打印: catalog_from_state 收到 pyra2yr
#     StateContainer, houses 在 .s 上, 取到空 -> me=None -> a-priori 过滤
#     整条失效。每局先按 1 次 item=Attack Dog, 由 _check_settled 的 code=30
#     兜底拉黑 (env3 seq=26 / env2 seq=66), 之后才转按 Allied Attack Dog。
#
# 改动: catalog_from_state 先 getattr(sm, "s", sm) 解包再找 current_player;
#   其余与 target19 相同。离线已验: wrapper 下 blocked 正确含 Attack Dog。
#
# 判据 (#173-176):
#   173 过滤行出现: 每局 ADAPTER_HOUSE_FILTER faction=... blocked=N, 名单
#       含 Attack Dog, 不含 Allied Attack Dog/Grizzly/War Miner/GI/盟军建筑。
#   174 零拒按: 无 DAGGER_PRESS item=Attack Dog; 无 ADAPTER_ABI_BAN
#       (code=30) —— 引擎拒绝一次都不该发生。
#   175 狗仍出厂: >=1 局 DAGGER_DEF dogs>=1 (期望 2)。
#   176 飞行器零采购 + 卫生无回归 (无 DEAD_INSTANCE, ADAPTER_BAN 仅限从未
#       成功生产过的类型, exit=0)。
#
# 臂: 2 实例 x 1 局 x 600 步, 与 target19 同参数 (diff=0, handicap=0)。
#
# --- 以下为 target19 原始背景, 保留 ---
# target19 窄批 (2026-10-22): 验证两个机械修复, 不设行军/胜负判据。
#
# 背景 (target18 停批判读):
#   * 狗从未出厂: 36 份日志 dogs 全部为 0, npz 全样本无狗实体。全部 8 局的
#     DAGGER_PRESS 都是 item=Attack Dog (item 503 = rulesmd [DOG])。rulesmd
#     原文: [DOG] ForbiddenHouses=British,French,Germans,Americans,Alliance,
#     YuriCountry -> 盟军阵营引擎永久拒绝; 可建的是 [ADOG] "Allied Attack Dog"。
#     教师按名字匹配 "attack dog" 二者都命中, 价格同为 200, 先命中先选 ->
#     永远按死按钮。ok=True 是唤醒竞态: _result 在槽位落定前读取。
#   * BlackHawk 漏网: 排除只看 QueueKind.AIRCRAFT, 而 [SHAD] 是 VehicleType
#     (War Factory 造), 6/8 局仍采购 3~26 架。
#
# 改动:
#   * eval_commander_bc.catalog_from_state: 用 gRPC house.type_array_index 的
#     位 (引擎 1u << HouseType.ArrayIndex2, YRpp HouseClass.h:658) 对
#     type.forbidden_houses 求交 -> CommanderItem.forbidden_here, 掩码过滤;
#     打印 ADAPTER_HOUSE_FILTER 一行做位约定的自检。
#   * native_commander_adapter._check_settled: 逐决策回读生产槽位落定态;
#     ERROR 且 code=30 (30+CanBuildResult::Unbuildable) 且非建筑 -> 拉黑
#     (ADAPTER_ABI_BAN); code=29 暂不可建不拉黑。
#   * commander_teacher._is_air_item: rulesmd locomotor 旋翼/固定翼 GUID 排除,
#     表已重生成 (SREF/YAGGUN 武器修复 + 全表 locomotor 字段)。
#
# 判据 (#169-172):
#   169 阵营过滤生效: 每局有 ADAPTER_HOUSE_FILTER 行, blocked 名单是苏系条目
#       (应含 Attack Dog), 不含盟军可建条目 (Allied Attack Dog / Grizzly /
#       War Miner / GI / 盟军建筑)。
#   170 狗真的出厂: >=1 局 DAGGER_DEF dogs>=1 (期望 2); npz 出现狗实体。
#   171 按的是可建条目: DAGGER_PRESS item=Allied Attack Dog; 若仍出现
#       item=Attack Dog, 其后必须紧跟 ADAPTER_ABI_BAN code=30 (兜底生效)。
#   172 飞行器零采购: DAGGER_PRESS 无 BlackHawk/Hind/Kirov/Black Eagle 等
#       旋翼/固定翼条目; 卫生无回归 (无 DEAD_INSTANCE, ADAPTER_BAN 仅限
#       从未成功生产过的类型)。
#
# 臂: 2 实例 x 1 局 x 600 步, 与 target18 同参数 (diff=0, handicap=0)。
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=target20
EPS=1
STEPS=600
ARMS=${ARMS:-"env3:arctic_circle env2:dry_heat"}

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