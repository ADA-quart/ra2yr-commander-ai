#!/bin/bash
# 配方轴消融 (2026-10-22, 接在 bc3 采集批之后): BC 先验能不能用。
#
# 触发这件事的实测 (runs/abl, 22:07-22:20, 对 runs/commander_bc2.npz + 它的 ckpt):
#   * env/_bc_parity_check.py 与我新写的 runs/_abl_eval.py 两个独立实现给出同一个数:
#     在**训练它的那套语料**上，masked argmax 的 top1_mode 只有 0.026 / 0.020，
#     预测分布是 BUILD 0.498 / DEPLOY 0.468 / HARVEST 0.024 —— 而标签分布是
#     ATTACK 0.528 / PRODUCE 0.358。
#   * 同一个 checkpoint 的第三个 epoch 训练损失 mode=1.394 (bc2.log) 看起来很正常。
#     两者能同时成立只有一种解释: 训练目标是"均衡流上的加权 CE"
#     (WeightedRandomSampler 按 mode 逆频率采样 + mode/group/queue/repeat 头的
#     逆频率类权重 clip[0.25,4])，稀有模式在流里各占 ~1/6、loss 里又被乘 4，
#     而部署时读的是 argmax —— BUILD/DEPLOY 在绝大多数状态都是合法列，于是 argmax
#     长期落在这两列上。
#   * 这正是 _bc_parity_check.py 文档写的那件事 (PPO c1 从第一局就
#     DEPLOY 0.366/HARVEST 0.346)，也说明"0 胜是模仿天花板"这个读法一直站在一个
#     根本不会按老师方式行动的 prior 上。
#
# 所以本批测的是**配方**，不是老师，也不是胜负:
#   判据 (#211-216)
#   211 同一 pool、同一超参，只有 --no-balance 一个差异 (bal vs nobal)。
#   212 配方判决: 在 in-corpus 验证集上 nobal 的 top1_mode - bal 的 top1_mode
#       >= 0.25 => 均衡采样/类权重就是 prior 失效的原因，先验重训走 --no-balance;
#       < 0.05 => 配方不是原因，回头看观测/掩码或策略头 (#88)。
#   213 collapse(最大预测模式占比) 从 bal 的 ~0.50 降到 <=0.35，且预测模式集合里
#       出现 ATTACK/PRODUCE。
#   214 数据量轴 (在有效配方上): r500 / r2000 / rfull 三档同集打分;
#       末档比 2000 档 >=5 个点 => 还在有用段，瓶颈是数据量;
#       < 2 个点 => 已饱和，瓶颈是标签质量 (#88/教师)。
#   215 切分按局: ABL_GROUPS 的 groups>=12 (bc3 是 16 局)，val 与 train 不共局。
#   216 卫生: 只在 gamemd=0 之后动 GPU；不跑 PPO；不改 env/*.py；
#       结局胜负不进本批判据 (经济与空转仍污染)。
#
# 时长账: 等 bc3 收尾 <=40 分钟 (13/16 局已完成，剩 env2 ep3-4、env3 ep4，
# 每局 380-790s) + 切分 ~2 分钟 + 6 次 BC 训练 ~13 分钟 (bc2 全量 3 epoch 实测 4 分钟，
# 这里最大档 ~3300 样本) + 打分 ~2 分钟。
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
DIR=runs/abl3
mkdir -p "$DIR" || exit 1

echo "===== ABL3 START $(date) ====="
WAITED=0
while [ "$WAITED" -lt 2400 ]; do
  if [ -s runs/commander_bc3.npz ]; then
    G=$(powershell -NoProfile -Command '(Get-Process gamemd-spawn-ra2yrcpp -ErrorAction SilentlyContinue | Measure-Object).Count' | tr -d '\r')
    if [ "${G:-9}" -eq 0 ]; then
      echo "bc3 语料就绪且无对局进程 waited=${WAITED}s $(date)"; break
    fi
  fi
  sleep 60
  WAITED=$((WAITED + 60))
done
if [ ! -s runs/commander_bc3.npz ]; then
  echo "ABL3 ABORT: 等满 ${WAITED}s 仍没有 runs/commander_bc3.npz，不占机器，交回人工"
  exit 3
fi

echo "--- D1 slice bc3 $(date) ---"
"$PY" -u runs/_abl_slice.py --in bc3=runs/commander_bc3.npz --out-dir "$DIR" \
  --pool r500:bc3:500 --pool r2000:bc3:2000 --pool rfull:bc3:0 \
  || { echo "ABL3 SLICE-FAILED"; exit 4; }

for R in bal nobal; do
  FLAG=""
  [ "$R" = "nobal" ] && FLAG="--no-balance"
  for P in r500 r2000 rfull; do
    echo "--- D2 train $R/$P $FLAG $(date) ---"
    "$PY" -u env/train_commander_bc_v2.py --data "$DIR/pool_$P.npz" \
      --out "$DIR/bc3_${R}_${P}.pt" --epochs 3 --batch-size 8 --lr 1e-4 $FLAG \
      > "$DIR/train_${R}_${P}.log" 2>&1
    echo "train_${R}_${P} rc=$? $(grep -m1 BALANCE "$DIR/train_${R}_${P}.log")"
  done
done

echo "--- D3 eval $(date) ---"
"$PY" -u runs/_abl_eval.py \
  --model bal_r500="$DIR/bc3_bal_r500.pt" \
  --model bal_r2000="$DIR/bc3_bal_r2000.pt" \
  --model bal_rfull="$DIR/bc3_bal_rfull.pt" \
  --model nobal_r500="$DIR/bc3_nobal_r500.pt" \
  --model nobal_r2000="$DIR/bc3_nobal_r2000.pt" \
  --model nobal_rfull="$DIR/bc3_nobal_rfull.pt" \
  --val in-corpus="$DIR/val_bc3.npz" > "$DIR/eval_D.log" 2>&1
echo "eval_D rc=$?"
grep -E "^ABL_(VAL|MODEL|EVAL|CE|MIX)" "$DIR/eval_D.log"
echo "--- verdict inputs $(date) ---"
grep -E "^ABL_EVAL .*top1_mode" "$DIR/eval_D.log" | awk '{for(i=1;i<=NF;i++) if($i ~ /model=|tier=|top1_mode=/) printf "%s ", $i; print ""}'
echo "===== ABL3 DONE $(date) ====="
