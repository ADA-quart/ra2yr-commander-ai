## Task 3: `_abl_eval.py` 增加覆盖率、不同值个数与掩码内 top-5

**Files:**
- Modify: `runs/_abl_eval.py:47-90`（`score()`）、`:129-137`（打印）

**Interfaces:**
- Consumes: `CommanderBCDatasetV2.labels[name]` / `.masks[name]`（已是 numpy，CPU）
- Produces: 返回 dict 多两个键 `top5`、`cov`；日志多两行前缀 `ABL_COV`，`ABL_EVAL` 行内加 `top5_*`

- [ ] **Step 1: 在 `score()` 里先算覆盖率（循环外，纯 numpy）**

```python
    cov = {}
    for name in HEADS:
        lab = np.asarray(ds.labels[name])
        legal = lab[lab >= 0]
        cov[name] = (int(legal.size), int(np.unique(legal).size),
                     int(np.asarray(ds.masks[name]).sum(1).mean()))
```

`distinct == 1` 正是 bc3 `target_cell` 的病形状；把它变成工具输出，下次不用再靠人肉发现。

- [ ] **Step 2: 加掩码内 top-5（只对大头部）**

`score()` 内 `top5 = {n: 0 for n in HEADS}`、`wide_n = {n: 5 if ds.masks[n].shape[1] >= 256 else 0 for n in HEADS}`，
在现有 `hit[name] += ...` 之后：

```python
            if wide_n[name]:
                picks = (logits[name] + NEG * (~msk)).topk(5, dim=1)[1]
                top5[name] += int((picks[ok] == lab[ok, None]).any(dim=1).sum())
```

返回 dict 增加 `"top5": {n: top5[n] / max(1, legal[n]) for n in HEADS if wide_n[n]}`。
（`unit_slot` 4096 / `target_slot` 4096 / `target_cell` 4096-coarse / `item_id` 1024 的 top-1
在 145–2164 条标签下几乎必为 0；没有 top-5 就无法区分"没监督"和"排序不对"。）

- [ ] **Step 3: 打印**

`ABL_EVAL` 那行改为同时输出 top1 与 top5；紧随其后新增一行：

```python
            print("ABL_COV model=%s tier=%s %s" % (name, tier, " ".join(
                "%s=%d/%d/leg%.0f" % (h, cov[h][0], cov[h][1], cov[h][2])
                for h in HEADS)), flush=True)
```

格式即 `head=labelled/distinct/平均合法列数`。

- [ ] **Step 4: 在既有工件上验一次（不需要引擎）**

Run（用已存在的 bc3 rfull 验证集与 checkpoint）:
```
C:\Users\Alpha\.conda\envs\ra2ai\python.exe runs/_abl_eval.py \
  --model nobal=runs/abl3/bc3_nobal_rfull.pt \
  --val incorpus=runs/abl3/val_bc3.npz
```
Expected: 出现 `ABL_COV ... target_cell=145/1/leg1339`（distinct=1 复现），
`target_slot=2164/...`，且 `top5_target_slot` 有值。若 `145/1` 没出现，说明验证集切片把列丢了，先修工具。

- [ ] **Step 5: 记账**

#219：此后任何进 `docs/route-2026.md` 的模型数字，必须同时带 `ABL_EVAL` + `ABL_COV` 两行（缺覆盖率＝数字不可解释）。

---

