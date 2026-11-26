"""Read runs/bc6_card_eval.log and apply the pre-registered O1-O5 bars.

Bars are copied from docs/route-2026.md (written 2026-10-24, before the run):
  O1 |pred-label| <= 0.15 per mode, in-corpus, mean over 3 seeds
  O2 pred NOOP >= 0.5 x label NOOP
  O3 held-out top1_mode >= in-corpus top1_mode - 0.10
  O4 pred PRODUCE >= 0.5 x label PRODUCE
  O5 carded in-corpus top1_item_id >= card-less mean - 0.02
No threshold is recomputed here; this file only measures.
"""
from __future__ import annotations

import ast
import collections
import re
import statistics
import sys
from pathlib import Path

MAX_GAP, MIN_NOOP, MIN_PRODUCE, MAX_GEN_LOSS, MAX_ITEM_LOSS = (
    0.15, 0.5, 0.5, 0.10, 0.02)


def parse(path: Path):
    mix: dict[tuple[str, str], dict] = {}
    top1: dict[tuple[str, str], dict] = {}
    for line in path.read_text(errors="replace").splitlines():
        parts = line.split()
        model = tier = None
        for p in parts[:4]:
            if p.startswith("model="):
                model = p.split("=", 1)[1]
            elif p.startswith("tier="):
                tier = p.split("=", 1)[1]
        if model is None or tier is None:
            continue
        if line.startswith("ABL_MIX "):
            lm = re.search(r"label=(\{[^{}]*\})", line)
            pm = re.search(r"pred=(\{[^{}]*\})", line)
            if lm and pm:
                mix[(model, tier)] = {"label": ast.literal_eval(lm.group(1)),
                                      "pred": ast.literal_eval(pm.group(1))}
        elif line.startswith("ABL_EVAL "):
            got = {}
            for p in parts:
                if p.startswith("top1_mode=") or p.startswith("top1_item_id="):
                    key, val = p.split("=", 1)
                    got[key] = float(val)
            if got:
                top1[(model, tier)] = got
    return mix, top1


def ratio(m, mode):
    return m["pred"].get(mode, 0.0) / max(1e-9, m["label"].get(mode, 0.0))


def main() -> int:
    log = Path(sys.argv[1] if len(sys.argv) > 1
               else "runs/bc6_card_eval.log")
    mix, top1 = parse(log)
    if not mix:
        print("BC6_FAIL no ABL_MIX lines in %s" % log)
        return 2

    arms = collections.OrderedDict((("card", "c"), ("none", "n")))
    bars: list[tuple[str, bool, str]] = []
    item_mean: dict[str, float] = {}

    for arm, prefix in arms.items():
        seeds = sorted({k[0][len(prefix):] for k in mix
                        if k[0].startswith(prefix) and k[1] == "in-corpus"})
        if not seeds:
            bars.append(("%s_seeds" % arm, False, "no in-corpus rows"))
            continue

        gaps = []
        noop = []
        produce = []
        gen = []
        items = []
        for s in seeds:
            m = mix.get(("%s%s" % (prefix, s), "in-corpus"))
            if m is None:
                continue
            gaps.append(max((abs(m["pred"].get(k, 0.0) - v)
                             for k, v in m["label"].items()), default=0.0))
            noop.append(ratio(m, "NOOP"))
            produce.append(ratio(m, "PRODUCE"))
            a = top1.get(("%s%s" % (prefix, s), "in-corpus"), {})
            b = top1.get(("%s%s" % (prefix, s), "held-out"), {})
            if "top1_mode" in a and "top1_mode" in b:
                gen.append(b["top1_mode"] - a["top1_mode"])
            if "top1_item_id" in a:
                items.append(a["top1_item_id"])
        item_mean[arm] = statistics.mean(items) if items else float("nan")

        if gaps:
            bars.append(("%s_O1_no_single_class_collapse" % arm,
                         statistics.mean(gaps) <= MAX_GAP,
                         "mean=%.3f spread=%.3f n=%d bar<=%.2f"
                         % (statistics.mean(gaps), max(gaps) - min(gaps),
                            len(gaps), MAX_GAP)))
        if noop:
            bars.append(("%s_O2_NOOP" % arm, statistics.mean(noop) >= MIN_NOOP,
                         "mean=%.3f spread=%.3f bar>=%.1f"
                         % (statistics.mean(noop), max(noop) - min(noop),
                            MIN_NOOP)))
        if produce:
            bars.append(("%s_O4_PRODUCE" % arm,
                         statistics.mean(produce) >= MIN_PRODUCE,
                         "mean=%.3f spread=%.3f bar>=%.1f"
                         % (statistics.mean(produce),
                            max(produce) - min(produce), MIN_PRODUCE)))
        if gen:
            bars.append(("%s_O3_heldout_minus_inc" % arm,
                         statistics.mean(gen) >= -MAX_GEN_LOSS,
                         "mean=%+.3f spread=%.3f bar>=-%.2f"
                         % (statistics.mean(gen), max(gen) - min(gen),
                            MAX_GEN_LOSS)))
        print("BC6_ARM %s item_top1=%.4f seeds=%d"
              % (arm, item_mean[arm], len(seeds)))

    if "card" in item_mean and "none" in item_mean:
        delta = item_mean["card"] - item_mean["none"]
        bars.append(("O5_item_not_eaten", delta >= -MAX_ITEM_LOSS,
                     "card-none=%+.4f bar>=%.2f" % (delta, -MAX_ITEM_LOSS)))

    for name, tier in (("in-corpus", "in-corpus"), ("held-out", "held-out")):
        for arm, prefix in arms.items():
            for s in ("0", "1", "2"):
                m = mix.get(("%s%s" % (prefix, s), tier))
                if m:
                    print("BC6_MIX arm=%s seed=%s tier=%-9s label=%s pred=%s"
                          % (arm, s, tier, m["label"], m["pred"]))

    fails = 0
    for name, ok, detail in bars:
        fails += 0 if ok else 1
        print("BC6_BAR %-30s %s %s" % (name, "PASS" if ok else "FAIL", detail))
    print("BC6_VERDICT bars=%d fail=%d" % (len(bars), fails))
    return 1 if fails or not bars else 0


if __name__ == "__main__":
    raise SystemExit(main())
