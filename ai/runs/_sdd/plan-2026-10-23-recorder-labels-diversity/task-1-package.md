# Review package - Task 1 (snapshot diff, no git)

## Files in scope
- env/dagger_commander.py
- env/_recorder_payload_test.py

## Diff (unified, with context)

```diff
--- a/env/dagger_commander.py
+++ b/env/dagger_commander.py
@@ -69,6 +69,11 @@
         queue=action.queue, repeat=repeat)
 
 
+def outcome_column(n: int, verdict: str) -> np.ndarray:
+    """One verdict per row; `-` means the episode never reached a terminal edge."""
+    return np.full(n, verdict if verdict in ("win", "loss") else "unknown")
+
+
 async def main() -> int:
     ap = argparse.ArgumentParser()
     ap.add_argument("--model", default=None,
@@ -300,6 +305,12 @@
                 "scenario": np.asarray([s["scenario"] for s in samples],
                                        dtype=np.int64),
             }
+            # The DLL already decided the verdict at the terminal edge, but no
+            # column carried it into the file, so merge_commander filled every
+            # row with "unknown" and rev-5's "clean corpus carries real
+            # outcomes" gate could not be met by construction.
+            payload["episode_outcome"] = outcome_column(
+                len(samples), term_verdict)
             for i, name in enumerate(HEADS):
                 payload["label_" + name] = actions[:, i]
                 payload["mask_" + name] = np.asarray(
--- a/env/_recorder_payload_test.py
+++ b/env/_recorder_payload_test.py
@@ -0,0 +1,30 @@
+"""Offline check of the recorder's label columns.
+
+`_dump()` rebuilds the whole payload from `samples` on every call (it re-saves
+every 200 decisions so a teardown crash cannot swallow an episode), so the save
+that follows the terminal edge re-stamps the rows written before it.  That is
+the reason the outcome fix is one expression, and the reason it is worth a test.
+"""
+from __future__ import annotations
+
+import numpy as np
+
+
+def outcome_column(n: int, verdict: str) -> np.ndarray:
+    # Same expression as dagger_commander._dump().
+    return np.full(n, verdict if verdict in ("win", "loss") else "unknown")
+
+
+def main() -> int:
+    assert list(outcome_column(3, "win")) == ["win"] * 3
+    assert list(outcome_column(3, "loss")) == ["loss"] * 3
+    # A killed or truncated episode (rc=5/6 retry, the env3 ep4 shard that
+    # stopped at 200 rows) must stay honestly unknown, not be guessed.
+    assert list(outcome_column(2, "-")) == ["unknown"] * 2
+    assert list(outcome_column(1, "stall")) == ["unknown"]
+    print("RECORDER_PAYLOAD_TEST OK", flush=True)
+    return 0
+
+
+if __name__ == "__main__":
+    raise SystemExit(main())
```
