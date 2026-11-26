# Review package - Task 1f (snapshot diff, no git)

## Files in scope
- env/_recorder_payload_test.py

## Diff (unified, with context)

```diff
--- a/env/_recorder_payload_test.py
+++ b/env/_recorder_payload_test.py
@@ -4,24 +4,158 @@
 every 200 decisions so a teardown crash cannot swallow an episode), so the save
 that follows the terminal edge re-stamps the rows written before it.  That is
 the reason the outcome fix is one expression, and the reason it is worth a test.
+
+The column builder is imported from the recorder rather than copied here: a
+copy can only ever verify itself.  `env/dagger_commander.py` imports clean
+offline under the ra2ai interpreter (numpy/torch/pyra2yr stubs only -- no
+engine, no socket, nothing printed), and `_dump()` itself cannot run without a
+live game, so its wiring is checked against the module's source with `ast`.
 """
 from __future__ import annotations
 
+import ast
+import io
+import sys
+from pathlib import Path
+
 import numpy as np
 
+AI = Path(__file__).resolve().parents[1]
+sys.path.insert(0, str(AI))
 
-def outcome_column(n: int, verdict: str) -> np.ndarray:
-    # Same expression as dagger_commander._dump().
-    return np.full(n, verdict if verdict in ("win", "loss") else "unknown")
+from env.dagger_commander import outcome_column  # noqa: E402
 
+RECORDER = AI / "env" / "dagger_commander.py"
+OUTCOME_KEY = "episode_outcome"
 
-def main() -> int:
+
+def check_values() -> None:
     assert list(outcome_column(3, "win")) == ["win"] * 3
     assert list(outcome_column(3, "loss")) == ["loss"] * 3
     # A killed or truncated episode (rc=5/6 retry, the env3 ep4 shard that
     # stopped at 200 rows) must stay honestly unknown, not be guessed.
     assert list(outcome_column(2, "-")) == ["unknown"] * 2
     assert list(outcome_column(1, "stall")) == ["unknown"]
+
+
+def check_dtype() -> None:
+    """Fixed-width unicode, never object.
+
+    The corpus is read with `np.load(..., allow_pickle=False)` everywhere, so
+    an object column would push every reader onto the pickle path -- an
+    arbitrary-code-execution surface on a data file -- or break it outright.
+    Both branches are covered: the real verdict and the "unknown" fallback.
+    """
+    for verdict in ("win", "-"):
+        arr = outcome_column(2, verdict)
+        assert arr.dtype.kind == "U", (verdict, arr.dtype)
+        buf = io.BytesIO()
+        np.savez_compressed(buf, **{OUTCOME_KEY: arr})
+        buf.seek(0)
+        with np.load(buf, allow_pickle=False) as data:
+            assert list(data[OUTCOME_KEY]) == list(arr), verdict
+
+
+def _subscript_key(target: ast.expr) -> str | None:
+    """The string key of a `payload["..."]` subscript, else None."""
+    if not isinstance(target, ast.Subscript):
+        return None
+    node = target.slice
+    if isinstance(node, ast.Index):  # python < 3.9
+        node = node.value
+    if isinstance(node, ast.Constant) and isinstance(node.value, str):
+        return node.value
+    return None
+
+
+def _source(node: ast.AST, text: str) -> str:
+    seg = ast.get_source_segment(text, node)
+    if seg is None:
+        seg = ast.unparse(node)
+    return " ".join(seg.split())
+
+
+def _dump_node(tree: ast.AST) -> ast.AST:
+    for node in ast.walk(tree):
+        if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
+                and node.name == "_dump"):
+            return node
+    raise AssertionError("dagger_commander.py no longer defines _dump()")
+
+
+def _outcome_stores(dump: ast.AST, text: str) -> list:
+    """(lineno, stored expression) for every write under the outcome key.
+
+    Both spellings count -- `payload["episode_outcome"] = ...` and a
+    `"episode_outcome": ...` entry of a dict literal -- so restyling the
+    payload build does not blind the check.
+    """
+    stores = []
+    for node in ast.walk(dump):
+        if isinstance(node, ast.Assign):
+            for target in node.targets:
+                if _subscript_key(target) == OUTCOME_KEY:
+                    stores.append((node.lineno, node.value))
+        elif isinstance(node, ast.Dict):
+            for key, value in zip(node.keys, node.values):
+                if (isinstance(key, ast.Constant)
+                        and key.value == OUTCOME_KEY and value is not None):
+                    stores.append((getattr(node, "lineno", 0), value))
+    return stores
+
+
+def recorder_wiring_error(text: str) -> str | None:
+    """None when `_dump()` provably writes the outcome column.
+
+    Takes the recorder source as text so a deleted/altered write can be fed to
+    it without touching the shipped file.
+    """
+    dump = _dump_node(ast.parse(text))
+    stores = _outcome_stores(dump, text)
+    if not stores:
+        return "_dump() never stores payload[%r]" % OUTCOME_KEY
+    for lineno, value in stores:
+        if not isinstance(value, ast.Call):
+            return ("payload[%r] at line %d is not built by a call"
+                    % (OUTCOME_KEY, lineno))
+        callee = _source(value.func, text).split(".")[-1]
+        if callee != "outcome_column":
+            return ("payload[%r] at line %d is built by %s(), not "
+                    "outcome_column()" % (OUTCOME_KEY, lineno, callee))
+        positional = list(value.args)
+        keywords = {kw.arg: kw.value for kw in value.keywords if kw.arg}
+        rows = keywords.get("n")
+        if rows is None and positional:
+            rows = positional[0]
+        verdict = keywords.get("verdict")
+        if verdict is None and len(positional) > 1:
+            verdict = positional[1]
+        if rows is None or verdict is None:
+            return ("payload[%r] at line %d must pass both the row count and "
+                    "the verdict" % (OUTCOME_KEY, lineno))
+        rows_text = _source(rows, text)
+        verdict_text = _source(verdict, text)
+        if ("len(" not in rows_text.replace(" ", "")
+                or "samples" not in rows_text):
+            return ("payload[%r] row count at line %d is %r, not "
+                    "len(samples)" % (OUTCOME_KEY, lineno, rows_text))
+        if "term_verdict" not in verdict_text:
+            return ("payload[%r] verdict at line %d is %r, not term_verdict"
+                    % (OUTCOME_KEY, lineno, verdict_text))
+    saves = [node.lineno for node in ast.walk(dump)
+             if isinstance(node, ast.Call)
+             and _source(node.func, text).split(".")[-1] == "savez_compressed"]
+    if saves and min(saves) < max(lineno for lineno, _ in stores):
+        return ("payload[%r] is written after np.savez_compressed(), so it "
+                "never reaches the file" % OUTCOME_KEY)
+    return None
+
+
+def main() -> int:
+    check_values()
+    check_dtype()
+    error = recorder_wiring_error(RECORDER.read_text(encoding="utf-8"))
+    assert error is None, error
     print("RECORDER_PAYLOAD_TEST OK", flush=True)
     return 0
 
```
