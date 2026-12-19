"""D69: draw and save the fixed 10 % cell sample of the test folds (src/cell_sample.py), once; check the reload.
Refuses to overwrite a saved sample whose hashes differ (the sample is drawn once).
Usage: python -E -P -X utf8 tools/d69_sample.py
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import cell_sample as cs  # noqa: E402

samples = cs.draw()
mp = cs.DIR / "sample_manifest.json"
if mp.exists():
    old = json.loads(mp.read_text(encoding="utf-8"))["files"]
    new = {f"sample_{f}_{k}_{lv}.npz": cs.content_hash(n, S) for (f, k, lv), (n, S) in samples.items()}
    assert {a: b["sha256"] for a, b in old.items()} == new, "a different sample is already saved (D69: drawn once)"
    print("sample already saved; the redraw reproduces every hash")
else:
    man = cs.save(samples)
    print(json.dumps({a: {x: b[x] for x in ("series", "hours", "cells", "share")} for a, b in man["files"].items()},
                     indent=0))
for (f, k, lv), (n, S) in samples.items():
    n2, S2 = cs.load(f, k, lv)
    assert n2 == n and np.array_equal(S2, S)
    yh = cs.YEAR[cs.fold_hours(f)]
    for y in cs.FOLD_YEARS[f]:
        c = S[:, yh == y].sum(1)
        assert (c == int(np.floor(cs.SHARE * (yh == y).sum() + 0.5))).all(), (f, k, lv, y)
print("reload and per-series-year counts checked")
