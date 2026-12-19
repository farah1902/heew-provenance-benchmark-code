"""D47: what the rebuild changed. Compares the version files built before D47 (a copy kept in
data/interim/versions_pre_D47/, git-ignored) with the rebuilt data/versions/.

Per version x variable (buildings, 147 x 78,888 cells; aggregates, 5 x 78,888 hours): cells present, missing, filled by
us (S) and not installed, before and after; the D20 50 % fold rule (V1 and V3) before and after, per aggregate and
fold. Checks: V0, the flags (m, Z, NI, M, Magg, EX, hourly G/B/C) and V2's r5_outlier are byte-identical (so NB3,
which read only the raw values, the flags and r5_outlier, is unaffected); V3's S-H-ESD removals are unchanged; every
changed V1 building cell is a code 4 cell. V3's removal arrays (removed_shesd, rounding level, at cap) are the only
V3 arrays the F29 tool (tools/mostly_zero_columns.py) reads.
Run from the repo root after NB2: python -E -P -X utf8 tools/d47_compare.py   (about 1 min)
Writes results/nb2_versions/d47_version_change.csv, d47_fold_rule_change.csv, d47_checks.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import versions as vs    # noqa: E402

OLD = REPO / "data" / "interim" / "versions_pre_D47"
NEW = vs.VERSIONS_DIR
OUT = REPO / "results" / "nb2_versions"
assert OLD.exists(), "the pre-D47 copy of data/versions is needed"

rows, fold_rows, checks = [], [], {}
for f in ("hourly",):
    a, b = vs.load_version("flags", f, OLD), vs.load_version("flags", f, NEW)
    checks[f"flags_{f}_identical"] = all(vs.array_sha256(a[x]) == vs.array_sha256(b[x]) for x in a)
for k in vs.METERED:
    fa, fb = vs.load_version("flags", k, OLD), vs.load_version("flags", k, NEW)
    checks[f"flags_{k}_identical"] = set(fa) == set(fb) and all(vs.array_sha256(fa[x]) == vs.array_sha256(fb[x])
                                                                 for x in fa)
    m = fb["m"]
    for V in vs.VERSIONS:
        a, b = vs.load_version(V, k, OLD), vs.load_version(V, k, NEW)
        if V == "V0":
            checks[f"V0_{k}_identical"] = all(vs.array_sha256(a[x]) == vs.array_sha256(b[x]) for x in a)
        if V == "V2":
            checks[f"V2_{k}_r5_outlier_identical"] = vs.array_sha256(a["r5_outlier"]) == vs.array_sha256(b["r5_outlier"])
        if V == "V3":
            checks[f"V3_{k}_shesd_removals_identical"] = all(          # F29 reads only these from V3
                vs.array_sha256(a[x]) == vs.array_sha256(b[x])
                for x in ("removed_shesd", "shesd_rounding_level", "shesd_at_cap"))
        sb_old, sb_new = a["status"][vs.N_AGG:], b["status"][vs.N_AGG:]
        xo, xn = a["value"][vs.N_AGG:], b["value"][vs.N_AGG:]
        changed = ~((xo == xn) | (np.isnan(xo) & np.isnan(xn))) | (sb_old != sb_new)
        if V in ("V1", "V3"):
            checks[f"{V}_{k}_changed_building_cells_all_code4"] = bool((m[changed] == 4).all())
        for lvl, so, sn in (("building", sb_old, sb_new), ("aggregate", a["status"][:vs.N_AGG], b["status"][:vs.N_AGG])):
            for code, name in vs.STATUS.items():
                rows.append(dict(version=V, variable=k, level=lvl, status=name, before=int((so == code).sum()),
                                 after=int((sn == code).sum())))
        rows.append(dict(version=V, variable=k, level="building", status="changed_cells_value_or_status",
                         before=0, after=int(changed.sum())))
        if V in ("V1", "V3"):
            fo = pd.DataFrame(vs.v1_aggregate_folds(k, a["status"][:vs.N_AGG]))
            fn = pd.DataFrame(vs.v1_aggregate_folds(k, b["status"][:vs.N_AGG]))
            j = fo.merge(fn, on=["variable", "aggregate", "fold", "train_start", "train_end", "hours"],
                         suffixes=("_before", "_after"))
            j.insert(0, "version", V)
            fold_rows.append(j)
    print(k, "done", flush=True)

C = pd.DataFrame(rows)
C["change"] = C.after - C.before
C.to_csv(OUT / "d47_version_change.csv", index=False)
FR = pd.concat(fold_rows, ignore_index=True)
FR["present_share_before"] = FR.present_share_before.round(4)
FR["present_share_after"] = FR.present_share_after.round(4)
FR.to_csv(OUT / "d47_fold_rule_change.csv", index=False)
checks = {k_: bool(v) for k_, v in checks.items()}
checks["NB3_inputs_unchanged"] = all(v for k_, v in checks.items() if k_.startswith("flags_") or "r5_outlier" in k_)
checks["F29_V3_inputs_unchanged"] = all(v for k_, v in checks.items() if "shesd_removals" in k_)
(OUT / "d47_checks.json").write_text(json.dumps(dict(tool="tools/d47_compare.py", checks=checks), indent=1),
                                     encoding="utf-8")
pd.set_option("display.width", 220)
print(C[C.change != 0].to_string(index=False))
print(FR[FR.passes_before != FR.passes_after].to_string(index=False))
print(json.dumps(checks, indent=1))
