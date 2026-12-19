"""D64 Outcome item 5 m (the author's decision of 2026-12-14): checks of the D61 inputs under the input rule "each model
family keeps the input rule it was trained with; only the injected cells change". Reads the D61 units, the V2 series,
NB3's rebuilt masks and the N-HiTS bundle (tools/nb3_forecast_nhits_bundle.py); no prediction is read, nothing is
scored.

Per variable and fold (the unit's series; all hours to the fold's last test hour, and the prediction window = from 168 h
before the first test hour, the hours that enter a test-year input window):
  ref_vs_v2        cells where V2 and ref (the valid raw values) both hold the same value, differ, or only one holds a
                   value; the N-HiTS masks of D64 item 5 m (V2's ok, and ok AND ref has a value) and where they differ;
                   V2's status at the cells with a value that are not targets
  injected         per test seed: injected cells, those that are not V2 targets, those without a ref value
  cleaners         per cleaner, the median over the 10 test seeds (min, max) of the cells where the input differs
                   from ref OUTSIDE the injected cells (D61 item 3: whole output series), split into V2 targets and
                   non-targets, and the cells where the N-HiTS mask of rule m changes outside the injected cells
  test_years       D66 (2026-12-14): in the test years, per cleaner the cells it changes outside the injected cells
                   (value or availability; NaN to NaN is no change): V2 targets, those that are also eligible (M = 1,
                   the cells the scorer reads), non-targets; and R's comparison set (eligible, not injected) before
                   D66 and with D66 (also not changed by any cleaner); median (min, max) over the 10 test seeds
Output: results/nb3_forecast/input_check.json.
Run from the repo root: python -E -P -X utf8 -W ignore tools/nb3_forecast_input_check.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))
import nb3_forecast_run as R  # noqa: E402
from heew_io import BN_ROWS, ENTITIES, load_energy  # noqa: E402
import cleaners as cl  # noqa: E402
import versions as vs  # noqa: E402

BUNDLE = REPO / "data" / "interim" / "nb3_forecast_nhits"


def counts(x, ref, ok, W):
    fx, fr = np.isfinite(x), np.isfinite(ref)
    both = fx & fr & W
    return dict(cells=int(W.sum()), same_value=int((both & (x == ref)).sum()),
                different_value=int((both & (x != ref)).sum()), v2_value_ref_none=int((fx & ~fr & W).sum()),
                ref_value_v2_none=int((~fx & fr & W).sum()), mask_v2_gate=int((ok & W).sum()),
                mask_ref_rule_m=int((ok & fr & W).sum()), mask_differs=int((ok & ~fr & W).sum()),
                v2_value_not_target=int((fx & ~ok & W).sum()))


def med(v):
    return dict(median=float(np.median(v)), min=int(np.min(v)), max=int(np.max(v)))


def main():
    t0 = time.time()
    summ = json.loads((R.NB3 / "test_summary.json").read_text(encoding="utf-8"))
    EV = pd.read_csv(R.NB3 / "test_events.csv.gz")
    out = dict(decision="D64 Outcome item 5 m (2026-12-14)", scored=False, units={})
    for k in R.VARS:
        RAW_B = load_energy("raw")[k][BN_ROWS]
        el_all, groups = R.nb3_eligible(k)
        ref_full = R.cleaner_series("ref", RAW_B, None, k)
        refb = np.load(BUNDLE / f"ref_{k}.npz")
        REF, rpos = refb["x"], refb["bn_pos"].astype(int)
        masks = {s: R.mask_for(s, k, EV, groups, summ["mask_sha256"]) for s in R.SEEDS}
        diffs = {s: np.load(BUNDLE / f"diffs_{k}_s{s}.npz") for s in R.SEEDS}
        st_all = vs.load_version("V2", k)["status"]
        for f in R.FOLD_SPEC:
            u = R.Unit(k, f, el_all)
            x, ok = u.x_v2, u.ok
            ref = ref_full[u.bnpos][:, :u.NCUT]
            rows = np.searchsorted(rpos, u.bnpos)
            assert np.array_equal(rpos[rows], u.bnpos) and np.array_equal(REF[rows][:, :u.NCUT], ref, equal_nan=True)
            win = np.zeros(u.NCUT, bool)
            win[u.T0 - 168:] = True
            Wall = np.ones(x.shape, bool)
            Wwin = np.broadcast_to(win, x.shape)
            st = st_all[[ENTITIES.index(n) for n in u.names]][:, :u.NCUT]
            sv, sc = np.unique(st[np.isfinite(x) & ~ok], return_counts=True)
            res = dict(series=len(u.names), hours=u.NCUT, first_test_hour_index=u.T0,
                       ref_vs_v2=dict(all_hours=counts(x, ref, ok, Wall), prediction_window=counts(x, ref, ok, Wwin),
                                      v2_status_where_value_not_target={int(a): int(b) for a, b in zip(sv, sc)}),
                       injected={}, cleaners={})
            inj = {s: masks[s][u.bnpos][:, :u.NCUT] for s in R.SEEDS}
            fr = np.isfinite(ref)
            res["injected"] = dict(cells_per_seed=[int(inj[s].sum()) for s in R.SEEDS],
                                   not_v2_target_per_seed=[int((inj[s] & ~ok).sum()) for s in R.SEEDS],
                                   no_ref_value_per_seed=[int((inj[s] & ~fr).sum()) for s in R.SEEDS])
            bc = np.load(BUNDLE / f"cells_{k}_{f}.npz")             # the scorer's mapping (D66)
            assert np.array_equal(bc["rows"].astype(int), rows) and np.array_equal(bc["sel"], u.sel)
            T = slice(u.T0, u.NCUT)
            okT, sel = ok[:, T], u.sel
            ty = {c: {key: [] for key in ("changed", "changed_target", "changed_target_eligible",
                                          "changed_not_target")} for c in cl.CLEANERS}
            comp = dict(before_D66=[], D66=[])
            for s in R.SEEDS:
                d, injT = diffs[s], inj[s][:, T]
                any_ = np.zeros(sel.shape, bool)
                for c in cl.CLEANERS:
                    r, t, v = d[f"r_{c}"].astype(int), d[f"t_{c}"].astype(int), d[f"v_{c}"]
                    q = ~(np.isnan(v) & np.isnan(REF[r, t]))
                    C_ = np.zeros(REF.shape, bool)
                    C_[r[q], t[q]] = True
                    C_ = C_[rows][:, T] & ~injT
                    any_ |= C_
                    ty[c]["changed"].append(int(C_.sum()))
                    ty[c]["changed_target"].append(int((C_ & okT).sum()))
                    ty[c]["changed_target_eligible"].append(int((C_ & okT & sel).sum()))
                    ty[c]["changed_not_target"].append(int((C_ & ~okT).sum()))
                comp["before_D66"].append(int((sel & ~injT).sum()))
                comp["D66"].append(int((sel & ~injT & ~any_).sum()))
            res["test_years"] = dict(eligible=int(sel.sum()),
                                     cleaners={c: {key: med(v) for key, v in a.items()} for c, a in ty.items()},
                                     r_comparison_set={key: med(v) for key, v in comp.items()})
            for c in cl.CLEANERS:
                acc = {key: [] for key in ("outside_all", "outside_window", "outside_window_target",
                                           "outside_window_not_target", "mask_changed_outside_window",
                                           "injected_window_available")}
                for s in R.SEEDS:
                    d = diffs[s]
                    r, t, v = d[f"r_{c}"].astype(int), d[f"t_{c}"], d[f"v_{c}"]
                    D = np.zeros(REF.shape, bool)
                    D[r, t] = True
                    Xf = np.isfinite(REF)
                    Xf[r, t] = np.isfinite(v)
                    D, Xf = D[rows][:, :u.NCUT], Xf[rows][:, :u.NCUT]
                    outside = D & ~inj[s]
                    acc["outside_all"].append(int(outside.sum()))
                    ow = outside & Wwin
                    acc["outside_window"].append(int(ow.sum()))
                    acc["outside_window_target"].append(int((ow & ok).sum()))
                    acc["outside_window_not_target"].append(int((ow & ~ok).sum()))
                    acc["mask_changed_outside_window"].append(int((ow & ok & (Xf != fr)).sum()))
                    acc["injected_window_available"].append(int((inj[s] & Wwin & ok & Xf).sum()))
                res["cleaners"][c] = {key: med(v) for key, v in acc.items()}
            out["units"][f"{k}_{f}"] = res
            print(f"{k} {f}: ref vs V2 window {res['ref_vs_v2']['prediction_window']}", flush=True)
    out["runtime_s"] = round(time.time() - t0, 1)
    p = REPO / "results" / "nb3_forecast" / "input_check.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written", p.relative_to(REPO), f"({out['runtime_s']} s)")


if __name__ == "__main__":
    main()
