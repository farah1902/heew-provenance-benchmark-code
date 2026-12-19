"""D60: the single scoring pass, one command (D64 item 3). Runs, in order, only when every input is complete:

  1. tools/nb5_analysis.py --fold A --scoring-pass       (NB5 outputs, test fold A: 2018-2019)
  2. tools/nb5_analysis.py --fold B --scoring-pass       (NB5 outputs, test fold B: 2020-2022)
  3. tools/nb3_forecast_score.py --scoring-pass          (D61: forecasting on NB3's injected cells; the four CPU
                                                         models and N-HiTS seed 0, results/nb3_forecast/nhits_manifest.json)
  4. tools/nb6_forecast_score.py --scoring-pass          (NB6 part ii: BDG2 2017)

--check prints what is ready and what is missing; it reads status files and manifests only, never a prediction.
Without --check, the pass starts only if every check is true; each step's log goes to data/interim/d60/<step>.log and
a record (start, end, exit code, the commit) to results/d60_scoring_pass.json. A step that fails stops the pass.

    python -E -P -X utf8 tools/d60_scoring_pass.py --check
    python -E -P -X utf8 tools/d60_scoring_pass.py --run              # once, after the deep test folds (D59)
    python -E -P -X utf8 tools/d60_scoring_pass.py --resume --reason "..."

--resume (D60 fix, 2026-12-16): after a step failed, runs the failed step and the ones after it; a step that ended
with exit 0 is never run again. It refuses unless the failed step's output folder is empty (no score written) and
every check but "already_run" is true. The failed step's log is kept as <step>.failed<n>.log; the record gets a
"resumed" entry (time, commit, reason) and the new step rows.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
PY = [sys.executable, "-E", "-P", "-X", "utf8", "-W", "ignore"]
TEST = "results/nb5/test"                               # D68: every output of the pass under results/nb5/test/
STEPS = [("nb5_A", ["tools/nb5_analysis.py", "--fold", "A", "--scoring-pass"]),            # -> test/A
         ("nb5_B", ["tools/nb5_analysis.py", "--fold", "B", "--scoring-pass"]),            # -> test/B
         ("d61", ["tools/nb3_forecast_score.py", "--scoring-pass", "--out", f"{TEST}/d61"]),
         ("nb6", ["tools/nb6_forecast_score.py", "--scoring-pass", "--out", f"{TEST}/nb6"])]


def checks() -> dict:
    c = {}
    st = REPO / "results" / "nb4_forecast" / "deep_test" / "status.csv"
    if st.exists():
        s = pd.read_csv(st)
        c["deep_test_folds_done"] = bool(len(s) and (s["status"] == "done").all())
        c["deep_test_units_done"] = f"{int((s['status'] == 'done').sum())}/{len(s)}"
    else:
        c["deep_test_folds_done"] = False
        c["deep_test_units_done"] = "no status.csv yet (tools/nb4_deep_test_pull.py writes it)"
    c["cpu_test_folds_pred_files"] = len(list((REPO / "data" / "interim" / "nb4_folds" / "pred").glob("*_A.npz"))) + \
        len(list((REPO / "data" / "interim" / "nb4_folds" / "pred").glob("*_B.npz")))
    man = REPO / "results" / "nb3_forecast" / "predictions_manifest.json"
    m = json.loads(man.read_text(encoding="utf-8")) if man.exists() else {}
    c["d61_predictions_complete"] = bool(m.get("complete"))
    c["d61_pred_files"] = m.get("n_pred_files", len(m.get("files", {})))
    nh = REPO / "results" / "nb3_forecast" / "nhits_manifest.json"   # D61 item 4: N-HiTS seed 0 (Colab)
    n_ = json.loads(nh.read_text(encoding="utf-8")) if nh.exists() else {}
    # D67 (2026-12-15): the Colab session ended early; N-HiTS enters where its inputs are complete (E A, E B: seeds
    # 0-9; C A: seeds 0-8): 2 + 10 x 5 + 2 + 10 x 5 + 2 + 9 x 5 = 151 files, every V2 gate passed
    cl_ = ("C0", "C-lin", "C-snaive", "C-HEEW", "C-BDG2")
    need = [f"{k}_{f}_{i}" for (k, f, seeds) in (("E", "A", range(10)), ("E", "B", range(10)), ("C", "A", range(9)))
            for i in ["V2", "ref"] + [f"s{s_}_{c_}" for s_ in seeds for c_ in cl_]]
    have = set(n_.get("files", {}))
    c["d61_nhits_complete"] = bool(n_.get("gates_passed") and not n_.get("smoke") and set(need) <= have)
    c["d61_nhits_files"] = f"{len(set(need) & have)}/{len(need)} of the D67 set ({n_.get('files_found', 0)} pulled)"
    summ = REPO / "results" / "nb6_bdg2" / "forecast_summary.json"
    s6 = json.loads(summ.read_text(encoding="utf-8")) if summ.exists() else {}
    c["nb6_predictions_complete"] = bool(s6.get("complete"))
    c["nb6_pred_files"] = s6.get("n_pred_files")
    sw = REPO / "data" / "interim" / "nb4_version_effect" / "pred"
    cpu_files = lambda pat: [p for p in sw.glob(pat) if not p.name.startswith(("nhits_", "patchtst_"))]  # noqa: E731
    # D68: the test folds' swaps = the development fold's, LightGBM seed 0 only (no seed-1 or stale seed-2 files)
    want = [p.name[:-len("_dev.npz")] for p in cpu_files("*_dev.npz")
            if "_s2_" not in p.name and not (p.name.startswith("lgbm_") and "_s0_" not in p.name)]
    for f in ("A", "B"):                                  # F40 decomposition: swapped-input predictions (D64, no score)
        pc = REPO / "results" / "nb4_forecast" / "version_effect" / f / "predict_checks.json"
        j = json.loads(pc.read_text(encoding="utf-8")) if pc.exists() else {}
        n = sum((sw / f"{w}_{f}.npz").exists() for w in want)
        rep = str(j.get("reproduced", "0 of 0")).split(" of ")
        c[f"swapped_pred_{f}"] = f"{n}/{len(want)} (D68: LightGBM seed 0)"
        # D69: every group of the list has its S(A, A) checks recorded and reproduced, for V0, V1 and V2
        rp = REPO / "results" / "nb4_forecast" / "version_effect" / f / "reproduction.csv"
        R_ = pd.read_csv(rp) if rp.exists() else pd.DataFrame(columns=["model", "variable", "level", "horizon",
                                                                        "version", "seed", "reproduced"])
        okset = {(r.model, r.variable, r.level, r.horizon, r.version, -1 if pd.isna(r.seed) else int(r.seed))
                 for r in R_.itertuples() if bool(r.reproduced)}
        groups = set()
        for w in want:
            parts = w.split("_")
            mdl = "_".join(parts[:2]) if parts[0] == "naive" else parts[0]
            rest = parts[2:] if parts[0] == "naive" else parts[1:]
            sd = int(rest[-1][1:]) if rest[-1].startswith("s") else -1
            groups.add((mdl, rest[0], rest[1], rest[2], sd))
        miss = sorted(g for g in groups if not all((*g[:4], V, g[4]) in okset for V in ("V0", "V1", "V2")))
        c[f"swapped_{f}_gates_missing"] = f"{len(miss)} of {len(groups)} groups"
        c[f"swapped_{f}_complete"] = n == len(want) and rep[0] == rep[1] and rep[1] != "0" and not miss
    try:                                                  # D69: the fixed 10 % cell sample, hash-checked
        sys.path.insert(0, str(REPO / "src"))
        import cell_sample as cs
        mf = json.loads((cs.DIR / "sample_manifest.json").read_text(encoding="utf-8"))["files"]
        for fn in mf:
            _, f_, k_, lv_ = fn[:-4].split("_", 3)
            cs.load(f_, k_, lv_)
        c["d69_sample"] = f"{len(mf)} files, content hashes match the manifest"
        c["d69_sample_ok"] = len(mf) == 16
    except Exception as e:                                # noqa: BLE001
        c["d69_sample"], c["d69_sample_ok"] = f"missing or changed: {e}", False
    dm = REPO / "results" / "nb4_forecast" / "version_effect" / "deep_swap_manifest.json"   # D65 (Colab, seed 0)
    d_ = json.loads(dm.read_text(encoding="utf-8")) if dm.exists() else {}
    c["deep_swapped"] = (f"{d_.get('swapped_found', 0)}/{d_.get('swapped_expected', 144)}, gates failed "
                         f"{d_.get('gates_failed', [])}; D67: not required (no Colab time left), the test-fold "
                         "decomposition covers the CPU models")
    c["already_run"] = (REPO / "results" / "d60_scoring_pass.json").exists()
    c["ready"] = (c["deep_test_folds_done"] and c["d61_predictions_complete"] and c["d61_nhits_complete"]
                  and c["d69_sample_ok"]
                  and c["nb6_predictions_complete"]
                  and c["swapped_A_complete"] and c["swapped_B_complete"]
                  and not c["already_run"])
    return c


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--reason", default="")
    A = ap.parse_args()
    c = checks()
    print(json.dumps(c, indent=1))
    if A.check or not (A.run or A.resume):
        sys.exit(0)
    logs = REPO / "data" / "interim" / "d60"
    logs.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = REPO / "results" / "d60_scoring_pass.json"
    todo = STEPS
    if A.resume:
        if not out.exists():
            sys.exit("D60 --resume: no record of a pass; use --run.")
        rec = json.loads(out.read_text(encoding="utf-8"))
        ok = {r["step"] for r in rec["steps"] if r["exit_code"] == 0}
        first = next((i for i, (nm, _) in enumerate(STEPS) if nm not in ok), None)
        if first is None:
            sys.exit("D60 --resume: every step already ended with exit 0; nothing to run.")
        if [nm for nm, _ in STEPS[:first]] != [r["step"] for r in rec["steps"] if r["exit_code"] == 0][:first]:
            sys.exit("D60 --resume: the record's finished steps are not a prefix of the step list.")
        name0, cmd0 = STEPS[first]
        od = REPO / cmd0[cmd0.index("--out") + 1] if "--out" in cmd0 else None
        if od is not None and od.exists() and any(od.iterdir()):
            sys.exit(f"D60 --resume: {od} is not empty: the failed step may have written a score; the author decides.")
        if not all(v for kk, v in c.items() if kk not in ("already_run", "ready") and isinstance(v, bool)):
            sys.exit("D60 --resume: a check other than already_run is false; nothing scored.")
        if not A.reason:
            sys.exit("D60 --resume: give --reason.")
        lg = logs / f"{name0}.log"
        if lg.exists():
            n_ = 1
            while (logs / f"{name0}.failed{n_}.log").exists():
                n_ += 1
            lg.rename(logs / f"{name0}.failed{n_}.log")
        rec.setdefault("resumed", []).append(dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), commit=commit,
                                                  from_step=name0, reason=A.reason, checks=c))
        todo = STEPS[first:]
    else:
        if not c["ready"]:
            sys.exit("D60: not every input is complete (or the pass already ran); nothing scored.")
        rec = dict(decision="D60 (one scoring pass), D64", commit=commit, checks=c, steps=[])
    for name, cmd in todo:
        t0 = time.time()
        with open(logs / f"{name}.log", "w", encoding="utf-8") as fh:
            rc = subprocess.run(PY + cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT).returncode
        rec["steps"].append(dict(step=name, command=" ".join(cmd), start=time.strftime("%Y-%m-%dT%H:%M:%S",
                                 time.localtime(t0)), runtime_s=round(time.time() - t0, 1), exit_code=rc))
        out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(f"{name}: exit {rc}, {time.time() - t0:.0f} s")
        if rc != 0:
            sys.exit(f"D60: step {name} failed (log data/interim/d60/{name}.log); the pass stops here.")
    print("D60 scoring pass complete: results/d60_scoring_pass.json")
