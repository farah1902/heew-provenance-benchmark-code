"""Progress of the NB4 fold run (D51, D57, D58) and a projection of the CPU time left, per model family. Reads only.

Units (D58): (family, variable, level, horizon, version) x fold, folds dev (train 2014-2016, predict 2017; the
reproduction gate), A (train 2014-2017, predict 2018-2019) and B (train 2014-2019, predict 2020-2022).
  V0-V2: naive, Ridge, LightGBM (seeds --seeds, D58 item 3); V3: LightGBM control (V1 configuration, seed 0): the
  development refit (tools/nb4_dev_run.py --config-from V1), then folds dev, A, B.
A unit is done when its run file exists (results/nb4_forecast/folds/runs/<unit>_<fold>.json; the V3 control refit:
results/nb4_forecast/dev/runs/lgbm_*_V3.json). A LightGBM dev unit counts its saved seeds.

Projection (an estimate, not a measurement; seconds on this machine, 8 threads):
  LightGBM, per seed at the dev fold: fit = the fold run's fit time if done, else the development refit time x the
    median ratio fold-run / development-refit over the units done (> 30 s); prediction and saving = the fold run's
    (runtime - build - fits) / seeds if done, else the median share of the fit; build = the fold run's if done, else
    the development build. Test fold: (build + fits) x training years / 3 + prediction x evaluation years (A: 4 and 2
    years, B: 6 and 3). Calibrated by actual / projected over finished test-fold units once there are any.
  Ridge: the fold run's dev time if done, else the development run time; test fold x training years / 3 (the SVD cost
    grows with the training rows). Naive: its dev time per fold.
  V3 control refit: the V1 development refit of seed 0 (fit + build); its folds as LightGBM with seed 0 and the V1
    unit's times.
  --alone: every LightGBM fit at its development refit time (ratio 1), for a machine running nothing else; the
    default uses the fold run's measured fits, some of which ran alongside other jobs (slower).
Run from the repo root: python -E -P -X utf8 tools/nb4_folds_progress.py [--seeds 0,1,2] [--alone]
"""
import argparse
import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEV = REPO / "results" / "nb4_forecast" / "dev" / "runs"
RUNS = REPO / "results" / "nb4_forecast" / "folds" / "runs"
PROG = REPO / "data" / "interim" / "nb4_folds" / "progress"
FOLDS = {"dev": (3, 1), "A": (4, 2), "B": (6, 3)}            # training years, evaluation years

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="0,1,2", help="LightGBM V0-V2 seeds of the test folds (D58 item 3)")
ap.add_argument("--alone", action="store_true", help="LightGBM fits at the development refit times (ratio 1)")
A = ap.parse_args()
SEEDS = [int(s) for s in A.seeds.split(",")]


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


bases = sorted(p.stem for p in DEV.glob("*.json") if p.stem.split("_")[0] in ("naive", "ridge", "lgbm")
               and p.stem.split("_")[-1] in ("V0", "V1", "V2"))
v3 = sorted(b[:-2] + "V3" for b in bases if b.startswith("lgbm") and b.endswith("_V1"))

# LightGBM per-seed dev-fold times
lg = {}
for b in [b for b in bases if b.startswith("lgbm")]:
    d = load(DEV / f"{b}.json")
    ref = {int(r["seed"]): r for r in d["refits"]}
    p = load(PROG / f"{b}_dev.progress.json") or {"refits": {}}
    r = load(RUNS / f"{b}_dev.json")
    fit = {int(s): v["fit_s"] for s, v in p["refits"].items()}
    build = next((v["build_s"] for v in p["refits"].values()), None)
    pred = (r["runtime_s"] - build - sum(fit.values())) / len(fit) if r and fit else None
    lg[b] = dict(dev_fit=fit, dev_ref={s: ref[s]["runtime_s"] for s in ref}, dev_build=max(
        (v.get("build_s") or 0) for v in ref.values()), build=build, pred=pred, done_seeds=set(fit))
ratios = [statistics.mean(u["dev_fit"].values()) / statistics.mean(u["dev_ref"][s] for s in u["dev_fit"])
          for u in lg.values() if u["dev_fit"] and statistics.mean(u["dev_ref"].values()) > 10]
ratio = statistics.median(ratios) if ratios else 1.0
if A.alone:
    ratio = 1.0
    for u in lg.values():
        u["dev_fit"] = {s: u["dev_ref"][s] for s in u["dev_fit"]}
pshare = [u["pred"] / statistics.mean(u["dev_fit"].values()) for u in lg.values()
          if u["pred"] is not None and len(u["dev_fit"]) == 3 and statistics.mean(u["dev_fit"].values()) > 30]
pshare = statistics.median(pshare) if pshare else 0.15


def lg_seed(b, s):
    u = lg[b]
    fit = u["dev_fit"].get(s, u["dev_ref"].get(s, statistics.mean(u["dev_ref"].values())) * ratio)
    pred = u["pred"] if u["pred"] is not None else pshare * fit
    return fit, pred


def lg_build(b):
    return lg[b]["build"] if lg[b]["build"] is not None else lg[b]["dev_build"]


def lg_fold(b, fold, seeds):
    ty, ey = FOLDS[fold]
    t = lg_build(b) * ty / 3
    for s in seeds:
        fit, pred = lg_seed(b, s)
        t += fit * ty / 3 + pred * ey
    return t


def ridge_dev(b):
    r = load(RUNS / f"{b}_dev.json")
    return r["runtime_s"] if r else load(DEV / f"{b}.json")["runtime_s"]


# calibration on finished test folds
cal = {}
for fam in ("lgbm", "ridge"):
    pj, ac = 0.0, 0.0
    for b in bases + v3:
        if not b.startswith(fam):
            continue
        for f in ("A", "B"):
            r = load(RUNS / f"{b}_{f}.json")
            if r and r.get("runtime_s", 0) > 60:
                src = b if not b.endswith("V3") else b[:-2] + "V1"
                seeds = [0] if b.endswith("V3") else SEEDS
                pj += lg_fold(src, f, seeds) if fam == "lgbm" else ridge_dev(b) * FOLDS[f][0] / 3
                ac += r["runtime_s"]
    cal[fam] = ac / pj if pj else None

done, total, left = {}, {}, {}
for b in bases + v3:
    fam = b.split("_")[0]
    fam_l = "lgbm V3 control" if b.endswith("V3") else ("lgbm V0-V2" if fam == "lgbm" else fam)
    stages = (["control"] if b.endswith("V3") else []) + list(FOLDS)
    for st in stages:
        total[fam_l] = total.get(fam_l, 0) + 1
        if st == "control":
            if (DEV / f"{b}.json").exists():
                done[fam_l] = done.get(fam_l, 0) + 1
            else:
                v1 = lg[b[:-2] + "V1"]
                left[fam_l] = left.get(fam_l, 0) + v1["dev_ref"][0] + v1["dev_build"]
            continue
        if (RUNS / f"{b}_{st}.json").exists():
            done[fam_l] = done.get(fam_l, 0) + 1
            continue
        if fam == "naive":
            r = load(RUNS / f"{b}_dev.json")
            t = r["runtime_s"] if r else 2.0
        elif fam == "ridge":
            t = ridge_dev(b) * FOLDS[st][0] / 3 * (cal["ridge"] or 1.0 if st != "dev" else 1.0)
        else:
            src, seeds = (b[:-2] + "V1", [0]) if b.endswith("V3") else (b, SEEDS)
            if st == "dev":
                todo = [s for s in seeds if b.endswith("V3") or s not in lg[b]["done_seeds"]]
                t = (lg_build(src) if todo else 0.0) + sum(sum(lg_seed(src, s)) for s in todo)
            else:
                t = lg_fold(src, st, seeds) * (cal["lgbm"] or 1.0)
        left[fam_l] = left.get(fam_l, 0) + t

nd, nt = sum(done.values()), sum(total.values())
print(f"LightGBM V0-V2 seeds: {SEEDS}")
print("units done / total: " + ", ".join(f"{k} {done.get(k, 0)}/{total[k]}" for k in total) + f"; all {nd}/{nt}")
print("projected CPU hours left: " + ", ".join(f"{k} {left.get(k, 0) / 3600:.1f}" for k in total)
      + f"; all {sum(left.values()) / 3600:.1f} h ({sum(left.values()) / 86400:.2f} days)")
print(f"basis: fold-run / development-refit fit ratio median {ratio:.2f} (range {min(ratios, default=1):.2f}-"
      f"{max(ratios, default=1):.2f}, {len(ratios)} units); prediction share of a fit {pshare:.2f}; test-fold "
      "calibration " + ", ".join(f"{k} {'%.2f' % v if v else 'none yet'}" for k, v in cal.items()))
