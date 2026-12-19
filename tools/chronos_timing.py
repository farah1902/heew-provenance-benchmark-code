"""Chronos-Bolt timing check (D38 item 10; author's request 2026-12-06): Tier A, development fold, day-ahead, CPU.

Zero-shot, no training. Day-ahead forecasts issued at 23:00 of day D for hours 00-23 of day D + 1, for every 2017
target day (issue hours 2016-12-31 23:00 ... 2017-12-30 23:00). Context = the version's values up to and including
the issue hour (D38 item 1), at most the model's context length; NaN where the version has no value (the pipeline
masks NaN). Tier A (guide §8): Electricity and Cooling, every building and aggregate row (Total, CN01-CN04); a
(series, issue hour) is forecast when its context has at least one value. Point forecast = the 0.5 quantile.

Sanity only (not a result): MASE (guide scale, D34) on the 2017 E^meas cells of the Electricity buildings, against
the daily seasonal naive y(t - 24) from the same version.

Needs chronos-forecasting 1.5.3 and transformers 4.49.0 next to torch 2.2.0 (CPU). They are installed in a separate
virtual environment (transformers 5 needs torch >= 2.6): python -m venv --system-site-packages <env>;
<env>/Scripts/python -m pip install "chronos-forecasting==1.5.3" "transformers==4.49.0" -c <pins of this repo>.
Run from the repo root: <env>/Scripts/python -X utf8 tools/chronos_timing.py [--days N] [--model amazon/chronos-bolt-base]
Writes results/nb4_forecast/chronos_timing[_<tag>].json.
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")                 # transformers: do not import TensorFlow
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")   # public model: do not send a stored token
import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from heew_io import load_energy, BN, BN_ROWS, GRID, YEAR, ENTITIES, ARCHIVE_SHA256   # noqa: E402
import versions as vs                                                                # noqa: E402
import forecast as fc                                                                # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="amazon/chronos-bolt-base")
ap.add_argument("--version", default="V0")
ap.add_argument("--context", type=int, default=2048)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--days", type=int, default=0, help="first N issue days only (0 = all 365)")
ap.add_argument("--tag", default="")
a = ap.parse_args()

from chronos import BaseChronosPipeline              # noqa: E402
import importlib.metadata as md                      # noqa: E402

torch.set_num_threads(a.threads)
T0 = time.time()
pipe = BaseChronosPipeline.from_pretrained(a.model, device_map="cpu", torch_dtype=torch.float32)
load_s = time.time() - T0

TIER_A = ["E", "C"]
tau_all = np.flatnonzero(GRID.hour == 23)
tau_all = tau_all[tau_all + 1 < len(GRID)]
tau_all = tau_all[YEAR[tau_all + 1] == 2017]                                  # issue 23:00, target day in 2017
assert len(tau_all) == 365 and str(GRID[tau_all[0]]) == "2016-12-31 23:00:00", (len(tau_all), GRID[tau_all[0]])
taus = tau_all[: a.days] if a.days else tau_all

res = dict(model=a.model, version=a.version, context_length=a.context, batch=a.batch, threads=a.threads,
           issue_days=int(len(taus)), horizon="day-ahead (issued 23:00, leads 1-24)", tier_a=TIER_A,
           archive_sha256=ARCHIVE_SHA256, python=platform.python_version(), torch=torch.__version__,
           chronos=md.version("chronos-forecasting"), transformers=md.version("transformers"),
           cpu=platform.processor(), model_load_s=round(load_s, 1), per_variable={})
PRED = {}
for k in TIER_A:
    x, _ = fc.version_series(a.version, k)
    ctx_idx = taus[:, None] - np.arange(a.context - 1, -1, -1)[None, :]           # (issues, context)
    valid = ctx_idx >= 0
    jobs = [(i, j) for i in range(x.shape[0]) for j in range(len(taus))
            if np.isfinite(x[i, ctx_idx[j][valid[j]]]).any()]
    P = np.full((x.shape[0], len(GRID)), np.nan, np.float32)
    t1 = time.time()
    for s in range(0, len(jobs), a.batch):
        chunk = jobs[s:s + a.batch]
        ctx = np.stack([np.where(valid[j], x[i, np.maximum(ctx_idx[j], 0)], np.nan) for i, j in chunk])
        q = pipe.predict(torch.tensor(ctx, dtype=torch.float32), prediction_length=24)      # (B, 9, 24)
        med = q[:, 4, :].numpy()
        for (i, j), f in zip(chunk, med):
            P[i, taus[j] + 1: taus[j] + 25] = f
    dt = time.time() - t1
    PRED[k] = P
    res["per_variable"][k] = dict(series_rows=int(x.shape[0]), series_forecast=int(len({i for i, _ in jobs})),
                                  contexts=len(jobs), predict_s=round(dt, 1),
                                  ms_per_context=round(1000 * dt / max(len(jobs), 1), 2),
                                  finite_share=float(np.isfinite(P[:, taus[0] + 1: taus[-1] + 25]).mean()))
    print(k, res["per_variable"][k], flush=True)

tot_ctx = sum(v["contexts"] for v in res["per_variable"].values())
tot_s = sum(v["predict_s"] for v in res["per_variable"].values())
res["predict_s_total"] = round(tot_s, 1)
res["contexts_total"] = tot_ctx
full = 365 / len(taus)
res["projection_365_days_one_version_s"] = round(tot_s * full, 1)
# h = 1 needs one context per target hour (8,760 issue hours) instead of one per day: 24 times the contexts
res["projection_h1_one_version_s"] = round(tot_s * full * 24, 1)
res["projection_both_horizons_three_versions_h"] = round(tot_s * full * 25 * 3 / 3600, 2)

# sanity: Electricity buildings, 2017 E^meas cells of the forecast days, guide scale
RAW_B = load_energy("raw")["E"][BN_ROWS]
FL = vs.load_version("flags", "E")
TRAIN = (YEAR >= 2014) & (YEAR <= 2016)
scale = fc.weekly_scale(RAW_B, FL["M"], TRAIN)
x, _ = fc.version_series(a.version, "E")
xb = x[vs.N_AGG:]
days = np.zeros(len(GRID), bool)
for t in taus:
    days[t + 1: t + 25] = True
cells = FL["M"] & days[None, :] & np.isfinite(scale)[:, None]
naive = np.full_like(xb, np.nan)
naive[:, 24:] = xb[:, :-24]
out = {}
for name, P in (("chronos", PRED["E"][vs.N_AGG:]), ("seasonal_naive_daily", naive)):
    r = fc.mase_table(P, RAW_B, cells & np.isfinite(P), scale)
    out[name] = dict(series=r["series"], cells=r["cells"], MASE_series_median=r["MASE_series_median"],
                     MASE_series_mean=r["MASE_series_mean"])
res["sanity_E_buildings_meas"] = out
res["runtime_s"] = round(time.time() - T0, 1)
name = "chronos_timing" + (f"_{a.tag}" if a.tag else "") + ".json"
(REPO / "results" / "nb4_forecast" / name).write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k != "per_variable"}, indent=1))
