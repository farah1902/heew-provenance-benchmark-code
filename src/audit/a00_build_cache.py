"""Read every CSV once (cleaned + raw), never writing to the data folders.

Outputs
  cache/{set}_{var}.npy        (152, 78888) float64 per energy variable (NaN = empty cell)
  cache/{set}_weather.pkl      weather frame (numeric columns + raw string columns)
  cache/files_{set}.csv        one row per file: size, rows, cols, header, dtypes
  cache/columns_{set}.csv      one row per file x column: dtype and value-coding counts
  cache/time_{set}.csv         one row per file: time-index checks
  cache/zip_listing.csv        figshare zip listing (name, size, date)
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # needed under python -P
import hashlib
import sys
import time
import zipfile

import numpy as np
import pandas as pd

from common import (CACHE, DATA, ENTITIES, EVARS, GRID, NT, ROOT, SETS, WEATHER_FILE,
                    WVARS)

t0 = time.time()


def col_counts(s: pd.Series, num: pd.Series) -> dict:
    nonnum = num.isna() & (s != "")
    ex = s[nonnum].unique()[:5].tolist()
    return dict(
        n_empty=int((s == "").sum()),
        n_nonnumeric=int(nonnum.sum()),
        nonnumeric_examples=";".join(map(str, ex)),
        n_nan=int(num.isna().sum()),
        n_minus1=int((num == -1).sum()),
        n_str_minus1_int=int((s == "-1").sum()),
        n_str_minus1_float=int((s == "-1.0").sum()),
        n_minus0p01=int((num == -0.01).sum()),
        n_zero=int((num == 0).sum()),
        n_neg_other=int(((num < 0) & (num != -1)).sum()),
        n_pos=int((num > 0).sum()),
        min=float(num.min()) if num.notna().any() else np.nan,
        max=float(num.max()) if num.notna().any() else np.nan,
    )


def time_checks(df: pd.DataFrame, wdcol: str) -> tuple[dict, pd.DatetimeIndex]:
    y, m, d, h = (pd.to_numeric(df[c], errors="coerce") for c in ["Year", "Month", "Day", "Hour"])
    tsx = pd.to_datetime(dict(year=y, month=m, day=d, hour=h), errors="coerce")
    tsx = pd.DatetimeIndex(tsx)
    wd = pd.to_numeric(df[wdcol], errors="coerce").values
    ok = tsx.notna()
    dup = int(tsx[ok].duplicated().sum())
    s_ts = set(tsx[ok])
    missing = GRID.difference(tsx[ok])
    extra = tsx[ok].difference(GRID)
    out = dict(
        first=str(tsx[ok].min()), last=str(tsx[ok].max()), n_rows=len(df),
        n_unparseable_ts=int((~ok).sum()), n_duplicate_ts=dup,
        n_missing_vs_grid=len(missing), n_extra_vs_grid=len(extra),
        missing_examples=";".join(str(t) for t in missing[:10]),
        identical_to_grid=bool(len(tsx) == NT and (tsx == GRID).all()),
        hour_min=int(h.min()), hour_max=int(h.max()),
        weekday_values=";".join(str(v) for v in sorted(pd.unique(wd))),
        wd_mismatch_mon0=int((wd != tsx.dayofweek.values).sum()),
        wd_mismatch_sun0=int((wd != ((tsx.dayofweek.values + 1) % 7)).sum()),
        wd_mismatch_mon1=int((wd != (tsx.dayofweek.values + 1)).sum()),
        sorted_ascending=bool(tsx[ok].is_monotonic_increasing),
    )
    return out, tsx


def main():
    # zip listing = the figshare file list as downloaded
    zpath = ROOT / "HEEW-20250912.zip"
    if zpath.exists():
        h = hashlib.sha256()
        with open(zpath, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        with zipfile.ZipFile(zpath) as z:
            rows = [dict(name=i.filename, size=i.file_size,
                         date="%04d-%02d-%02d %02d:%02d" % i.date_time[:5]) for i in z.infolist()]
        zl = pd.DataFrame(rows)
        zl.attrs["sha256"] = h.hexdigest()
        zl.to_csv(CACHE / "zip_listing.csv", index=False)
        (CACHE / "zip_sha256.txt").write_text(h.hexdigest() + f"  {zpath.name}  {zpath.stat().st_size}\n")

    for kind, folder in SETS.items():
        present = sorted(p.name for p in folder.glob("*"))
        pd.Series(present, name="file").to_csv(CACHE / f"present_{kind}.csv", index=False)
        arrays = {k: np.full((len(ENTITIES), NT), np.nan) for k in EVARS}
        frows, crows, trows = [], [], []
        for i, ent in enumerate(ENTITIES + ["__weather__"]):
            fname = WEATHER_FILE if ent == "__weather__" else f"{ent}_energy.csv"
            path = folder / fname
            if not path.exists():
                frows.append(dict(file=fname, exists=False))
                continue
            s_df = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
            d_df = pd.read_csv(path)            # pandas default inference -> dtypes
            frows.append(dict(
                file=fname, exists=True, size_bytes=path.stat().st_size,
                n_rows=len(s_df), n_cols=s_df.shape[1], header="|".join(s_df.columns),
                dtypes="|".join(f"{c}:{t}" for c, t in d_df.dtypes.items()),
            ))
            num_df = s_df.apply(lambda c: pd.to_numeric(c.replace("", np.nan), errors="coerce"))
            for c in s_df.columns:
                r = dict(file=fname, column=c, dtype=str(d_df[c].dtype))
                r.update(col_counts(s_df[c], num_df[c]))
                crows.append(r)
            wdcol = "DOW" if "DOW" in s_df.columns else "Weekday"
            tc, tsx = time_checks(s_df, wdcol)
            tc["file"] = fname
            trows.append(tc)
            if ent == "__weather__":
                w = num_df[[c for c in s_df.columns if c not in ("Wind", "Condition")]].copy()
                for c in ("Wind", "Condition"):
                    if c in s_df.columns:
                        w[c] = s_df[c].replace("", np.nan)
                w.index = tsx
                w.to_pickle(CACHE / f"{kind}_weather.pkl")
                continue
            if not tc["identical_to_grid"]:
                print(f"WARNING {kind}/{fname}: time index differs from grid; aligning by timestamp")
                np.save(CACHE / f"time_{kind}_{ent}.npy", tsx.values)
                al = num_df.set_index(tsx)
                al = al[~al.index.duplicated()].reindex(GRID)
            else:
                al = num_df
            for k, col in EVARS.items():
                if col in al.columns:
                    arrays[k][i] = al[col].values
            if i % 25 == 0:
                print(f"{kind} {i:3d} {fname}  {time.time() - t0:6.1f}s", flush=True)
        for k, a in arrays.items():
            np.save(CACHE / f"{kind}_{k}.npy", a)
        pd.DataFrame(frows).to_csv(CACHE / f"files_{kind}.csv", index=False)
        pd.DataFrame(crows).to_csv(CACHE / f"columns_{kind}.csv", index=False)
        pd.DataFrame(trows).to_csv(CACHE / f"time_{kind}.csv", index=False)
        print(f"done {kind} {time.time() - t0:.1f}s", flush=True)
    (CACHE / "runtime_a00.txt").write_text(f"{time.time() - t0:.1f}\n")


if __name__ == "__main__":
    sys.exit(main())
