"""NB4 deep models (N-HiTS, PatchTST; neuralforecast 3.0.2): inputs, windows, one fit and the 2017 prediction
(guide §8; D06, D38 item 7, D45).

Inputs (D06): the version's values, scaled by the series' own-version scale (D38 item 3); a missing input is filled
with the filled value 168 h earlier (else 24 h earlier, else 0) and flagged in a mask channel ("filled", a historical
exogenous column; N-HiTS only, because neuralforecast's PatchTST takes no exogenous columns). Targets are never
filled: neuralforecast's `available_mask` is the version's target indicator, so the training and validation losses
skip non-target cells. Future exogenous columns (N-HiTS): hour, weekday and month as sine/cosine pairs, the US
federal holiday flag, and the version's weather (z-scored on the training years; gaps interpolated) as a perfect
forecast (guide §8).

Windows: h = 1 uses windows ending at every hour (step 1); day-ahead uses 24-step outputs issued at 23:00 (step 24;
the input size is a multiple of 24 and every series starts at 00:00, so each output window is one calendar day).
The development fold fits on 2014-2016 with early stopping on the version's 2017 targets (val_size = 8,760), then
predicts every hour of 2017 from windows that use no value after their issue hour.

The numpy helpers import without neuralforecast; `make_model` and `fit_predict` import it when called.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

H = {"h1": 1, "da": 24}
STEP = {"h1": 1, "da": 24}
NF_VERSION = "3.0.2"
CAL_COLS = ["hour_sin", "hour_cos", "wd_sin", "wd_cos", "month_sin", "month_cos", "holiday"]

# One configuration per model for the timing check (D45): the library's defaults inside D38's restricted space
# (input size 336, learning rate 1e-3) and the largest windows batch of the Auto space (1,024; conservative).
# N-HiTS: scaler "identity". neuralforecast scales every exogenous column per window with the model's scaler, and
# binary or slow columns (holiday, filled, month) have an IQR or s.d. near 0 inside a window, so "robust" and
# "standard" blow them up (local check, 2026-12-06: 2017 E^meas MASE 10.3 and 14.0 after 30 steps, against 0.91 with
# "identity"). y is already divided by its own-version scale (D38 item 3) and the weather is z-scored.
TIMING_CONFIGS = {
    "NHITS": dict(input_size=336, learning_rate=1e-3, batch_size=32, windows_batch_size=1024, scaler_type="identity",
                  n_pool_kernel_size=[2, 2, 1], n_freq_downsample=[168, 24, 1]),
    "PatchTST": dict(input_size=336, learning_rate=1e-3, batch_size=32, windows_batch_size=1024, scaler_type="identity",
                     hidden_size=128, n_heads=16, patch_len=16, stride=8, revin=True),
}

# Development-fold search (D38 item 7, D45 a, D49): neuralforecast 3.0.2's AutoNHITS / AutoPatchTST spaces with input
# size {168, 336, 504} and learning rate log-uniform [1e-4, 1e-2] (D38); max_steps fixed at 1,000 (D49); N-HiTS scaler
# fixed to "identity" (D45 a; PatchTST takes no exogenous column, so its Auto scaler choice is kept, None = identity);
# PatchTST stride 8 (library default; not in the Auto space). The Auto spaces' random_seed is replaced by our seeds.
DEV_SPACE = {
    "NHITS": dict(input_size=[168, 336, 504], learning_rate=(1e-4, 1e-2), batch_size=[32, 64, 128, 256],
                  windows_batch_size=[128, 256, 512, 1024],
                  n_pool_kernel_size=[[2, 2, 1], [1, 1, 1], [2, 2, 2], [4, 4, 4], [8, 4, 1], [16, 8, 1]],
                  n_freq_downsample=[[168, 24, 1], [24, 12, 1], [180, 60, 1], [60, 8, 1], [40, 20, 1], [1, 1, 1]]),
    "PatchTST": dict(input_size=[168, 336, 504], learning_rate=(1e-4, 1e-2), batch_size=[32, 64, 128, 256],
                     windows_batch_size=[128, 256, 512, 1024], hidden_size=[16, 128, 256], n_heads=[4, 16],
                     patch_len=[16, 24], scaler_type=["identity", "robust", "standard"], revin=[False, True]),
}


def dev_configs(model: str, n: int = 20, seed: int = 38) -> list[dict]:
    """D49 / D50: configuration 0 = TIMING_CONFIGS[model] (the timing check's); 1..n-1 drawn once from DEV_SPACE with
    NumPy default_rng(seed), the same draw order every time. The same list for every variable, level, horizon and
    version (as LightGBM's, D38 item 7)."""
    rng = np.random.default_rng(seed)
    s = DEV_SPACE[model]

    def pick(key):
        v = s[key]
        return v[int(rng.integers(len(v)))]

    out = [dict(TIMING_CONFIGS[model])]
    for _ in range(n - 1):
        c = dict(input_size=int(pick("input_size")),
                 learning_rate=float(np.exp(rng.uniform(*np.log(s["learning_rate"])))),
                 batch_size=int(pick("batch_size")), windows_batch_size=int(pick("windows_batch_size")))
        if model == "NHITS":
            c.update(scaler_type="identity", n_pool_kernel_size=list(pick("n_pool_kernel_size")),
                     n_freq_downsample=list(pick("n_freq_downsample")))
        else:
            c.update(hidden_size=int(pick("hidden_size")), n_heads=int(pick("n_heads")),
                     patch_len=int(pick("patch_len")), stride=8, scaler_type=str(pick("scaler_type")),
                     revin=bool(pick("revin")))
        out.append(c)
    return out


def snaive_fill(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inputs only (D06). x: (n, T) with NaN where missing -> (filled, was_missing). A missing cell takes the filled
    value 168 h earlier, else 24 h earlier (first week), else 0 (first day)."""
    out = np.array(x, np.float64, copy=True)
    miss = ~np.isfinite(out)
    for t in np.flatnonzero(miss.any(0)):
        m = miss[:, t]
        out[m, t] = out[m, t - 168] if t >= 168 else (out[m, t - 24] if t >= 24 else 0.0)
    return out, miss


def calendar_features(ds: pd.DatetimeIndex, holiday: np.ndarray) -> pd.DataFrame:
    """(T, 7): sine/cosine of hour, weekday and month, and the holiday flag."""
    hr, wd, mo = ds.hour.values, ds.dayofweek.values, ds.month.values - 1
    two_pi = 2 * np.pi
    return pd.DataFrame({"hour_sin": np.sin(two_pi * hr / 24), "hour_cos": np.cos(two_pi * hr / 24),
                         "wd_sin": np.sin(two_pi * wd / 7), "wd_cos": np.cos(two_pi * wd / 7),
                         "month_sin": np.sin(two_pi * mo / 12), "month_cos": np.cos(two_pi * mo / 12),
                         "holiday": np.asarray(holiday, float)})


def weather_features(w: np.ndarray, train: np.ndarray, names: list[str]) -> pd.DataFrame:
    """(T, k): weather with gaps linearly interpolated (ends: nearest value), z-scored on the training hours; a column
    with no value becomes 0."""
    d = pd.DataFrame(np.asarray(w, float), columns=[f"w_{c}".replace(" ", "_") for c in names]).interpolate(limit_direction="both")
    a = d.to_numpy()
    mu = np.nanmean(np.where(np.asarray(train, bool)[:, None], a, np.nan), axis=0)
    sd = np.nanstd(np.where(np.asarray(train, bool)[:, None], a, np.nan), axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    z = np.nan_to_num((a - np.nan_to_num(mu)) / sd, nan=0.0)
    return pd.DataFrame(z, columns=d.columns)


def long_frame(names: list[str], ds: pd.DatetimeIndex, y_in: np.ndarray, avail: np.ndarray,
               futr: pd.DataFrame | None, filled: np.ndarray | None) -> pd.DataFrame:
    """Long data frame for neuralforecast: unique_id, ds, y, available_mask, futr columns, 'filled'."""
    n, T = y_in.shape
    assert list(names) == sorted(names), "series names must be sorted (neuralforecast sorts by unique_id)"
    assert len(ds) == T and np.isfinite(y_in).all()
    df = pd.DataFrame({"unique_id": np.repeat(np.asarray(names), T), "ds": np.tile(ds.values, n),
                       "y": y_in.ravel().astype(np.float32), "available_mask": avail.ravel().astype(np.float32)})
    if futr is not None:
        for c in futr.columns:
            df[c] = np.tile(futr[c].to_numpy(np.float32), n)
    if filled is not None:
        df["filled"] = filled.ravel().astype(np.float32)
    return df


class _Windows:
    """Stands in for neuralforecast's flattened window tensor [Ws * n_series, L + h, C, 1] (series-major order) and
    builds only the windows it is indexed with. view: temporal.unfold(-1, L + h, step), [n_series, C, Ws, L + h] (no
    copy); keep: flat indices of the windows neuralforecast keeps for training, or None (all windows)."""

    def __init__(self, view, keep):
        self.view, self.keep, self.ws = view, keep, view.shape[2]
        n = view.shape[0] * view.shape[2] if keep is None else int(keep.numel())
        self.shape = (n, view.shape[3], view.shape[1], 1)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        import torch
        i = torch.as_tensor(np.asarray(idx, dtype=np.int64), device=self.view.device)
        if self.keep is not None:
            i = self.keep[i]
        return self.view[i // self.ws, :, i % self.ws, :].permute(0, 2, 1).contiguous().unsqueeze(-1)


# Adapted from neuralforecast 3.0.2, BaseModel._create_windows (Copyright 2024 Nixtla; Apache License 2.0, text in
# LICENSES/Apache-2.0.txt). Modified: returns lazy windows instead of the tensor of every window; see the
# docstring and THIRD_PARTY_NOTICES.md.
def _create_windows_lowmem(self, batch, step):
    """neuralforecast 3.0.2 `BaseModel._create_windows` for univariate models without static columns, with the same
    cut-offs, padding and training-window filter, but it returns a `_Windows` instead of the flattened tensor of every
    window. neuralforecast then draws the same `windows_batch_size` indices and gets the same values, so fits and
    predictions are unchanged; the memory of a step no longer grows with the series length. The library builds every
    window of a batch of series first: on Colab's T4 (14.6 GiB) the N-HiTS h = 1 fit asked for 17.7 GiB (32 series,
    25,968 windows of 337 hours, 17 columns; 2026-12-07)."""
    import torch
    import torch.nn.functional as F
    assert not self.MULTIVARIATE and batch.get("static", None) is None
    window_size = self.input_size + self.h
    temporal_cols, temporal = batch["temporal_cols"], batch["temporal"]
    if step == "train":
        assert self.windows_batch_size is not None
        if self.val_size + self.test_size > 0:
            temporal = temporal[:, :, :-self.val_size - self.test_size]
        temporal = self.padder_train(temporal)
        if temporal.shape[-1] < window_size:
            raise Exception("Time series is too short for training, consider setting a smaller input size or set "
                            "start_padding_enabled=True")
        view = temporal.unfold(dimension=-1, size=window_size, step=self.step_size)
        # the library keeps a window when the available mask sums to > 0 over its input part and over its output part;
        # the mask is >= 0, so that is "holds a cell > 0", counted here with a cumulative sum
        avail = temporal[:, temporal_cols.get_loc("available_mask")] > 0
        cs = F.pad(avail.long().cumsum(-1), (1, 0))
        start = torch.arange(view.shape[2], device=temporal.device) * self.step_size
        keep = (cs[:, start + self.input_size] - cs[:, start]) > 0
        if self.h > 0:
            keep &= (cs[:, start + window_size] - cs[:, start + self.input_size]) > 0
        keep = torch.nonzero(keep.flatten()).squeeze(1)
        if keep.numel() == 0:
            raise Exception("No windows available for training")
        return _Windows(view, keep), None, batch.get("static_cols", None)
    if step == "predict":
        initial_input = temporal.shape[-1] - self.test_size
        if initial_input <= self.input_size:
            temporal = F.pad(temporal, pad=(self.input_size - initial_input, 0), mode="constant", value=0.0)
        predict_step_size = self.predict_step_size
        temporal = temporal[:, :, -self.input_size - self.test_size:]
    elif step == "val":
        predict_step_size = self.step_size
        cutoff = -self.input_size - self.val_size - self.test_size
        temporal = temporal[:, :, cutoff:-self.test_size] if self.test_size > 0 else temporal[:, :, cutoff:]
        if temporal.shape[-1] < window_size:
            initial_input = temporal.shape[-1] - self.val_size
            temporal = F.pad(temporal, pad=(self.input_size - initial_input, 0), mode="constant", value=0.0)
    else:
        raise ValueError(f"Unknown step {step}")
    if step == "predict" and self.test_size == 0 and len(self.futr_exog_list) == 0:
        temporal = F.pad(temporal, pad=(0, self.h), mode="constant", value=0.0)
    view = temporal.unfold(dimension=-1, size=window_size, step=predict_step_size)
    return _Windows(view, None), None, batch.get("static_cols", None)


def _lowmem(base):
    """The model class with `_create_windows_lowmem` (same name, so neuralforecast labels it as before)."""
    return type(base.__name__, (base,), {"_create_windows": _create_windows_lowmem})


def best_weights_callback():
    """D50: a Lightning callback that keeps a copy of the weights at the validation check with the lowest validation
    loss (strictly lower: the earliest such check; Lightning's sanity check before training is skipped) and loads them
    when training ends, so the 2017 prediction uses the best checkpoint, as LightGBM predicts with its best round.
    neuralforecast's own early stopping keeps the last weights (D45 d)."""
    from pytorch_lightning.callbacks import Callback

    class BestWeights(Callback):
        def __init__(self):
            self.best_loss, self.best_step, self.state, self.restored_step = float("inf"), None, None, None

        def on_validation_end(self, trainer, pl_module):
            if trainer.sanity_checking or not getattr(pl_module, "valid_trajectories", None):
                return
            step, loss = pl_module.valid_trajectories[-1]
            if np.isfinite(loss) and loss < self.best_loss:
                self.best_loss, self.best_step = float(loss), int(step)
                self.state = {k: v.detach().to("cpu", copy=True) for k, v in pl_module.state_dict().items()}

        def on_train_end(self, trainer, pl_module):
            if self.state is not None:
                pl_module.load_state_dict(self.state)
                self.restored_step = self.best_step
            self.state = None                                   # free the copy

    return BestWeights()


def make_model(model: str, horizon: str, cfg: dict, seed: int, futr_cols: list[str], hist_cols: list[str],
               max_steps: int, val_check_steps: int, patience: int, accelerator: str, lowmem: bool = True,
               keep_best: bool = False):
    """lowmem=False: the library's own window code (only for the equivalence test, tests/test_deep_lowmem.py).
    keep_best=True: restore the weights of the best validation check before predicting (D50)."""
    import neuralforecast
    from neuralforecast.losses.pytorch import MAE
    from neuralforecast.models import NHITS, PatchTST
    assert neuralforecast.__version__ == NF_VERSION, neuralforecast.__version__   # _create_windows_lowmem copies 3.0.2
    if lowmem:
        NHITS, PatchTST = _lowmem(NHITS), _lowmem(PatchTST)
    common = dict(h=H[horizon], input_size=cfg["input_size"], learning_rate=cfg["learning_rate"],
                  max_steps=max_steps, val_check_steps=val_check_steps, early_stop_patience_steps=patience,
                  batch_size=cfg["batch_size"], windows_batch_size=cfg["windows_batch_size"],
                  inference_windows_batch_size=cfg.get("inference_windows_batch_size", 8192),
                  step_size=STEP[horizon], scaler_type=cfg["scaler_type"], random_seed=seed, loss=MAE(),
                  valid_loss=MAE(), enable_progress_bar=False, enable_model_summary=False, logger=False,
                  enable_checkpointing=False, accelerator=accelerator, devices=1)
    if keep_best:
        common["callbacks"] = [best_weights_callback()]
    if model == "NHITS":
        return NHITS(**common, futr_exog_list=futr_cols, hist_exog_list=hist_cols,
                     n_pool_kernel_size=cfg["n_pool_kernel_size"], n_freq_downsample=cfg["n_freq_downsample"])
    if model == "PatchTST":                    # neuralforecast's PatchTST takes no exogenous columns
        return PatchTST(**common, hidden_size=cfg["hidden_size"], n_heads=cfg["n_heads"], patch_len=cfg["patch_len"],
                        stride=cfg["stride"], revin=cfg["revin"])
    raise ValueError(model)


def fit_predict(model_obj, df: pd.DataFrame, names: list[str], val_size: int, pred_hours: int) -> dict:
    """Fit with early stopping on the last val_size hours, then predict the last pred_hours hours (every window step
    of the model). Returns pred (n, pred_hours) in the frame's y units, times and trajectories."""
    from neuralforecast import NeuralForecast
    nf = NeuralForecast(models=[model_obj], freq="h")
    t0 = time.perf_counter()
    nf.fit(df=df, val_size=val_size)
    t_fit = time.perf_counter() - t0
    m = nf.models[0]
    uids = [str(u) for u in np.asarray(nf.uids)]
    assert uids == list(names), "series order differs from neuralforecast's"
    m.set_test_size(pred_hours)
    t0 = time.perf_counter()
    raw = m.predict(nf.dataset, step_size=m.step_size)
    t_pred = time.perf_counter() - t0
    n = len(names)
    assert pred_hours % m.h == 0 and raw.shape[0] == n * pred_hours, (raw.shape, n, pred_hours)
    pred = raw[:, 0].reshape(n, pred_hours)
    tr = [(int(s), float(v)) for s, v in getattr(m, "train_trajectories", [])]
    va = [(int(s), float(v)) for s, v in getattr(m, "valid_trajectories", [])]
    cb = [c for c in m.trainer_kwargs.get("callbacks", []) if type(c).__name__ == "BestWeights"]
    return dict(pred=pred, fit_s=t_fit, predict_s=t_pred, steps=tr[-1][0] if tr else None, train_traj=tr,
                valid_traj=va, best_restored_step=cb[0].restored_step if cb else None,
                best_restored_loss=cb[0].best_loss if cb and cb[0].restored_step is not None else None)


def weather_params(w: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """D59: the z-score parameters `weather_features` uses (per column, after the same interpolation: mean and s.d. on
    the training hours; an s.d. that is 0 or not finite becomes 1), saved with a test-fold model so its input pipeline
    can be applied to other inputs later (swapped-input predictions, D56)."""
    a = pd.DataFrame(np.asarray(w, float)).interpolate(limit_direction="both").to_numpy()
    mu = np.nanmean(np.where(np.asarray(train, bool)[:, None], a, np.nan), axis=0)
    sd = np.nanstd(np.where(np.asarray(train, bool)[:, None], a, np.nan), axis=0)
    return mu, np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)


def weather_apply(w: np.ndarray, mu: np.ndarray, sd: np.ndarray, names: list[str]) -> pd.DataFrame:
    """D59: `weather_features` with given z-score parameters (from `weather_params`); weather_apply(w, *weather_params(w,
    train), names) equals weather_features(w, train, names)."""
    d = pd.DataFrame(np.asarray(w, float), columns=[f"w_{c}".replace(" ", "_") for c in names]).interpolate(limit_direction="both")
    z = np.nan_to_num((d.to_numpy() - np.nan_to_num(mu)) / sd, nan=0.0)
    return pd.DataFrame(z, columns=d.columns)


def predict_frame(model_obj, df_all: pd.DataFrame, names: list[str], pred_hours: int) -> tuple[np.ndarray, float]:
    """D59: predict the last pred_hours hours of df_all (every window step of the model) with the model's current
    weights, from windows that use no value after their issue hour (as `fit_predict`). Works for a fitted model and for
    a fresh model with loaded weights (swapped-input predictions, D56). Returns (pred (n, pred_hours) in y units,
    seconds)."""
    from neuralforecast.tsdataset import TimeSeriesDataset
    t0 = time.perf_counter()
    dset, uids, _, _ = TimeSeriesDataset.from_df(df=df_all, static_df=None, id_col="unique_id", time_col="ds",
                                                 target_col="y")
    assert [str(u) for u in np.asarray(uids)] == list(names), "series order differs from neuralforecast's"
    model_obj.set_test_size(pred_hours)
    raw = model_obj.predict(dset, step_size=model_obj.step_size)
    n = len(names)
    assert pred_hours % model_obj.h == 0 and raw.shape[0] == n * pred_hours, (raw.shape, n, pred_hours)
    return raw[:, 0].reshape(n, pred_hours), time.perf_counter() - t0


def fit_predict_fold(model_obj, df_fit: pd.DataFrame, df_all: pd.DataFrame, names: list[str], val_size: int,
                     pred_hours: int) -> dict:
    """D59, test folds: fit on df_fit only, which ends at the fold's last training hour, then predict the test hours =
    the last pred_hours hours of df_all (df_fit's hours followed by the test hours, the same columns). D59 as amended:
    val_size = 0 (no validation; the training windows cover every training hour) and a model without the best-check
    callback, so the final weights predict. With val_size > 0 neuralforecast would keep the last val_size hours out of
    the training windows and validate on them. No test-year value reaches the fit; test-year values enter the
    prediction only as inputs before each window's issue hour. Returns as `fit_predict`, plus the fitted model."""
    from neuralforecast import NeuralForecast
    assert len(df_all) - len(df_fit) == len(names) * pred_hours and df_fit["ds"].max() < df_all["ds"].max()
    nf = NeuralForecast(models=[model_obj], freq="h")
    t0 = time.perf_counter()
    nf.fit(df=df_fit, val_size=val_size)
    t_fit = time.perf_counter() - t0
    m = nf.models[0]
    assert [str(u) for u in np.asarray(nf.uids)] == list(names), "series order differs from neuralforecast's"
    pred, t_pred = predict_frame(m, df_all, names, pred_hours)
    tr = [(int(s), float(v)) for s, v in getattr(m, "train_trajectories", [])]
    va = [(int(s), float(v)) for s, v in getattr(m, "valid_trajectories", [])]
    cb = [c for c in m.trainer_kwargs.get("callbacks", []) if type(c).__name__ == "BestWeights"]
    return dict(pred=pred, fit_s=t_fit, predict_s=t_pred, steps=tr[-1][0] if tr else None, train_traj=tr,
                valid_traj=va, best_restored_step=cb[0].restored_step if cb else None,
                best_restored_loss=cb[0].best_loss if cb and cb[0].restored_step is not None else None, model=m)


def budget_stats(valid_traj: list, window: int = 100) -> dict:
    """D49 item 3: per fit, from the validation trajectory [(step, loss), ...]: the step with the lowest loss, the
    slope of the loss over the last `window` steps (loss per step, from the check `window` steps before the last), and
    `improving` = slope < 0 (the loss still fell over the last window). Without two checks `window` apart: NaN, None.
    An entry at step 0 is Lightning's sanity check before training and is skipped."""
    valid_traj = [(s, v) for s, v in valid_traj if s > 0]
    if not valid_traj:
        return dict(best_step=None, best_loss=np.nan, last_step=None, slope_last=np.nan, improving=None)
    steps = np.array([s for s, _ in valid_traj], float)
    loss = np.array([v for _, v in valid_traj], float)
    i = int(np.nanargmin(loss))
    j = np.flatnonzero(steps == steps[-1] - window)
    slope = float((loss[-1] - loss[j[-1]]) / window) if len(j) else np.nan
    return dict(best_step=int(steps[i]), best_loss=float(loss[i]), last_step=int(steps[-1]), slope_last=slope,
                improving=bool(slope < 0) if np.isfinite(slope) else None)


def mase(pred: np.ndarray, truth: np.ndarray, cells: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Per series: mean |pred - truth| / scale over the cells (NaN without a cell or a scale)."""
    ok = cells & np.isfinite(truth) & np.isfinite(pred) & np.isfinite(scale)[:, None]
    e = np.where(ok, np.abs(np.nan_to_num(pred) - np.nan_to_num(truth)), 0.0)
    n = ok.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, e.sum(1) / np.maximum(n, 1) / scale, np.nan)



def clean_colab_notebook(text: str) -> str:
    """Executed Colab notebook -> the same notebook without Colab's per-cell metadata (executionInfo with the account's
    display name and user id, outputId, colab); outputs kept (no personal data). Asserts that no such field is left."""
    import json
    nb = json.loads(text)
    for c in nb["cells"]:
        for k in ("executionInfo", "outputId", "colab"):
            c.get("metadata", {}).pop(k, None)
    out = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    assert not any(f in out for f in ("displayName", "userId", "user_tz", "@gmail")), "personal metadata left"
    return out
