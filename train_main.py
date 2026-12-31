import argparse
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm

from pr_VIT_dustmeteo import PRAfricaDustRouteMeteoNet


# =========================================================
# 1) CONFIG LOADER
# =========================================================//
def derive_steps(cfg):
    """Time steps derived from the *_days keys. Call again after any override of t_step_hours / t_in_days / t_dust_days / dust_offset_days."""
    steps_per_day        = 24 // cfg["t_step_hours"]
    cfg["t_in"]          = cfg["t_in_days"]  * steps_per_day
    cfg["t_dust"]        = cfg["t_dust_days"] * steps_per_day
    cfg["dust_offset"]   = int(round(float(cfg.get("dust_offset_days", 0)) * steps_per_day))   # shift of the dust window start vs the route window start (negative = earlier)
    cfg["steps_per_day"] = steps_per_day


def load_config(path="config.yaml"):
    with open(path) as f:
        cfg = yaml.safe_load(f)

    derive_steps(cfg)

    # Added to the std in the z-score (x - mean) / (std + norm_eps). It must be far below the smallest std:
    # PV's is ~2.5e-7, so the old 1e-6 shrank the PV inputs to 20-40%. Checkpoints trained before this key
    # existed used 1e-6 and keep it (see dust_class_task.sync_cfg_from_ckpt).
    cfg["norm_eps"] = float(cfg.get("norm_eps", 1e-12))

    # Coerce types
    cfg["route_patch_size"] = tuple(cfg["route_patch_size"])
    cfg["area_route"]       = list(cfg["area_route"])
    cfg["area_africa"]      = list(cfg["area_africa"])

    # Support both old single data_dir and new split era5_dir/cams_dir
    if "data_dir" in cfg and "era5_dir" not in cfg:
        cfg["era5_dir"] = cfg["data_dir"]
        cfg["cams_dir"] = cfg["data_dir"]

    # ── AERONET stations ────────────────────────────────────────────────
    # New schema: cfg["stations"] is a list of
    #   {name, role: "primary"|"auxiliary", format: "tot_lev20"|"daily_lev20",
    #    path, target_col, lat, lon, elev}
    # Exactly one station must have role == "primary" — that's the only
    # head ever used at inference/eval; "auxiliary" stations only enrich
    # the shared backbone during training (see PRAfricaDustRouteMeteoNet
    # docstring). Falls back to a single-primary-station list built from
    # the old aeronet_path/target_col keys if "stations" isn't present, so
    # older configs keep working unchanged.
    if "stations" not in cfg:
        cfg["stations"] = [{
            "name": "Cape_San_Juan",
            "role": "primary",
            "format": "tot_lev20",
            "path": cfg["aeronet_path"],
            "target_col": cfg.get("target_col", "AOD_500nm-AOD"),
            "lat": 18.3845, "lon": -65.6199, "elev": 15.0,
        }]
    primary = [s for s in cfg["stations"] if s.get("role", "primary") == "primary"]
    if len(primary) != 1:
        raise ValueError(f"Expected exactly one primary station, found {len(primary)}: "
                          f"{[s['name'] for s in primary]}")
    cfg["inference_station"] = primary[0]["name"]

    # Derive output dir from run_name
    if "run_name" in cfg:
        cfg["checkpoint_dir"] = f"outputs/{cfg['run_name']}"

    return cfg


# =========================================================
# 2) FILE OPENERS
# =========================================================
def open_nc_or_zipped_nc(path, engine="netcdf4", chunks=None):
    with open(path, "rb") as f:
        sig = f.read(4)
    is_zip = sig == b"PK\x03\x04"

    if not is_zip:
        ds = xr.open_dataset(path, engine=engine, chunks=chunks)
        if "valid_time" in ds.coords and "time" not in ds.coords:
            ds = ds.rename({"valid_time": "time"})
        return ds.sortby("time") if "time" in ds.coords else ds

    extract_dir = str(path) + "_unzipped"
    os.makedirs(extract_dir, exist_ok=True)
    # Several jobs (e.g. cross-validation folds started together) share these extracted files. Never rewrite a file
    # in place: extract only when it is missing or its size differs from the zip entry (truncated by an earlier
    # crash/race), and do it via a private temp file + atomic rename so a reader never sees a half-written .nc.
    import shutil
    nc_paths = []
    with zipfile.ZipFile(path, "r") as zf:
        for info in zf.infolist():
            if not info.filename.endswith(".nc"):
                continue
            dest = os.path.join(extract_dir, info.filename)
            if not (os.path.exists(dest) and os.path.getsize(dest) == info.file_size):
                tmp = f"{dest}.tmp{os.getpid()}"
                with zf.open(info) as src, open(tmp, "wb") as out:
                    shutil.copyfileobj(src, out)
                os.replace(tmp, dest)
            nc_paths.append(dest)
    dss = []
    for p in nc_paths:
        ds = xr.open_dataset(p, engine=engine, chunks=chunks)
        if "valid_time" in ds.coords and "time" not in ds.coords:
            ds = ds.rename({"valid_time": "time"})
        if "time" in ds.coords and not ds.indexes["time"].is_unique:
            # a stream inside the zip repeats time stamps (e.g. overlapping/ERA5T data) -> xr.merge cannot align
            print(f"[loader] {Path(path).name}: {os.path.basename(p)} has {int(ds.time.size - ds.indexes['time'].nunique())} "
                  f"duplicate time stamps; keeping the first of each")
            _, keep = np.unique(ds.time.values, return_index=True)
            ds = ds.isel(time=np.sort(keep))
        dss.append(ds)
    ds_merged = xr.merge(dss, compat="override", join="inner")
    return ds_merged.sortby("time") if "time" in ds_merged.coords else ds_merged


# =========================================================
# 3) MULTI-FILE LOADER
# =========================================================
def load_all_files(data_dir, pattern, chunks=None):
    files = sorted(Path(data_dir).glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching '{pattern}' in {data_dir}")
    print(f"[loader] {len(files)} file(s) for '{pattern}':")
    for f in files:
        print(f"         {f.name}")
    datasets = []
    for f in files:
        try:
            datasets.append(open_nc_or_zipped_nc(f, chunks=chunks))
        except Exception as e:
            raise RuntimeError(f"[loader] failed to open {f}: {e}") from e
    # Guard: concat does an OUTER join on lat/lon, so one file on a different grid silently doubles the
    # grid with NaN rows (this happened with cams_eac4_aod550_test.nc). Refuse instead.
    ref = datasets[0]
    for f, d in zip(files[1:], datasets[1:]):
        for c in ("latitude", "longitude", "lat", "lon"):
            if c in ref.coords and (c not in d.coords or d[c].shape != ref[c].shape
                                    or not np.allclose(d[c].values, ref[c].values)):
                raise ValueError(f"[loader] {f.name} has a different '{c}' grid than {files[0].name}; "
                                 f"move it out of {data_dir} or tighten the file pattern.")
    ds = xr.concat(datasets, dim="time").sortby("time")
    _, unique_idx = np.unique(ds.time.values, return_index=True)
    ds = ds.isel(time=unique_idx)
    print(f"[loader] {len(ds.time)} steps  "
          f"({pd.Timestamp(ds.time.values[0]).date()} → {pd.Timestamp(ds.time.values[-1]).date()})")
    return ds


# =========================================================
# 4) GEOGRAPHIC HELPERS
# =========================================================
def convert_lon_if_needed(ds, west, east):
    lon_name = "longitude" if "longitude" in ds.coords else "lon"
    lons = ds[lon_name].values
    if np.nanmin(lons) >= 0 and west < 0:
        west, east = west % 360, east % 360
    return west, east


def crop_area(ds, area):
    north, west, south, east = area
    lat_name = "longitude" if "longitude" in ds.coords else "lat"
    lon_name = "longitude" if "longitude" in ds.coords else "lon"
    lat_name = "latitude"  if "latitude"  in ds.coords else "lat"
    lon_name = "longitude" if "longitude" in ds.coords else "lon"
    west, east = convert_lon_if_needed(ds, west, east)
    ds = ds.sortby(lat_name).sortby(lon_name)
    return ds.sel({lat_name: slice(south, north), lon_name: slice(west, east)})


# =========================================================
# 5) CHANNEL ARRAY BUILDERS
# =========================================================
def build_pl_all_levels(ds_pl):
    arrays, channel_names = [], []
    for var in ["u", "v", "z", "r", "t", "q", "w", "pv"]:
        if var not in ds_pl.data_vars:
            raise ValueError(f"{var} not in ds_pl")
        for lev in ds_pl["pressure_level"].values:
            da = ds_pl[var].sel(pressure_level=lev)
            if "pressure_level" in da.coords:
                da = da.reset_coords("pressure_level", drop=True)
            ch = f"{var}_{int(lev)}"
            arrays.append(da.expand_dims(channel=[ch]))
            channel_names.append(ch)
    ds_out = xr.concat(arrays, dim="channel")
    return ds_out.transpose("time", "channel", "latitude", "longitude"), channel_names


def build_route_dataset(ds_pl, ds_sl):
    ds_pl_all, pl_channels = build_pl_all_levels(ds_pl)
    sl_vars = ["tp", "cp", "lsp", "tcwv", "blh", "msl", "v10", "u10"]
    arrays_sl = []
    for var in sl_vars:
        if var not in ds_sl.data_vars:
            raise ValueError(f"{var} not in ds_sl")
        arrays_sl.append(ds_sl[var].expand_dims(channel=[var]))
    ds_sl_out = xr.concat(arrays_sl, dim="channel").transpose("time", "channel", "latitude", "longitude")
    return xr.concat([ds_pl_all, ds_sl_out], dim="channel").transpose("time", "channel", "latitude", "longitude")


def build_dust_dataset(ds_cams):
    arr1 = ds_cams["aod550"].expand_dims(channel=["total_aod550"])
    arr2 = ds_cams["duaod550"].expand_dims(channel=["dust_aod550"])
    return xr.concat([arr1, arr2], dim="channel").transpose("time", "channel", "latitude", "longitude")


# =========================================================
# 6) AERONET TARGET
# =========================================================
def load_aeronet_targets(path, target_col="AOD_500nm-AOD", agg="median"):
    """Sub-daily, all-points '.tot_lev20' export — aggregated to one value/day."""
    df = pd.read_csv(path, skiprows=6)
    df["datetime"] = pd.to_datetime(
        df["Date(dd:mm:yyyy)"] + " " + df["Time(hh:mm:ss)"],
        format="%d:%m:%Y %H:%M:%S"
    )
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df[target_col] = df[target_col].mask(df[target_col].isin([-999.0, -9999.0]))
    df = df.set_index("datetime")
    valid = df[target_col][df[target_col] > 0]
    daily = getattr(valid.resample("D"), agg)().dropna()
    return daily


def load_aeronet_targets_daily(path, target_col="AOD_500nm", agg="median"):
    """AERONET's own '*_all_years_lev20_daily.txt' export — already one row/day.

    Still grouped by calendar day (not just indexed) in case a date repeats
    (e.g. overlapping instrument deployments).
    """
    df = pd.read_csv(path, skiprows=5)
    df.columns = [c.strip() for c in df.columns]
    date_col = [c for c in df.columns if c.startswith("Date")][0]
    df["datetime"] = pd.to_datetime(df[date_col], format="%d:%m:%Y")
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df[target_col] = df[target_col].mask(df[target_col].isin([-999.0, -9999.0]))
    df = df.set_index("datetime")
    valid = df[target_col][df[target_col] > 0]
    daily = getattr(valid.resample("D"), agg)().dropna()
    return daily


_AERONET_PARSERS = {
    "tot_lev20":   load_aeronet_targets,
    "daily_lev20": load_aeronet_targets_daily,
}


def load_station_targets(station_cfg, default_agg="median", verbose=True):
    """Dispatches to the right parser based on station_cfg['format'], prints a summary."""
    fmt = station_cfg.get("format", "tot_lev20")
    agg = station_cfg.get("target_agg", default_agg)
    col = station_cfg.get("target_col", "AOD_500nm-AOD" if fmt == "tot_lev20" else "AOD_500nm")
    parser = _AERONET_PARSERS.get(fmt)
    if parser is None:
        raise ValueError(f"Unknown AERONET format {fmt!r} for station {station_cfg['name']!r}; "
                          f"expected one of {list(_AERONET_PARSERS)}")

    cols = station_cfg.get("target_cols")
    if cols:        # several outputs (e.g. AOD 500/870/1020): keep only days where ALL of them are valid
        daily = pd.concat({c: parser(station_cfg["path"], target_col=c, agg=agg) for c in cols}, axis=1, join="inner")
        if verbose:
            print(f"[targets:{station_cfg['name']}] {len(daily)} days with all of {list(cols)}")
            print(f"[targets:{station_cfg['name']}] mean={daily.mean().round(4).to_dict()}  "
                  f"baseline_MSE={daily.var().round(4).to_dict()}")
        return daily

    daily = parser(station_cfg["path"], target_col=col, agg=agg)
    print(f"[targets:{station_cfg['name']}] {len(daily)} valid days  "
          f"({daily.index[0].date()} → {daily.index[-1].date()})  fmt={fmt}")
    print(f"[targets:{station_cfg['name']}] {agg}={daily.mean():.4f}  std={daily.std():.4f}  "
          f"baseline_MSE={daily.var():.4f}")
    return daily


# =========================================================
# 7) NORMALIZATION STATS  (compute once, cache to JSON)
# =========================================================
def compute_norm_stats(route_da, dust_da, n_samples=200, seed=42, dust_only=False):
    """
    Estimates per-channel mean and std from n_samples random single timesteps.
    Peak RAM = one timestep at a time — never loads the full series.
    """
    rng = np.random.default_rng(seed)
    T = route_da.shape[0]
    idxs = rng.integers(0, T, size=min(n_samples, T))

    r_means, r_stds, d_means, d_stds = [], [], [], []
    for i in tqdm(idxs, desc="norm stats", unit="step"):
        xd_ = dust_da.isel(time=int(i)).values.astype(np.float32)   # [C_d, H, W]
        if not dust_only:
            xr_ = route_da.isel(time=int(i)).values.astype(np.float32)  # [C_r, H, W]
            r_means.append(xr_.mean(axis=(1, 2)))
            r_stds.append(xr_.std(axis=(1, 2)))
        d_means.append(xd_.mean(axis=(1, 2)))
        d_stds.append(xd_.std(axis=(1, 2)))

    def to_t(lst):
        if not lst:
            return None
        return torch.from_numpy(np.stack(lst).mean(axis=0).astype(np.float32)).view(1, -1, 1, 1)

    return to_t(r_means), to_t(r_stds), to_t(d_means), to_t(d_stds)


def save_norm_stats(path, route_mean, route_std, dust_mean, dust_std):
    stats = {
        "route_mean": route_mean.squeeze().tolist(),
        "route_std":  route_std.squeeze().tolist(),
        "dust_mean":  dust_mean.squeeze().tolist(),
        "dust_std":   dust_std.squeeze().tolist(),
    }
    with open(path, "w") as f:
        json.dump(stats, f)
    print(f"[norm] stats saved → {path}")


def channel_index(full_names, wanted):
    """Positions of the wanted route channels in the data; None when all channels are used in their stored order."""
    full_names, wanted = list(full_names), list(wanted)
    if wanted == full_names:
        return None
    missing = [n for n in wanted if n not in full_names]
    if missing:
        raise ValueError(f"route_channels not in the data: {missing}; available: {full_names}")
    return [full_names.index(n) for n in wanted]


def crop_dust_lat(dust_da, lat_range):
    """Keep only the dust-grid rows with lat_range[0] <= latitude <= lat_range[1] (e.g. [5, 35] = the desert, not the Gulf
    of Guinea). Returns the cropped DataArray and (first_row, end_row) for slicing the memmap, or (dust_da, None) if off."""
    if not lat_range:
        return dust_da, None
    lo, hi = sorted(float(v) for v in lat_range)
    lat = np.asarray(dust_da["latitude"].values)
    rows = np.where((lat >= lo) & (lat <= hi))[0]
    if len(rows) == 0 or np.any(np.diff(rows) != 1):
        raise ValueError(f"dust_lat_range {lat_range} selects no contiguous rows of latitudes {lat[0]}..{lat[-1]}")
    r0, r1 = int(rows[0]), int(rows[-1]) + 1
    print(f"[dust] latitude {lat[r0]:g}..{lat[r1 - 1]:g}: rows {r0}:{r1} of {len(lat)}")
    return dust_da.isel(latitude=slice(r0, r1)), (r0, r1)


def load_norm_stats(path):
    with open(path) as f:
        stats = json.load(f)
    def to_t(key):
        return torch.tensor(stats[key], dtype=torch.float32).view(1, -1, 1, 1)
    return to_t("route_mean"), to_t("route_std"), to_t("dust_mean"), to_t("dust_std")


# =========================================================
# 8) LAZY PYTORCH DATASET
# =========================================================
def load_dust_flag(station_cfg, dw, default_agg="median"):
    """
    {day: True/False} = AERONET "dust-like" day of this station: AOD500 > dw["aod_min"] AND Angstrom exponent < dw["ae_max"]
    (exponent between the wavelengths dw["ae_pair"], default 440 and 1020 nm), from the station's own AERONET file.
    Days where one of the three AODs is missing are absent (-> normal weight 1).
    """
    w1, w2 = dw.get("ae_pair", [440, 1020])
    col = (lambda w: f"AOD_{w}nm-AOD") if station_cfg.get("format", "tot_lev20") == "tot_lev20" else (lambda w: f"AOD_{w}nm")
    cfg = dict(station_cfg); cfg["target_cols"] = [col(500), col(w1), col(w2)]
    df = load_station_targets(cfg, default_agg=default_agg, verbose=False); df.columns = ["t500", "t1", "t2"]
    ae = -np.log(df.t1 / df.t2) / np.log(w1 / w2)
    flag = (df.t500 > dw["aod_min"]) & (ae < dw["ae_max"])
    return {pd.Timestamp(t).normalize(): bool(v) for t, v in flag.items()}


def apply_split_override(cfg, n_folds=None, val_fold=None, ckpt_path=None):
    """Which train/val split to use. Priority: CLI args > split.json next to the checkpoint > config."""
    import json
    if n_folds is None and val_fold is None and ckpt_path is not None:
        p = Path(ckpt_path).parent / "split.json"
        if p.exists():
            d = json.loads(p.read_text())
            n_folds, val_fold = d.get("n_folds"), d.get("val_fold")
            if d.get("val_windows"):
                cfg["val_windows"] = d["val_windows"]
            if val_fold is None and d.get("val_fold") is not None:
                val_fold = d["val_fold"]
            cfg["embargo_days"] = d.get("embargo_days", cfg.get("embargo_days", 7))
            print(f"[split] using {p}: n_folds={n_folds} val_fold={val_fold}")
    if n_folds is not None:
        cfg["n_folds"] = n_folds
    if val_fold is not None:
        cfg["val_fold"] = val_fold
    return cfg


def make_split(sample_dates, cfg):
    """
    Split the PRIMARY station's samples (sorted by date) into train / val index lists.

      default (no n_folds / val_fold): chronological — last `val_frac` is val   (the original split)
      n_folds=K, val_fold=f (0..K-1):  val = f-th contiguous 1/K block of the timeline; train = everything else
                                       EXCEPT `embargo_days` (default 7 = the input window) on each side of
                                       the val block, so no training window overlaps / abuts the val days.

    Returns (train_idx, val_idx, info). info["cutoff"] (tail mode) or info["exclude"] = (lo, hi) (fold mode)
    is what the auxiliary stations must avoid, since they share the same input fields.
    """
    n = len(sample_dates)
    k, f = cfg.get("n_folds"), cfg.get("val_fold")
    wins = cfg.get("val_windows")
    if wins and f is not None:        # explicit CALENDAR windows: val_windows: [[start, end], ...], pick by val_fold
        if not 0 <= f < len(wins):
            raise ValueError(f"val_fold={f} must be in [0, {len(wins) - 1}] for {len(wins)} val_windows")
        w0, w1 = pd.Timestamp(wins[f][0]), pd.Timestamp(wins[f][1])
        emb = pd.Timedelta(days=cfg.get("embargo_days", 7))
        val_idx = [i for i, d in enumerate(sample_dates) if w0 <= d <= w1]
        train_idx = [i for i, d in enumerate(sample_dates) if d < w0 - emb or d > w1 + emb]
        return train_idx, val_idx, {"mode": "fold", "exclude": (w0 - emb, w1 + emb),
                                    "val_range": (sample_dates[val_idx[0]], sample_dates[val_idx[-1]])}
    if not k or f is None:
        n_val = max(1, int(n * cfg["val_frac"]))
        n_tr = n - n_val
        return list(range(n_tr)), list(range(n_tr, n)), {"mode": "tail", "cutoff": sample_dates[n_tr]}
    if not 0 <= f < k:
        raise ValueError(f"val_fold={f} must be in [0, {k - 1}] for n_folds={k}")
    lo, hi = f * n // k, (f + 1) * n // k
    val_idx = list(range(lo, hi))
    emb = pd.Timedelta(days=cfg.get("embargo_days", 7))
    v0, v1 = sample_dates[lo], sample_dates[hi - 1]
    train_idx = [i for i, d in enumerate(sample_dates) if d < v0 - emb or d > v1 + emb]
    return train_idx, val_idx, {"mode": "fold", "exclude": (v0 - emb, v1 + emb), "val_range": (v0, v1)}


class TargetTransform:
    """
    What the model is trained to predict, relative to the raw daily AOD (all options default to "raw AOD"):
      kind    "none" | "log" | "sqrt"   transform applied to the AOD first (log/sqrt compress the long dust tail)
      anomaly True  -> subtract the seasonal climatology (smoothed day-of-year mean of the TRANSFORMED target,
                       fitted on training days only), i.e. the model predicts "how far from a normal <day> is today"
                False -> (kind != none) subtract the training mean only, to centre the target
    forward(dates, raw) -> training target;  inverse(dates, y) -> AOD again (so metrics are always in AOD units).
    """

    def __init__(self, kind="none", anomaly=False, mu=0.0, clim=None):
        self.kind, self.anomaly, self.mu = kind, bool(anomaly), np.asarray(mu, dtype=float)
        self.clim = None if clim is None else np.asarray(clim, dtype=float)

    @property
    def identity(self):
        return self.kind == "none" and not self.anomaly

    @staticmethod
    def _t(x, kind):
        x = np.asarray(x, dtype=float)
        return np.log(x) if kind == "log" else np.sqrt(x) if kind == "sqrt" else x

    @staticmethod
    def _inv(z, kind):
        z = np.asarray(z, dtype=float)
        return np.exp(z) if kind == "log" else np.square(np.maximum(z, 0.0)) if kind == "sqrt" else z

    @classmethod
    def fit(cls, kind, anomaly, dates, raw, smooth=21):
        z = cls._t(raw, kind)                              # [N] (one output) or [N, K] (K outputs)
        if anomaly:
            frame = pd.DataFrame(z.reshape(len(z), -1), index=pd.DatetimeIndex(dates))
            clim = frame.groupby(frame.index.dayofyear).mean().reindex(range(1, 367)).interpolate(limit_direction="both").values
            pad = smooth                                   # circular smoothing: Dec 31 and Jan 1 are neighbours
            padded = np.concatenate([clim[-pad:], clim, clim[:pad]], axis=0)
            clim = pd.DataFrame(padded).rolling(smooth, center=True, min_periods=1).mean().values[pad:-pad]
            return cls(kind, True, 0.0, clim[:, 0] if z.ndim == 1 else clim)
        return cls(kind, False, z.mean(axis=0) if kind != "none" else 0.0, None)

    def offset(self, dates):
        if self.anomaly:
            return self.clim[pd.DatetimeIndex(dates).dayofyear.values - 1]
        return self.mu

    def forward(self, dates, raw):
        return self._t(raw, self.kind) - self.offset(dates)

    def inverse(self, dates, y):
        return self._inv(np.asarray(y, dtype=float) + self.offset(dates), self.kind)

    def to_dict(self):
        return {"kind": self.kind, "anomaly": self.anomaly, "mu": self.mu.tolist(),
                "clim": None if self.clim is None else self.clim.tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(d["kind"], d["anomaly"], d.get("mu", 0.0), d.get("clim")) if d else cls()


@torch.no_grad()
def predict_aod(model, loader, device, station, dates, tf):
    """Run the model over a (non-shuffled) loader and return predictions in AOD units."""
    model.eval()
    preds = []
    for batch in loader:
        x_route, x_dust, _, doy, _ = unpack_batch(batch, model.use_doy)
        x_route, x_dust = x_route.to(device), x_dust.to(device)
        preds.append(model(x_dust, x_route, station=station, return_attn=False,
                           doy=None if doy is None else doy.to(device)).squeeze(-1).cpu().numpy())
    return tf.inverse(dates, np.concatenate(preds))


def _metrics_1d(pred, obs, dates, clim, thr=None):
    mse = float(np.mean((pred - obs) ** 2)); var = float(np.var(obs))
    out = {"rmse": mse ** 0.5, "r2": 1 - mse / (var + 1e-12), "r": float(np.corrcoef(pred, obs)[0, 1])}
    if clim is not None:
        cl = clim[pd.DatetimeIndex(dates).dayofyear.values - 1]
        out["r2_anom"] = 1 - mse / (float(np.mean((obs - cl) ** 2)) + 1e-12)
        out["r_anom"] = float(np.corrcoef(pred - cl, obs - cl)[0, 1])
    if thr is not None:
        ev, pe = obs > thr, pred > thr                   # dust EVENTS = observed AOD above the threshold
        tp, fn, fp = int((ev & pe).sum()), int((ev & ~pe).sum()), int((~ev & pe).sum())
        out.update(n_event=int(ev.sum()), pod=tp / max(tp + fn, 1), far=fp / max(tp + fp, 1),
                   f1=2 * tp / max(2 * tp + fp + fn, 1),
                   mse_hi=float(np.mean((pred[ev] - obs[ev]) ** 2)) if ev.any() else float("nan"),
                   bias_hi=float(np.mean(pred[ev] - obs[ev])) if ev.any() else float("nan"))
    return out


def aod_metrics(pred, obs, dates, clim_raw, thr):
    """Val metrics in AOD units. Output 0 is the primary one (event scores use it); with several outputs the
    result also has "per" = one metrics dict per output, and "nmse" = mean over outputs of (1 - R2)."""
    pred, obs = np.asarray(pred, float), np.asarray(obs, float)
    if pred.ndim == 1:
        return _metrics_1d(pred, obs, dates, clim_raw, thr)
    per = [_metrics_1d(pred[:, k], obs[:, k], dates, None if clim_raw is None else clim_raw[:, k],
                       thr if k == 0 else None) for k in range(pred.shape[1])]
    out = dict(per[0])
    out["per"] = per
    out["nmse"] = float(np.mean([1 - p["r2"] for p in per]))
    return out


# ---- dust yes/no task (cfg task: dust_class) ---------------------------------------------------------------------
# Labels = AERONET rule (load_dust_flag): dust = AOD500 > aod_min AND AE(440-1020) < ae_max (defaults = the tree fitted on the CSJ
# in-situ labels, aeronet_to_aerosol_type.py). The model outputs one LOGIT per day; loss = BCE. All metrics are reported PER SEASON.
CLS = {"on": False, "pos_weight": 1.0}
SEASON_OF_MONTH = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
SEASONS = ["DJF", "MAM", "JJA", "SON"]


def _auc(score, y):
    from scipy.stats import rankdata
    y = np.asarray(y, bool); n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((rankdata(score)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _avg_precision(score, y):
    y = np.asarray(y, bool)
    if y.sum() == 0:
        return float("nan")
    o = np.argsort(-np.asarray(score), kind="stable"); hit = y[o]
    prec = np.cumsum(hit) / (np.arange(len(hit)) + 1)
    return float(prec[hit].mean())


def season_class_weights(dates, labels):
    """Per-day loss weight that makes dust and no-dust count equally WITHIN each season (mean weight 1)."""
    seas = np.array([SEASON_OF_MONTH[m] for m in pd.DatetimeIndex(dates).month])
    y = np.asarray(labels, float) > 0.5
    w = np.ones(len(y))
    for s_ in SEASONS:
        m = seas == s_
        n1, n0 = int((m & y).sum()), int((m & ~y).sum())
        if n1 and n0:
            w[m & y], w[m & ~y] = m.sum() / (2 * n1), m.sum() / (2 * n0)
    return w / w.mean()


def cls_metrics(prob, y, dates, base, min_dust=15):
    """Dust yes/no scores overall and per season. base = training-period dust frequency for each val day (the seasonal
    climatology); Brier skill = 1 - Brier/Brier(base). A season is only scored with >= min_dust dust AND no-dust days."""
    prob, y = np.asarray(prob, float), np.asarray(y, float)
    base = np.clip(np.asarray(base, float), 1e-3, 1 - 1e-3)
    seas = np.array([SEASON_OF_MONTH[m] for m in pd.DatetimeIndex(dates).month])
    def one(m):
        yy, pp, bb = y[m], prob[m], base[m]
        n1 = int(yy.sum()); ok = n1 >= min_dust and (len(yy) - n1) >= min_dust
        b, b0 = float(np.mean((pp - yy) ** 2)), float(np.mean((bb - yy) ** 2))
        return {"n": int(m.sum()), "n_dust": n1, "base": float(yy.mean()) if len(yy) else float("nan"),
                "auc": _auc(pp, yy) if ok else float("nan"), "ap": _avg_precision(pp, yy) if ok else float("nan"),
                "brier": b, "brier_skill": 1 - b / (b0 + 1e-12)}
    out = {"all": one(np.ones(len(y), bool))}
    out["all"]["auc"] = _auc(prob, y); out["all"]["ap"] = _avg_precision(prob, y)
    for s_ in SEASONS:
        out[s_] = one(seas == s_) if (seas == s_).any() else None
    sc = [out[s_]["auc"] for s_ in SEASONS if out[s_] and not np.isnan(out[s_]["auc"])]
    out["auc_mean"] = float(np.mean(sc)) if sc else out["all"]["auc"]
    # within-season AUC: only dust/no-dust PAIRS from the same season are compared (pairs summed over seasons), so the seasonal
    # cycle cannot help; no minimum number of days, a season counts in proportion to its number of pairs. Chance = 0.5.
    num = den = 0.0
    for s_ in SEASONS:
        m = seas == s_; n1 = int(y[m].sum()); n0 = int(m.sum()) - n1
        if n1 and n0:
            num += _auc(prob[m], y[m]) * n1 * n0; den += n1 * n0
    out["auc_within"] = num / den if den else float("nan")
    # (AUC of JJA + AUC of all other months) / 2: summer counts as much as the rest of the year
    jja = seas == "JJA"
    out["auc_summer_split"] = float((_auc(prob[jja], y[jja]) + _auc(prob[~jja], y[~jja])) / 2)
    return out


def save_last(path, epoch, model, optimizer, scheduler, best_score):
    """Resume checkpoint, written after EVERY epoch. Written to a temp file and renamed, so a job killed mid-write
    (preemption) can never leave a half-written last.pt."""
    tmp = Path(str(path) + ".tmp")
    torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(), "best_score": best_score}, tmp)
    os.replace(tmp, path)


def load_last(path, model, optimizer, scheduler, device):
    """Restore a save_last() checkpoint. Returns (next_epoch, best_score)."""
    st = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(st["model_state"]); optimizer.load_state_dict(st["optimizer_state"]); scheduler.load_state_dict(st["scheduler_state"])
    return st["epoch"] + 1, st["best_score"]


_NAN_STEPS = {}


def nan_time_steps(route_src, dust_src, cache_name=None):
    """Bool [T]: True where any input channel has a missing value at that time step.
    Missing ERA5 fields come as whole missing maps, so 2 probe cells per channel (a corner + the centre) are enough.
    Cached in memory and, with cache_name, in nan_steps_<cache_name>.npy next to this file."""
    key = (id(route_src), id(dust_src))
    if key in _NAN_STEPS:
        return _NAN_STEPS[key]
    path = Path(__file__).resolve().parent / f"nan_steps_{cache_name}.npy" if cache_name else None
    T = route_src.shape[0]
    if path is not None and path.exists():
        bad = np.load(path)
        if len(bad) == T:
            _NAN_STEPS[key] = bad
            print(f"[nan] {int(bad.sum())} of {T} time steps have missing inputs (cached {path.name})")
            return bad
    def probes(src):
        H, W = src.shape[2], src.shape[3]
        return [(0, 0), (H // 2, W // 2)]      # one corner + the centre: each probe is ~T*C small reads, so keep few
    bad = np.zeros(T, dtype=bool)
    for src in (route_src, dust_src):
        for (y, x) in probes(src):
            for t0 in tqdm(range(0, T, 2000), desc=f"nan scan ({y},{x})", leave=False):
                v = np.asarray(src[t0:t0 + 2000, :, y, x])     # positional indexing: memmap or DataArray, reads only the probe cell
                bad[t0:t0 + len(v)] |= np.isnan(v).any(axis=1)
    if path is not None:
        np.save(path, bad)
    _NAN_STEPS[key] = bad
    print(f"[nan] {int(bad.sum())} of {T} time steps have missing inputs")
    return bad


class PRLazyDataset(Dataset):
    """
    If memmap files exist on scratch, uses np.memmap for O(1) index access.
    Falls back to dask-backed xarray DataArrays otherwise (slow on NFS).
    """

    def __init__(
        self,
        route_da, dust_da,
        targets, times,
        T_in, T_dust,
        route_mean=None, route_std=None,
        dust_mean=None,  dust_std=None,
        memmap_dir=None,
        route_src=None, dust_src=None,   # pre-opened memmap/array to SHARE across datasets
        station_name="",
        max_target_date=None,   # exclusive upper bound (pd.Timestamp) — see leakage note below
        exclude_range=None,     # (lo, hi) pd.Timestamps: drop target dates lo <= d <= hi (cross-validation folds)
        target_tf=None,         # TargetTransform (set later via set_target_tf, after the split is known)
        weight_cfg=None,        # (threshold, extra_weight): training samples with raw AOD > threshold count 1 + extra_weight
        dust_offset=0,          # steps: the dust window starts this far from the route-window start (negative = earlier); samples that would start before the data are dropped
        nan_cache=None,         # name for the on-disk cache of the missing-input scan (e.g. the memmap folder name)
        drop_nan=False,         # True: drop samples whose route or dust window contains a time step with missing inputs
        dust_rows=None,         # (r0, r1): memmap only, keep dust-grid rows r0:r1 (dust_lat_range option); None = all
        channel_idx=None,       # list of route channel positions to use (route_channels option); None = all
        z_clip=0.0,             # >0: clip every normalised input to [-z_clip, z_clip] (caps pv / w / precipitation outliers); 0 = off
        norm_eps=1e-12,         # added to the std in the z-score; must be far below the smallest channel std (PV ~2.5e-7)
    ):
        self.norm_eps   = float(norm_eps)
        self.z_clip     = float(z_clip or 0.0)
        self.station_name = station_name
        self.target_tf  = target_tf
        self.use_doy    = False   # set via set_use_doy(): item gets a 4th element (sin, cos) of the target day's day-of-year
        self.weight_cfg = weight_cfg
        self.dust_flag  = None        # {date: bool}: AERONET "dust-like" day (see load_dust_flag) -> extra loss weight
        self.dust_extra = 0.0
        self.sample_w   = None        # {date: weight} (season-balanced loss weights for the dust yes/no task)
        self.T_in       = T_in
        self.T_dust     = T_dust
        self.dust_offset = int(dust_offset)
        self.channel_idx = None if channel_idx is None else list(channel_idx)
        self.dust_rows = None if dust_rows is None else (int(dust_rows[0]), int(dust_rows[1]))
        if self.channel_idx is not None and route_mean is not None:      # stats are stored for all channels: keep the used ones
            route_mean, route_std = route_mean[:, self.channel_idx], route_std[:, self.channel_idx]
        self.route_mean = route_mean
        self.route_std  = route_std
        self.dust_mean  = dust_mean
        self.dust_std   = dust_std

        # route_src/dust_src let the caller share a single already-open
        # memmap across multiple PRLazyDataset instances (e.g. primary +
        # auxiliary stations all read the same route.dat/dust.dat). Opening
        # a fresh np.memmap per station instead re-reserves the full file's
        # virtual address space each time, which can exhaust the job's
        # memory limit on large multi-year files — see [[hpc-memmap-vmem]].
        if route_src is not None and dust_src is not None:
            self.route_src  = route_src
            self.dust_src   = dust_src
            self.use_memmap = True
        elif memmap_dir is not None:
            route_path = Path(memmap_dir) / "route.dat"
            dust_path  = Path(memmap_dir) / "dust.dat"
            meta_path  = Path(memmap_dir) / "meta.json"
            if route_path.exists() and dust_path.exists() and meta_path.exists():
                import json
                with open(meta_path) as f:
                    meta = json.load(f)
                rs = tuple(meta["route_shape"])
                ds_ = tuple(meta["dust_shape"])
                self.route_src = np.memmap(route_path, dtype="float32", mode="r", shape=rs)
                self.dust_src  = np.memmap(dust_path,  dtype="float32", mode="r", shape=ds_)
                self.use_memmap = True
                print(f"[dataset] using memmap from {memmap_dir}")
            else:
                print(f"[dataset] memmap not found in {memmap_dir}, falling back to xarray")
                self.route_src  = route_da
                self.dust_src   = dust_da
                self.use_memmap = False
        else:
            self.route_src  = route_da
            self.dust_src   = dust_da
            self.use_memmap = False

        targets_index = pd.DatetimeIndex(targets.index).normalize()
        bad = None
        if drop_nan:
            bad = nan_time_steps(self.route_src, self.dust_src,
                                 cache_name=nan_cache or (Path(memmap_dir).name if (memmap_dir and self.use_memmap) else None))
        n_skipped_nan = 0
        self.samples = []
        self.sample_dates = []   # parallel list — chronological split cutoffs need the actual dates
        n_skipped_leakage = 0
        for i in range(len(times) - T_in):
            t_end = pd.Timestamp(times[i + T_in - 1])
            # One sample per day: window ending at 18:00 UTC
            if t_end.hour != 18:
                continue
            if i + self.dust_offset < 0 or i + self.dust_offset + T_dust > len(times):
                continue
            # Target is the last day of the 7-day route window
            t_target = t_end.normalize()
            if t_target not in targets_index:
                continue
            # Leakage guard: the input tensor for a given day is identical
            # across stations (same shared regional fields), so a sample
            # dated inside the primary station's held-out val window would
            # let the shared backbone see that day during training anyway —
            # silently invalidating the val split. `max_target_date` is set
            # to the primary station's train/val cutoff for every OTHER
            # station's dataset (see main()); the primary's own dataset
            # passes None here and is split by index afterwards instead.
            if max_target_date is not None and t_target >= max_target_date:
                n_skipped_leakage += 1
                continue
            if exclude_range is not None and exclude_range[0] <= t_target <= exclude_range[1]:
                n_skipped_leakage += 1
                continue
            if bad is not None and (bad[i:i + T_in].any() or bad[i + self.dust_offset:i + self.dust_offset + T_dust].any()):
                n_skipped_nan += 1
                continue
            _row = targets.loc[t_target]
            self.samples.append((i, _row.values.astype(float) if isinstance(_row, pd.Series) else float(_row)))
            self.sample_dates.append(t_target)

        label = f":{station_name}" if station_name else ""
        print(f"[dataset{label}] {len(self.samples)} valid samples"
              + (f"  ({n_skipped_leakage} dropped to avoid val leakage)" if n_skipped_leakage else "")
              + (f"  ({n_skipped_nan} dropped: missing inputs)" if n_skipped_nan else ""))

    def __len__(self):
        return len(self.samples)

    def set_use_doy(self, on=True):
        self.use_doy = bool(on)

    def set_target_tf(self, tf, weight_cfg=None):
        self.target_tf, self.weight_cfg = tf, weight_cfg

    def set_sample_weights(self, d):
        self.sample_w = d

    def set_dust_weight(self, flag, extra):
        self.dust_flag, self.dust_extra = flag, float(extra)

    def __getitem__(self, idx):
        i, y_raw = self.samples[idx]
        y = y_raw
        if self.target_tf is not None and not self.target_tf.identity:
            y = self.target_tf.forward([self.sample_dates[idx]], np.asarray([y_raw]))[0]

        if self.use_memmap:
            x_route = torch.from_numpy(
                self.route_src[i : i + self.T_in].copy() if self.channel_idx is None
                else np.ascontiguousarray(self.route_src[i : i + self.T_in, self.channel_idx])   # reads only the used channels
            )
            _a, _b = i + self.dust_offset, i + self.dust_offset + self.T_dust
            x_dust = torch.from_numpy(
                self.dust_src[_a:_b].copy() if self.dust_rows is None
                else np.ascontiguousarray(self.dust_src[_a:_b, :, self.dust_rows[0]:self.dust_rows[1]])
            )
        else:
            _r = self.route_src.isel(time=slice(i, i + self.T_in))
            x_route = torch.from_numpy((_r if self.channel_idx is None else _r.isel(channel=self.channel_idx)).values)
            x_dust = torch.from_numpy(
                self.dust_src.isel(time=slice(i + self.dust_offset, i + self.dust_offset + self.T_dust)).values
            )

        # Normalise first, then fill missing values with 0 = the channel mean. (Filling with 0 BEFORE
        # normalising turned a missing msl field into z = -251, a huge fake signal.)
        if self.route_mean is not None:
            x_route = (x_route - self.route_mean) / (self.route_std + self.norm_eps)
        if self.dust_mean is not None:
            x_dust = (x_dust - self.dust_mean) / (self.dust_std + self.norm_eps)
        x_route = torch.nan_to_num(x_route, nan=0.0)
        x_dust  = torch.nan_to_num(x_dust,  nan=0.0)
        if self.z_clip > 0:
            x_route = x_route.clamp(-self.z_clip, self.z_clip)
            x_dust  = x_dust.clamp(-self.z_clip, self.z_clip)

        out = (x_route, x_dust, torch.as_tensor(y, dtype=torch.float32))
        if self.use_doy:
            out += (doy_feature(self.sample_dates[idx]),)
        if self.weight_cfg is not None or self.dust_flag is not None or self.sample_w is not None:   # training loaders only: per-sample loss weight
            w = 1.0
            if self.weight_cfg is not None:                              # high-AOD weighting (AOD500 > threshold)
                thr, extra = self.weight_cfg
                w += extra * float(np.atleast_1d(y_raw)[0] > thr)
            if self.dust_flag is not None:                               # AERONET dust-like day (AOD and Angstrom rule)
                w += self.dust_extra * float(self.dust_flag.get(self.sample_dates[idx], False))
            if self.sample_w is not None:
                w *= float(self.sample_w.get(self.sample_dates[idx], 1.0))
            out += (torch.tensor(w, dtype=torch.float32),)
        return out


# =========================================================
# 9) TRAINING
# =========================================================
def doy_feature(date):
    """(sin, cos) of the day of year: a circular encoding, Dec 31 and Jan 1 are neighbours."""
    th = 2 * np.pi * (pd.Timestamp(date).dayofyear - 1) / 365.25
    return torch.tensor([np.sin(th), np.cos(th)], dtype=torch.float32)


def unpack_batch(batch, use_doy):
    """(x_route, x_dust, y, doy_or_None, w_or_None) from a dataset batch: (xr, xd, y[, doy][, w])."""
    rest = list(batch[3:])
    doy = rest.pop(0) if use_doy else None
    return batch[0], batch[1], batch[2], doy, (rest[0] if rest else None)


def _step(model, station, x_route, x_dust, y, device, optimizer, w=None, doy=None):
    """One forward(+backward) pass through a single station's head. Returns (loss_value, batch_size)."""
    x_route = x_route.to(device, non_blocking=True)  # [B, T_in, C_r, H, W]
    x_dust  = x_dust.to(device, non_blocking=True)    # [B, T_dust, 2, H_d, W_d]
    y       = y.to(device, non_blocking=True)          # [B]

    y_hat = model(x_dust, x_route, station=station, return_attn=False,
                  doy=None if doy is None else doy.to(device))  # [B, 1]
    if CLS["on"]:                                               # dust yes/no: binary cross-entropy on the logit
        per = F.binary_cross_entropy_with_logits(y_hat.squeeze(-1), y, pos_weight=torch.tensor(CLS["pos_weight"], device=device),
                                                 reduction="none")
        if w is None:
            loss = per.mean()
        else:
            w = w.to(device, non_blocking=True)
            loss = (w * per).sum() / w.sum()
    elif w is None:
        loss = F.mse_loss(y_hat.squeeze(-1), y)
    else:                                                       # weighted MSE (dust events count more)
        w = w.to(device, non_blocking=True)
        err2 = (y_hat.squeeze(-1) - y) ** 2
        if err2.ndim > 1:                                       # several outputs: average them per sample
            err2 = err2.mean(dim=-1)
        loss = (w * err2).sum() / w.sum()

    if optimizer is not None:
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    return loss.item(), len(y)


def _loss_name():
    return "BCE" if CLS["on"] else "MSE"      # what the printed training / validation loss is


def run_epoch(model, loader, device, station, optimizer=None):
    """Single-station train or eval pass. Pass optimizer=None for validation."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss, n = 0.0, 0
    ctx = torch.enable_grad() if is_train else torch.no_grad()

    with ctx:
        for batch_idx, batch in enumerate(
            tqdm(loader, desc=f"{'train' if is_train else 'val'}:{station}", leave=False)
        ):
            x_route, x_dust, y, doy, w_ = unpack_batch(batch, model.use_doy)
            loss_val, bs = _step(model, station, x_route, x_dust, y, device, optimizer, w_ if is_train else None, doy=doy)
            if is_train:
                print(f"  [{station}] batch {batch_idx + 1}/{len(loader)}  {_loss_name()}={loss_val:.4f}")
            total_loss += loss_val * bs
            n += bs

    return total_loss / n


def _cyclic(loader):
    while True:
        for batch in loader:
            yield batch


def run_multitask_train_epoch(model, primary_name, primary_loader, aux_loaders, device, optimizer):
    """
    One epoch = one full pass over the primary station's train loader. For
    every primary batch, also draws one batch from each auxiliary station's
    loader (cycling — auxiliary loaders are usually shorter than the
    primary one) so the shared backbone gets interleaved multi-task
    gradient updates rather than one long pass per station. Auxiliary
    losses are logged but not returned — only the primary station's loss
    is meaningful for model selection (it's the only head used at
    inference).
    """
    model.train()
    aux_iters = {name: _cyclic(loader) for name, loader in aux_loaders.items()}

    total_loss, n = 0.0, 0
    pbar = tqdm(primary_loader, desc=f"train:{primary_name}(+aux)", leave=False)
    for batch_idx, batch in enumerate(pbar):
        x_route, x_dust, y, doy, w_ = unpack_batch(batch, model.use_doy)
        loss_val, bs = _step(model, primary_name, x_route, x_dust, y, device, optimizer, w_, doy=doy)
        total_loss += loss_val * bs
        n += bs
        log = f"  [{primary_name}] batch {batch_idx + 1}/{len(primary_loader)}  {_loss_name()}={loss_val:.4f}"

        for name, it in aux_iters.items():
            xr_, xd_, y_, doy_, w_a = unpack_batch(next(it), model.use_doy)
            aux_loss, _ = _step(model, name, xr_, xd_, y_, device, optimizer, w_a, doy=doy_)
            log += f"  |  [{name}] {_loss_name()}={aux_loss:.4f}"

        print(log)

    return total_loss / n


# =========================================================
# 10) MAIN
# =========================================================
class _Tee:
    """Writes to both a stream (stdout/stderr) and a log file simultaneously."""
    def __init__(self, stream, log_path):
        self._stream = stream
        self._file   = open(log_path, "a", buffering=1)
    def write(self, msg):
        self._stream.write(msg)
        self._file.write(msg)
    def flush(self):
        self._stream.flush()
        self._file.flush()


def main():
    import sys
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--config",   default="config.yaml", help="Path to YAML config file")
    parser.add_argument("--run_name", default=None,          help="Run name (overrides config)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="Override config keys, e.g. --set target_anomaly=true target_transform=log high_aod_weight=3")
    parser.add_argument("--n_folds",  type=int, default=None, help="Cross-validation: number of contiguous time blocks")
    parser.add_argument("--val_fold", type=int, default=None, help="Cross-validation: which block (0-based) is the val set")
    args, extra = parser.parse_known_args()     # any other "--key value" / "--key=value" is a config override too

    def _parse_value(v):                        # yaml reads "2e-5" (no dot) as a string: make it a number
        out = yaml.safe_load(v)
        if isinstance(out, str):
            try:
                out = float(out)
            except ValueError:
                pass
        return out

    cfg = load_config(args.config)
    apply_split_override(cfg, args.n_folds, args.val_fold)
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = _parse_value(v)
    i_ = 0
    while i_ < len(extra):                      # e.g. --batch_size 8   or   --embed_dim=64 --use_doy true
        tok = extra[i_]
        if not tok.startswith("--"):
            parser.error(f"unexpected argument {tok!r}")
        k, eq, v = tok[2:].partition("=")
        if not eq:
            i_ += 1
            if i_ >= len(extra):
                parser.error(f"--{k} needs a value")
            v = extra[i_]
        if k not in cfg:
            parser.error(f"--{k} is not a key in the config (typo?); to add a new key use --set {k}=VALUE")
        cfg[k] = _parse_value(v)
        i_ += 1
    derive_steps(cfg)                           # t_in / t_dust / dust_offset must follow any override of the *_days keys
    if args.run_name:
        cfg["run_name"]       = args.run_name
        cfg["checkpoint_dir"] = f"outputs/{args.run_name}"

    CHECKPOINT_DIR = Path(cfg["checkpoint_dir"])
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    sys.stdout = _Tee(sys.stdout, CHECKPOINT_DIR / "train.log")
    sys.stderr = _Tee(sys.stderr, CHECKPOINT_DIR / "train_err.log")
    from datetime import datetime
    print(f"\n{'='*60}\nRun started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{'='*60}")

    print(f"[config] loaded from {args.config}")
    print(f"[log]    writing to {CHECKPOINT_DIR / 'train.log'}")

    # Unpack config
    ERA5_DIR         = Path(cfg["era5_dir"])
    CAMS_DIR         = Path(cfg["cams_dir"])
    NORM_STATS_PATH  = Path(cfg["norm_stats_path"])
    STATIONS         = cfg["stations"]
    PRIMARY_NAME     = cfg["inference_station"]
    STATION_NAMES    = [s["name"] for s in STATIONS]
    print(f"[stations] primary={PRIMARY_NAME!r}  "
          f"auxiliary={[n for n in STATION_NAMES if n != PRIMARY_NAME]}")
    AREA_ROUTE      = cfg["area_route"]
    AREA_AFRICA     = cfg["area_africa"]
    T_STEP_HOURS    = cfg["t_step_hours"]
    T_IN            = cfg["t_in"]
    T_DUST          = cfg["t_dust"]
    CHUNK_TIME      = cfg["chunk_time"]
    ROUTE_PATCH_SIZE = cfg["route_patch_size"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.enabled = bool(cfg.get("cudnn", True))   # false: plain CUDA kernels (the 3D-CNN dust encoder crashes in cuDNN on some lgn nodes)
    print(f"[device] {device}  cudnn={torch.backends.cudnn.enabled}")

    # ----------------------------------------------------------
    # Load files (dask — lazy, no data read yet)
    # ----------------------------------------------------------
    chunks = {"time": CHUNK_TIME}
    print("\n--- LOADING ERA5 PL ---")
    ds_pl = load_all_files(ERA5_DIR, cfg["pattern_era5_pl"], chunks=chunks)
    print("\n--- LOADING ERA5 SL ---")
    ds_sl = load_all_files(ERA5_DIR, cfg["pattern_era5_sl"], chunks=chunks)
    print("\n--- LOADING CAMS ---")
    ds_cams = load_all_files(CAMS_DIR, cfg["pattern_cams"], chunks=chunks)

    # ----------------------------------------------------------
    # Crop + build channel DataArrays (still lazy)
    # ----------------------------------------------------------
    ds_pl_route    = crop_area(ds_pl,   AREA_ROUTE)
    ds_sl_route    = crop_area(ds_sl,   AREA_ROUTE)
    ds_cams_africa = crop_area(ds_cams, AREA_AFRICA)

    route_da = build_route_dataset(ds_pl_route, ds_sl_route)
    dust_da  = build_dust_dataset(ds_cams_africa)

    # ----------------------------------------------------------
    # Trim spatial dims to be divisible by patch size.
    # PatchEmbed3D requires H % patch_y == 0, W % patch_x == 0.
    # ERA5 over [35N,90W,10S,30E] gives 181×481; trim to 180×480.
    # ----------------------------------------------------------
    _, py, px = ROUTE_PATCH_SIZE
    H_trim = (route_da.shape[2] // py) * py
    W_trim = (route_da.shape[3] // px) * px
    if H_trim != route_da.shape[2] or W_trim != route_da.shape[3]:
        route_da = route_da.isel(latitude=slice(0, H_trim), longitude=slice(0, W_trim))
        print(f"[spatial] route trimmed to {H_trim}×{W_trim}")

    # ----------------------------------------------------------
    # Align both to 6-hourly grid using only real timestamps
    # ----------------------------------------------------------
    all_times    = pd.DatetimeIndex(route_da.time.values)
    target_times = all_times[all_times.hour % T_STEP_HOURS == 0]
    route_da = route_da.sel(time=target_times)
    dust_da  = dust_da.sel(time=target_times)
    times    = route_da.time.values

    route_channel_names = list(route_da.coords["channel"].values)
    print(f"\nRoute: {route_da.shape}   channels: {len(route_channel_names)}")
    CH_IDX = None
    if cfg.get("route_channels"):                       # use only these ERA5 channels (e.g. the ones that mattered in the ablations)
        CH_IDX = channel_index(route_channel_names, cfg["route_channels"])
        route_channel_names = list(cfg["route_channels"])
        print(f"[channels] using {len(route_channel_names)} of {route_da.shape[1]} route channels: {route_channel_names}")
    dust_da, DUST_ROWS = crop_dust_lat(dust_da, cfg.get("dust_lat_range"))   # xarray path uses the cropped array; memmap path slices rows
    print(f"Dust : {dust_da.shape}")

    # ----------------------------------------------------------
    # AERONET targets — one daily series per station
    # ----------------------------------------------------------
    TASK_CLS = cfg.get("task", "aod") == "dust_class"
    if TASK_CLS:
        rule = cfg.get("dust_rule") or {"aod_min": 0.1545, "ae_max": 0.4605}
        station_targets = {}
        for s in STATIONS:
            fl = load_dust_flag(s, rule, default_agg=cfg.get("target_agg", "median"))
            lab = pd.Series({t: float(v) for t, v in fl.items()}).sort_index()
            station_targets[s["name"]] = lab
            print(f"[targets:{s['name']}] dust yes/no (AOD500>{rule['aod_min']} & AE<{rule['ae_max']}): {len(lab)} labelled days, "
                  f"{int(lab.sum())} dust ({lab.mean() * 100:.1f}%)")
        CLS["on"], CLS["pos_weight"] = True, float(cfg.get("pos_weight", 1.0))
    else:
        station_targets = {
            s["name"]: load_station_targets(s, default_agg=cfg.get("target_agg", "median"))
            for s in STATIONS
        }

    # ----------------------------------------------------------
    # Norm stats — compute once, cache to JSON
    # ----------------------------------------------------------
    if NORM_STATS_PATH.exists():
        route_mean, route_std, dust_mean, dust_std = load_norm_stats(NORM_STATS_PATH)
        print(f"[norm] loaded from {NORM_STATS_PATH}")
    elif cfg.get("norm_stats_route_from") and Path(cfg["norm_stats_route_from"]).exists():
        # Route (ERA5) data is unchanged -> reuse its mean/std from an earlier stats file (reading 200 steps of
        # 48 channels from the NetCDFs is the slow part) and recompute ONLY the small dust stats.
        route_mean, route_std, _, _ = load_norm_stats(Path(cfg["norm_stats_route_from"]))
        print(f"[norm] route stats reused from {cfg['norm_stats_route_from']}; recomputing dust stats only")
        _, _, dust_mean, dust_std = compute_norm_stats(
            route_da, dust_da, n_samples=cfg["norm_n_samples"], dust_only=True
        )
        save_norm_stats(NORM_STATS_PATH, route_mean, route_std, dust_mean, dust_std)
    else:
        route_mean, route_std, dust_mean, dust_std = compute_norm_stats(
            route_da, dust_da, n_samples=cfg["norm_n_samples"]
        )
        save_norm_stats(NORM_STATS_PATH, route_mean, route_std, dust_mean, dust_std)

    # ----------------------------------------------------------
    # Dataset — chronological train / val split, computed ONLY on the
    # primary station's timeline (as before). Auxiliary stations then get
    # every sample strictly before the resulting cutoff date — never the
    # val-window dates — since the input tensor for a given day is shared
    # across stations and would otherwise leak into the backbone before
    # the primary val pass is supposed to see it as unseen.
    # ----------------------------------------------------------
    memmap_dir = cfg.get("memmap_dir", None)

    # Open route.dat/dust.dat's memmap ONCE and share it across the primary
    # + every auxiliary station's PRLazyDataset. Letting each instantiation
    # open its own np.memmap re-reserves the whole file's virtual address
    # space per call — with 1 primary + 2 auxiliary stations that's 3x the
    # file size in VSZ, which can exceed the job's memory limit even though
    # only one file is actually being read. See [[hpc-memmap-vmem]].
    route_src = dust_src = None
    if memmap_dir is not None:
        route_path = Path(memmap_dir) / "route.dat"
        dust_path  = Path(memmap_dir) / "dust.dat"
        meta_path  = Path(memmap_dir) / "meta.json"
        if route_path.exists() and dust_path.exists() and meta_path.exists():
            import json
            with open(meta_path) as f:
                meta = json.load(f)
            route_src = np.memmap(route_path, dtype="float32", mode="r", shape=tuple(meta["route_shape"]))
            dust_src  = np.memmap(dust_path,  dtype="float32", mode="r", shape=tuple(meta["dust_shape"]))
            print(f"[dataset] using shared memmap from {memmap_dir}")
        else:
            print(f"[dataset] memmap not found in {memmap_dir}, falling back to xarray")

    # A resumed run must keep the input scaling it started with
    if cfg.get("resume", False) and (CHECKPOINT_DIR / "last.pt").exists() and (CHECKPOINT_DIR / "best.pt").exists():
        _old = torch.load(CHECKPOINT_DIR / "best.pt", map_location="cpu", weights_only=False)
        cfg["norm_eps"] = float((_old.get("config") or {}).get("norm_eps", 1e-6))
        del _old
    print(f"[norm] z-score = (x - mean) / (std + {cfg['norm_eps']:g})")

    primary_full = PRLazyDataset(
        route_da, dust_da, station_targets[PRIMARY_NAME], times, T_IN, T_DUST,
        route_mean, route_std, dust_mean, dust_std,
        route_src=route_src, dust_src=dust_src, station_name=PRIMARY_NAME, norm_eps=cfg["norm_eps"], dust_offset=cfg["dust_offset"], channel_idx=CH_IDX, dust_rows=DUST_ROWS, z_clip=float(cfg.get("z_clip", 0) or 0), drop_nan=bool(cfg.get("drop_nan_inputs", False)), nan_cache=(Path(cfg["memmap_dir"]).name if cfg.get("memmap_dir") else None),
    )

    train_idx, val_idx, split_info = make_split(primary_full.sample_dates, cfg)
    OVERFIT_N = int(cfg.get("overfit_days", 0) or 0)   # >0: sanity test, train on N random primary days only (no aux stations)
    if OVERFIT_N > 0:
        _rng = np.random.default_rng(0)
        train_idx = sorted(_rng.choice(train_idx, size=min(OVERFIT_N, len(train_idx)), replace=False).tolist())
        print(f"[overfit] training on {len(train_idx)} primary days only, no auxiliary stations")
    train_ds = Subset(primary_full, train_idx)
    val_ds   = Subset(primary_full, val_idx)
    if split_info["mode"] == "tail":
        aux_split_kwargs = {"max_target_date": split_info["cutoff"]}   # aux training stays strictly before the first val date
        print(f"[split] primary train={len(train_ds)}  val={len(val_ds)}  cutoff={split_info['cutoff'].date()}")
    else:
        aux_split_kwargs = {"exclude_range": split_info["exclude"]}    # aux must also avoid the val block (+ embargo)
        v0, v1 = split_info["val_range"]
        print(f"[split] fold {cfg['val_fold']}/{cfg.get('n_folds') or len(cfg.get('val_windows') or [])}: primary train={len(train_ds)}  val={len(val_ds)}  "
              f"val {v0.date()} → {v1.date()}  (embargo ±{cfg.get('embargo_days', 7)} d around it)")
    import json as _json
    (CHECKPOINT_DIR / "split.json").write_text(_json.dumps({
        "n_folds": cfg.get("n_folds"), "val_fold": cfg.get("val_fold"),
        "embargo_days": cfg.get("embargo_days", 7), "val_frac": cfg["val_frac"],
        "val_windows": cfg.get("val_windows")}))

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=0, pin_memory=device.type == "cuda")
    val_loader   = DataLoader(val_ds,   batch_size=cfg["batch_size"], shuffle=False,
                              num_workers=0, pin_memory=device.type == "cuda")

    aux_loaders = {}
    for s in STATIONS:
        if s["name"] == PRIMARY_NAME or OVERFIT_N > 0:
            continue
        aux_ds = PRLazyDataset(
            route_da, dust_da, station_targets[s["name"]], times, T_IN, T_DUST,
            route_mean, route_std, dust_mean, dust_std,
            route_src=route_src, dust_src=dust_src, station_name=s["name"], norm_eps=cfg["norm_eps"], dust_offset=cfg["dust_offset"], channel_idx=CH_IDX, dust_rows=DUST_ROWS, z_clip=float(cfg.get("z_clip", 0) or 0), drop_nan=bool(cfg.get("drop_nan_inputs", False)), nan_cache=(Path(cfg["memmap_dir"]).name if cfg.get("memmap_dir") else None), **aux_split_kwargs,
        )
        aux_loaders[s["name"]] = DataLoader(aux_ds, batch_size=cfg["batch_size"], shuffle=True,
                                            num_workers=0, pin_memory=device.type == "cuda")

    # ----------------------------------------------------------
    # Target transform (what the model predicts) — fitted on TRAINING days only, per station.
    #   target_transform: none | log | sqrt     target_anomaly: false | true (subtract the day-of-year climatology)
    #   high_aod_weight: extra loss weight for samples with raw AOD > event_thr (0 = off)
    #   event_thr: AOD above which a day counts as a dust "event" in the val scores
    #   select_metric: loss (default, val loss in target space) | aod_mse | f1 | r2_anom   -> which val score picks best.pt
    # All defaults reproduce the earlier behaviour (raw AOD, plain MSE, best.pt by val loss).
    # ----------------------------------------------------------
    n_out = 1 if TASK_CLS else len(cfg["stations"][0].get("target_cols") or [None])
    for st in cfg["stations"]:
        assert TASK_CLS or len(st.get("target_cols") or [None]) == n_out, \
            f"station {st['name']} has a different number of target_cols; all heads share out_dim={n_out}"
    cfg["out_dim"] = n_out                        # one output per target column (1 = the original single AOD500 target)
    tf_kind    = "none" if TASK_CLS else cfg.get("target_transform", "none")
    tf_anomaly = False if TASK_CLS else bool(cfg.get("target_anomaly", False))
    event_thr  = float(cfg.get("event_thr", 0.3))
    hw         = 0.0 if TASK_CLS else float(cfg.get("high_aod_weight", 0.0))
    weight_cfg = (event_thr, hw) if hw > 0 else None
    tr_dates = [primary_full.sample_dates[i] for i in train_idx]
    tr_raw   = [primary_full.samples[i][1] for i in train_idx]
    tf       = TargetTransform.fit(tf_kind, tf_anomaly, tr_dates, tr_raw)
    clim_raw = TargetTransform.fit("none", True, tr_dates, tr_raw).clim     # AOD-space climatology, for anomaly scores
    primary_full.set_target_tf(tf, weight_cfg)
    for name, ld in aux_loaders.items():
        a_ds = ld.dataset
        a_ds.set_target_tf(TargetTransform.fit(tf_kind, tf_anomaly, a_ds.sample_dates, [x[1] for x in a_ds.samples]), weight_cfg)
    print(f"[target] transform={tf_kind}  anomaly={tf_anomaly}  high_aod_weight={hw} (AOD>{event_thr})  "
          f"select_metric={cfg.get('select_metric', 'loss')}")
    dw = None if TASK_CLS else cfg.get("dust_weight")      # {aod_min, ae_max, extra[, ae_pair]}: dust-like days get loss weight 1 + extra
    if dw:
        for st in STATIONS:
            flag = load_dust_flag(st, dw, default_agg=cfg.get("target_agg", "median"))
            ds_ = primary_full if st["name"] == PRIMARY_NAME else aux_loaders[st["name"]].dataset
            ds_.set_dust_weight(flag, dw["extra"])
            days = [primary_full.sample_dates[i] for i in train_idx] if st["name"] == PRIMARY_NAME else ds_.sample_dates
            n_f = sum(flag.get(t, False) for t in days)
            print(f"[dust_weight] {st['name']}: {n_f} of {len(days)} training days are dust-like "
                  f"(AOD500>{dw['aod_min']} & AE<{dw['ae_max']}) -> weight {1 + float(dw['extra']):g}x")
    val_dates = [primary_full.sample_dates[i] for i in val_idx]
    val_obs   = np.array([primary_full.samples[i][1] for i in val_idx])        # [N] or [N, n_out]
    out_names = ["dust_logit"] if TASK_CLS else list(cfg["stations"][0].get("target_cols") or [cfg["stations"][0].get("target_col", "AOD")])
    doy_scale = cfg.get("doy_loss_scale", "none")           # none | inv_var: all days 1/(p(1-p)) | season_pos: dust days only, n(no dust)/n(dust) of their season | pos: dust days only (1-p)/p; p = training-period dust frequency of that day of year
    summer_w = float(cfg.get("summer_nodust_weight", 1.0))   # extra loss weight of JJA days WITHOUT dust (1 = off): makes "summer = dust" costly
    summer_dw = float(cfg.get("summer_dust_weight", 1.0))    # extra loss weight of JJA days WITH dust (1 = off), multiplied on top of doy_loss_scale
    off_dw = float(cfg.get("offseason_dust_weight", 1.0))    # extra loss weight of dust days in DJF/MAM/SON (1 = off), multiplied on top of doy_loss_scale
    if TASK_CLS and (cfg.get("season_balance", False) or doy_scale != "none" or summer_w != 1.0 or summer_dw != 1.0 or off_dw != 1.0):
        cap = float(cfg.get("doy_scale_max", 5.0))
        def _sw(ds, idxs=None):
            ids = list(range(len(ds.sample_dates)) if idxs is None else idxs)
            dts = [ds.sample_dates[i] for i in ids]; lab_ = [ds.samples[i][1] for i in ids]
            w = season_class_weights(dts, lab_) if cfg.get("season_balance", False) else np.ones(len(ids))
            if doy_scale == "inv_var":
                p = np.clip(clim_raw[pd.DatetimeIndex(dts).dayofyear.values - 1], 0.02, 0.98)
                v = 1.0 / (p * (1 - p)); v = np.clip(v / v.min(), 1.0, cap)       # relative to the most dust-uncertain day, capped
                w = w * v
            if doy_scale == "season_pos":                                           # dust days only: n(no dust) / n(dust) of their season (training counts)
                seas_ = np.array([SEASON_OF_MONTH[m] for m in pd.DatetimeIndex(dts).month]); y_ = np.asarray(lab_, float) > 0.5
                f_ = np.ones(len(ids))
                for s_ in SEASONS:
                    m_ = seas_ == s_; n1, n0 = int((m_ & y_).sum()), int((m_ & ~y_).sum())
                    if n1 and n0:
                        f_[m_ & y_] = float(np.clip(n0 / n1, 1.0, cap))
                    print(f"           [{getattr(ds, 'station_name', '')}] {s_}: dust {n1} / no-dust {n0} -> dust-day weight {f_[m_ & y_][0] if (m_ & y_).any() else 1:.1f}x")
                w = w * f_
            if doy_scale == "pos":                                                  # dust days only: weight (1-p)/p, p = dust frequency that day of year
                p = np.clip(clim_raw[pd.DatetimeIndex(dts).dayofyear.values - 1], 0.02, 0.98)
                w = w * np.where(np.asarray(lab_, float) > 0.5, np.clip((1 - p) / p, 1.0, cap), 1.0)
            if summer_w != 1.0 or summer_dw != 1.0 or off_dw != 1.0:                # JJA: no dust x summer_w, dust x summer_dw; other seasons: dust x off_dw
                jja_ = np.array([SEASON_OF_MONTH[m] for m in pd.DatetimeIndex(dts).month]) == "JJA"
                dust_ = np.asarray(lab_, float) > 0.5
                w = w * np.where(jja_ & ~dust_, summer_w, 1.0) * np.where(jja_ & dust_, summer_dw, 1.0) * np.where(~jja_ & dust_, off_dw, 1.0)
            w = w / w.mean()
            ds.set_sample_weights({d: float(x) for d, x in zip(dts, w)})
        _sw(primary_full, train_idx)
        for ld in aux_loaders.values():
            _sw(ld.dataset)
        print(f"[target] loss weights: season_balance={bool(cfg.get('season_balance', False))}  doy_loss_scale={doy_scale} (cap {cap:g}x)  summer_nodust_weight={summer_w:g}  summer_dust_weight={summer_dw:g}  offseason_dust_weight={off_dw:g}")
    if cfg.get("date_weight", False):        # each training DATE counts once in total: weight x 1/(number of stations that have that date)
        from collections import Counter
        _sets = [(primary_full, [primary_full.sample_dates[i] for i in train_idx])] + \
                [(ld.dataset, list(ld.dataset.sample_dates)) for ld in aux_loaders.values()]
        _cnt = Counter(d for _, dts in _sets for d in set(dts))
        for ds_, dts in _sets:
            base = ds_.sample_w or {}
            ds_.set_sample_weights({d: float(base.get(d, 1.0)) / _cnt[d] for d in dts})
        _hist = Counter(_cnt.values())
        print(f"[target] date_weight: {len(_cnt)} unique training dates; dates seen by 1/2/3 stations: "
              f"{_hist.get(1, 0)}/{_hist.get(2, 0)}/{_hist.get(3, 0)}  (station-days {sum(_cnt.values())})")
    print(f"[target] outputs ({n_out}): {out_names}")

    # ----------------------------------------------------------
    # Model — shared backbone, one regression head per station. Only
    # heads[PRIMARY_NAME] is ever used for validation/inference.
    # ----------------------------------------------------------
    model = PRAfricaDustRouteMeteoNet(
        route_channel_names=route_channel_names,
        station_names=STATION_NAMES,
        route_patch_size=ROUTE_PATCH_SIZE,
        embed_dim=cfg["embed_dim"],
        num_heads_space=cfg["num_heads_space"],
        num_heads_fusion=cfg["num_heads_fusion"],
        dropout=cfg["dropout"],
        out_dim=cfg["out_dim"],
        T_in=T_IN,
        H_route=route_da.shape[2],
        W_route=route_da.shape[3],
        use_doy=bool(cfg.get("use_doy", False)),
        fusion=cfg.get("fusion", "attn"), concat_dim=int(cfg.get("concat_dim", 8)),
        dust_encoder=cfg.get("dust_encoder", "cnn"), dust_patch_size=tuple(cfg.get("dust_patch_size", [1, 6, 7])),
        T_dust=T_DUST, H_dust=dust_da.shape[2], W_dust=dust_da.shape[3],
        pos_init_std=float(cfg.get("pos_init_std", 0.02)),
        mix_layers=int(cfg.get("mix_layers", 0)),
    ).to(device)
    if cfg.get("use_doy", False):
        primary_full.set_use_doy(True)
        for ld in aux_loaders.values():
            ld.dataset.set_use_doy(True)
        print("[model] use_doy: day-of-year (sin, cos) token added to Gate 2")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] {n_params:,} trainable parameters")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["num_epochs"]
    )

    # ----------------------------------------------------------
    # Training loop
    # ----------------------------------------------------------
    best_val_loss = float("inf")
    num_epochs    = cfg["num_epochs"]
    last_path     = CHECKPOINT_DIR / "last.pt"
    start_epoch   = 1
    if cfg.get("resume", False) and last_path.exists():       # a preempted / restarted job continues instead of starting over
        start_epoch, best_val_loss = load_last(last_path, model, optimizer, scheduler, device)
        print(f"[resume] continuing from {last_path}: next epoch {start_epoch}/{num_epochs}, best score so far {best_val_loss:.4f}")

    for epoch in range(start_epoch, num_epochs + 1):
        train_loss = run_multitask_train_epoch(
            model, PRIMARY_NAME, train_loader, aux_loaders, device, optimizer
        )
        val_loss = run_epoch(model, val_loader, device, station=PRIMARY_NAME, optimizer=None)
        scheduler.step()

        lr_now = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch:3d}/{num_epochs}  "
              f"train_{'BCE' if TASK_CLS else 'MSE'}={train_loss:.4f}  val_{'BCE' if TASK_CLS else 'MSE'}={val_loss:.4f}  lr={lr_now:.2e}")

        score = val_loss
        if TASK_CLS:
            logit = predict_aod(model, val_loader, device, PRIMARY_NAME, val_dates, tf)
            prob = 1 / (1 + np.exp(-logit)); lab = np.asarray(val_obs, float)
            cm = cls_metrics(prob, lab, val_dates, clim_raw[pd.DatetimeIndex(val_dates).dayofyear.values - 1], int(cfg.get("min_dust_days", 15)))
            for k in (["all"] + SEASONS) if cfg.get("report_seasons", False) else ["all"]:      # whole val set by default
                r_ = cm[k]
                if r_:
                    print(f"           {k:>3s}: n={r_['n']:4d} dust={r_['n_dust']:3d} ({r_['base'] * 100:4.1f}%)  AUC={r_['auc']:.3f}  "
                          f"PR-AUC={r_['ap']:.3f}  Brier={r_['brier']:.4f}  skill vs season freq={r_['brier_skill']:+.3f}"
                          + (f"  within-season AUC={cm['auc_within']:.3f}" if k == "all" else ""))
            print(f"           summer-split AUC={cm['auc_summer_split']:.3f}")
            sel = cfg.get("select_metric", "loss")
            score = {"loss": val_loss, "auc_mean": -cm["auc_mean"], "auc_within": -cm["auc_within"], "auc_summer_split": -cm["auc_summer_split"], "auc": -cm["all"]["auc"], "brier_skill": -cm["all"]["brier_skill"]}[sel]
            print(f"           val select metric ({sel}) = {score:.4f}   (lower is better; best so far {min(best_val_loss, score):.4f})")
        elif cfg.get("eval_aod", True):
            m = aod_metrics(predict_aod(model, val_loader, device, PRIMARY_NAME, val_dates, tf),
                            val_obs, val_dates, clim_raw, event_thr)
            per = m.get("per") or [m]
            for nm, p in zip(out_names, per):
                print(f"           val(AOD units) {nm}: RMSE={p['rmse']:.4f} R2={p['r2']:.3f} r={p['r']:.3f}  "
                      f"anomaly: R2={p['r2_anom']:.3f} r={p['r_anom']:.3f}")
            print(f"           events {out_names[0]} > {event_thr} (n={m['n_event']}): POD={m['pod']:.2f} FAR={m['far']:.2f} "
                  f"F1={m['f1']:.2f} MSE_hi={m['mse_hi']:.4f} bias_hi={m['bias_hi']:+.3f}")
            sel = cfg.get("select_metric", "loss")
            score = {"loss": val_loss, "aod_mse": m["rmse"] ** 2, "f1": -m["f1"], "r2_anom": -m["r2_anom"],
                     "nmse": m.get("nmse", 1 - m["r2"])}[sel]

        if epoch == 1:
            ckpt_e1 = CHECKPOINT_DIR / "epoch1.pt"
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_loss": val_loss,
                "route_channel_names": route_channel_names,
                "station_names": STATION_NAMES,
                "inference_station": PRIMARY_NAME,
                "config": cfg,
                "target_tf": tf.to_dict(),
            }, ckpt_e1)
            print(f"           ✓ saved epoch-1 checkpoint")
            if TASK_CLS:      # val predictions of epoch 1 (same columns as val_pred_dust.csv, which holds the best epoch)
                pd.DataFrame({"date": [d.date() for d in val_dates], "prob": prob, "label": lab,
                              "season": [SEASON_OF_MONTH[m] for m in pd.DatetimeIndex(val_dates).month]}).to_csv(CHECKPOINT_DIR / "val_pred_dust_epoch1.csv", index=False)

        if score < best_val_loss:
            best_val_loss = score
            ckpt = CHECKPOINT_DIR / "best.pt"
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_loss": val_loss,
                "route_channel_names": route_channel_names,
                "station_names": STATION_NAMES,
                "inference_station": PRIMARY_NAME,
                "config": cfg,
                "target_tf": tf.to_dict(),
            }, ckpt)
            if TASK_CLS:
                pd.DataFrame({"date": [d.date() for d in val_dates], "prob": prob, "label": lab,
                              "season": [SEASON_OF_MONTH[m] for m in pd.DatetimeIndex(val_dates).month]}).to_csv(CHECKPOINT_DIR / "val_pred_dust.csv", index=False)
            print(f"           ✓ saved best checkpoint (val_loss={val_loss:.4f}, select={cfg.get('select_metric', 'loss')}={score:.4f})")

        save_last(last_path, epoch, model, optimizer, scheduler, best_val_loss)      # for resume after a preemption
        print(f"           ✓ saved resume checkpoint (last.pt, epoch {epoch})")

    print(f"\nTraining complete. Best val score ({cfg.get('select_metric', 'loss')}): {best_val_loss:.4f}")
    print(f"Best checkpoint: {CHECKPOINT_DIR / 'best.pt'}")


if __name__ == "__main__":
    main()
