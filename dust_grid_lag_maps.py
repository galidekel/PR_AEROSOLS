"""
Where (per CAMS grid cell) does dust precede dust at Cape San Juan, and after how many days?

For every CAMS cell (0.75 deg, whole route domain Africa -> Atlantic -> Caribbean):
    x_cell(t - L) = daily dust AOD550 anomaly in that cell, L days before
    y(t)          = Cape San Juan outcome on day t
and the Pearson correlation of x_cell(t - L) with y(t) is drawn as a MAP, one panel per lag.
If dust is transported, the correlation hot-spot should sit over Africa at long lags and move west toward
Puerto Rico at short lags.

Anomaly = value minus that cell's smoothed day-of-year climatology (the seasonal cycle is removed per cell).
y = 'dust' : 1 on AERONET days the AE/AOD rule calls dust, 0 on other labelled days   (aeronet_aerosol_type.csv)
y = 'aod'  : AERONET daily AOD anomaly                                                (same csv, column aod)
Everything goes into ONE figure: rows = (y, season) combinations, columns = lags.

Two stages (stage 1 needs the raw CAMS files -> HPC; stage 2 needs only the small npz -> anywhere):
  1. daily per-cell dust from the CAMS NetCDFs  -> dust_daily_grid.npz   (skipped if the file exists)
  2. correlation maps -> dust_grid_lag_maps.png

Usage:
    # HPC (builds the npz, then plots):
    python dust_grid_lag_maps.py --config config_hpc_cv4.yaml --types aeronet_aerosol_type.csv
    # Mac, after copying dust_daily_grid.npz down (plot only):
    python dust_grid_lag_maps.py --daily_npz dust_daily_grid.npz --types aeronet_aerosol_type.csv
Options: --stat mean|max (daily statistic per cell, default mean), --lags 0 2 4 5 6 8, --no-show
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PR_LON, PR_LAT = -65.6199, 18.3845      # Cape San Juan


def build_daily(cams_dir, pattern, stat):
    """One CAMS file at a time -> per-day, per-cell dust AOD (mean or max over the day's 3-hourly steps)."""
    from train_main import open_nc_or_zipped_nc          # handles ZIP-wrapped .nc
    files = sorted(Path(cams_dir).glob(pattern))
    if not files:
        raise FileNotFoundError(f"no files '{pattern}' in {cams_dir}")
    dates, fields, lat, lon = [], [], None, None
    for f in files:
        ds = open_nc_or_zipped_nc(f)
        da = ds["duaod550"]
        g = da.resample(time="1D")
        day = (g.max() if stat == "max" else g.mean()).dropna("time", how="all")
        lat, lon = ds["latitude"].values, ds["longitude"].values
        dates += list(pd.to_datetime(day.time.values).normalize())
        fields.append(day.values.astype(np.float32))
        print(f"[daily] {f.name}: {day.sizes['time']} days")
        ds.close()
    X = np.concatenate(fields, axis=0)
    order = np.argsort(dates)
    return pd.DatetimeIndex(np.array(dates)[order]), X[order], lat, lon


def anomalies(dates, X):
    """Subtract a smoothed (31-day circular) day-of-year climatology, per cell."""
    doy = dates.dayofyear.values
    clim = np.full((366, *X.shape[1:]), np.nan, dtype=np.float32)
    for d in range(1, 367):
        m = doy == d
        if m.any():
            clim[d - 1] = np.nanmean(X[m], axis=0)
    pad = np.concatenate([clim[-15:], clim, clim[:15]], axis=0)
    sm = np.empty_like(clim)
    for i in range(366):
        sm[i] = np.nanmean(pad[i:i + 31], axis=0)
    return X - sm[doy - 1]


def corr_map(A, dates, y, lag, months=None):
    """Pearson r per cell between A(t - lag) and y(t), over the days where both exist."""
    shifted = pd.DatetimeIndex(dates + pd.Timedelta(days=int(lag)))        # the cell value from `lag` days earlier lands on day t
    s = pd.Series(np.arange(len(dates)), index=shifted)
    yy = y.dropna()
    common = yy.index.intersection(s.index)
    if months is not None:
        common = common[common.month.isin(months)]
    idx = s.loc[common].values
    yv = yy.loc[common].values.astype(np.float64)
    x = A[idx].astype(np.float64)                                             # [n, H, W]
    xm = x - np.nanmean(x, axis=0)
    ym = yv - yv.mean()
    num = np.nansum(xm * ym[:, None, None], axis=0)
    den = np.sqrt(np.nansum(xm ** 2, axis=0) * np.sum(ym ** 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den, len(common)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None, help="YAML config (stage 1: cams_dir, pattern_cams)")
    p.add_argument("--daily_npz", default="dust_daily_grid.npz")
    p.add_argument("--types", default="aeronet_aerosol_type.csv")
    p.add_argument("--stat", choices=["mean", "max"], default="mean")
    p.add_argument("--lags", type=int, nargs="+", default=[0, 2, 4, 5, 6, 8])
    p.add_argument("--out", default="dust_grid_lag_maps.png")
    p.add_argument("--no-show", action="store_true")
    a = p.parse_args()

    npz = Path(a.daily_npz)
    if not npz.exists():
        import yaml
        cfg = yaml.safe_load(open(a.config))
        dates, X, lat, lon = build_daily(cfg["cams_dir"], cfg["pattern_cams"], a.stat)
        np.savez_compressed(npz, dates=np.array(dates.strftime("%Y-%m-%d")), dust=X, lat=lat, lon=lon, stat=a.stat)
        print(f"saved {npz}  {X.shape}")
    z = np.load(npz, allow_pickle=True)
    dates, X, lat, lon = pd.DatetimeIndex(z["dates"]), z["dust"], z["lat"], z["lon"]
    print(f"[grid] {X.shape}  {dates.min().date()} -> {dates.max().date()}  (daily {z['stat']} per cell)")
    A = anomalies(dates, X)

    T = pd.read_csv(a.types, parse_dates=["date"]).set_index("date")
    y_dust = (T.type == "dust").astype(float)
    doy = T.aod.groupby(level=0).mean()
    clim = doy.groupby(doy.index.dayofyear).mean()
    clim = pd.concat([clim.iloc[-15:], clim, clim.iloc[:15]]).rolling(31, center=True).mean().iloc[15:-15]
    y_aod = doy - clim.reindex(doy.index.dayofyear).values

    rows = [("PR dust day (yes/no) - all seasons", y_dust, None),
            ("PR dust day (yes/no) - June-Aug", y_dust, [6, 7, 8]),
            ("PR AOD anomaly - all seasons", y_aod, None)]
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    nr, nc = len(rows), len(a.lags)
    fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc + 1, 2.7 * nr + 1), subplot_kw={"projection": ccrs.PlateCarree()},
                             squeeze=False, constrained_layout=True)
    maps = {}
    for r, (title, y, months) in enumerate(rows):
        for c, L in enumerate(a.lags):
            maps[r, c] = corr_map(A, dates, y, L, months)
    vmax = max(np.nanpercentile(np.abs(m[0]), 99.5) for m in maps.values())
    for r, (title, y, months) in enumerate(rows):
        for c, L in enumerate(a.lags):
            m, n = maps[r, c]
            ax = axes[r, c]
            ax.set_extent([lon.min(), lon.max(), lat.min(), lat.max()], crs=ccrs.PlateCarree())
            mesh = ax.pcolormesh(lon, lat, m, cmap="RdBu_r", vmin=-vmax, vmax=vmax, transform=ccrs.PlateCarree(), shading="auto")
            ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
            ax.scatter(PR_LON, PR_LAT, s=40, color="#00e676", edgecolors="black", linewidths=0.6, marker="*",
                       transform=ccrs.PlateCarree(), zorder=5)
            if r == 0:
                ax.set_title(f"cell leads PR by {L} d", fontsize=11, fontweight="bold")
            if c == 0:
                ax.text(-0.04, 0.5, title, transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=9)
            ax.text(0.99, 0.02, f"n={n}", transform=ax.transAxes, ha="right", fontsize=7)
            if np.isfinite(m).any():
                j = np.unravel_index(np.nanargmax(m), m.shape)
                print(f"{title:40s} lag {L}: max r={m[j]:.3f} at lat {lat[j[0]]:.2f} lon {lon[j[1]]:.2f}")
    fig.colorbar(mesh, ax=axes, fraction=0.012, pad=0.01, label="Pearson r (cell dust anomaly vs PR outcome)")
    fig.suptitle(f"Where does dust precede dust at Cape San Juan? Correlation maps of daily-{z['stat']} dust anomalies (star = Cape San Juan)",
                 fontsize=13, fontweight="bold")
    fig.savefig(a.out, dpi=140)
    print(f"saved {a.out}")
    if not a.no_show:
        plt.show()


if __name__ == "__main__":
    main()
