"""
Channel ablation: does the model's prediction actually DEPEND on a channel (e.g. pv_700)?

Attention weights only say where the model reads. This measures dependence directly: on the val
split, take the trained checkpoint, replace one channel (or channel group) with uninformative
values, and see how much the error rises.

  --mode shuffle (default)  replace the channel with the SAME channel from a DIFFERENT, randomly
                            chosen val day (keeps realistic marginal statistics, destroys the link
                            to this day's AOD). Repeated --n_repeats times with different pairings.
  --mode zero               replace the channel with 0 = the training mean (inputs are z-scored).

Specs for --channels:  pv_700        one route channel
                       pv_*          every channel whose name starts with 'pv_'   (a group)
                       dust          the CAMS dust-source branch (x_dust)

Reports val MSE for the intact model, MSE after each ablation, the increase (dMSE) with a paired
bootstrap 95% CI over val days, and a climatology baseline (training-mean AOD) for scale.
A dMSE whose CI excludes 0 and is comparable to the baseline-vs-climatology gap means the model
genuinely relies on that input; dMSE ~ 0 means the attention was incidental.

Heavy (loads full ERA5/CAMS) -- run on the HPC the same way as analyze_attention.py.

Usage:
    python ablate_channels.py --checkpoint outputs/run_3_stations_/best.pt --config config_hpc.yaml \
        --out_dir outputs/run_3_stations_/ablation
    python ablate_channels.py ... --channels pv_700 "pv_*" t_850 dust --n_repeats 5
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset

from pr_VIT_dustmeteo import PRAfricaDustRouteMeteoNet
from train_main import (
    load_config, load_all_files, load_norm_stats, channel_index, crop_dust_lat,
    crop_area, build_route_dataset, build_dust_dataset,
    load_station_targets, PRLazyDataset, make_split, apply_split_override, TargetTransform, unpack_batch,
)
from dust_class_task import (sync_cfg_from_ckpt, is_dust_task, dust_label_series, seasonal_base, sigmoid, season_of,
                       _auc, SEASONS)

DEFAULT_SPECS = ["pv_700", "pv_900", "pv_850", "pv_*", "t_700", "t_850", "t_500", "z_500", "dust", "doy"]


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--config", default="config_hpc.yaml")
    parser.add_argument("--out_dir", default="ablation_out")
    parser.add_argument("--channels", nargs="*", default=DEFAULT_SPECS)
    parser.add_argument("--mode", choices=["shuffle", "shuffle_season", "zero"], default="shuffle",
                        help="shuffle: donor = random other val day.  shuffle_season: donor = a val day at the SAME time "
                             "of year (+/- --season_window days) but >= --min_gap_days away, so the seasonal cycle is kept "
                             "and only the day-to-day anomaly is destroyed.  zero: set to the training mean.")
    parser.add_argument("--season_window", type=int, default=15, help="shuffle_season: max circular day-of-year distance")
    parser.add_argument("--min_gap_days", type=int, default=8, help="shuffle_season: donor must be at least this many days "
                        "from the target day (avoids the same dust event / autocorrelated neighbours)")
    parser.add_argument("--n_repeats", type=int, default=3, help="Shuffle pairings to average (shuffle mode)")
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_folds",  type=int, default=None, help="Split: number of time blocks (default: split.json next to the checkpoint, else config)")
    parser.add_argument("--val_fold", type=int, default=None, help="Split: which block is the val set")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    apply_split_override(cfg, args.n_folds, args.val_fold, args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    # ── Checkpoint + data pipeline: identical to analyze_attention.py ─────────
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    route_channel_names = list(ckpt["route_channel_names"])
    sync_cfg_from_ckpt(cfg, ckpt, log)            # same network + same dust rule as in training
    TASK_CLS = is_dust_task(cfg)                  # dust yes/no: score = AUC / Brier of the dust probability
    inference_station = ckpt.get("inference_station", cfg["inference_station"])
    station_names = ckpt.get("station_names", [inference_station])
    primary_cfg = next(s for s in cfg["stations"] if s["name"] == inference_station)

    ERA5_DIR, CAMS_DIR = Path(cfg["era5_dir"]), Path(cfg["cams_dir"])
    chunks, T_STEP = {"time": cfg["chunk_time"]}, cfg["t_step_hours"]
    ds_pl = load_all_files(ERA5_DIR, cfg["pattern_era5_pl"], chunks=chunks)
    ds_sl = load_all_files(ERA5_DIR, cfg["pattern_era5_sl"], chunks=chunks)
    ds_cams = load_all_files(CAMS_DIR, cfg["pattern_cams"], chunks=chunks)
    route_da = build_route_dataset(crop_area(ds_pl, cfg["area_route"]), crop_area(ds_sl, cfg["area_route"]))
    dust_da = build_dust_dataset(crop_area(ds_cams, cfg["area_africa"]))

    _, py, px = tuple(cfg["route_patch_size"])
    H_trim, W_trim = (route_da.shape[2] // py) * py, (route_da.shape[3] // px) * px
    if H_trim != route_da.shape[2] or W_trim != route_da.shape[3]:
        route_da = route_da.isel(latitude=slice(0, H_trim), longitude=slice(0, W_trim))
    all_times = pd.DatetimeIndex(route_da.time.values)
    target_times = all_times[all_times.hour % T_STEP == 0]
    route_da, dust_da = route_da.sel(time=target_times), dust_da.sel(time=target_times)
    times = route_da.time.values

    targets = dust_label_series(primary_cfg, cfg) if TASK_CLS else load_station_targets(primary_cfg, default_agg=cfg.get("target_agg", "median"))
    dust_da, dust_rows = crop_dust_lat(dust_da, (ckpt.get("config") or {}).get("dust_lat_range"))   # same Africa rows as in training
    route_mean, route_std, dust_mean, dust_std = load_norm_stats(cfg["norm_stats_path"])
    full = PRLazyDataset(route_da, dust_da, targets, times, cfg["t_in"], cfg["t_dust"],
                         route_mean, route_std, dust_mean, dust_std,
                         memmap_dir=cfg.get("memmap_dir"), station_name=inference_station, norm_eps=cfg["norm_eps"], dust_offset=cfg["dust_offset"], dust_rows=dust_rows, channel_idx=channel_index(list(route_da.coords["channel"].values), route_channel_names), z_clip=float(cfg.get("z_clip", 0) or 0), drop_nan=bool(cfg.get("drop_nan_inputs", False)), nan_cache=(Path(cfg["memmap_dir"]).name if cfg.get("memmap_dir") else None))
    train_idx, val_idx, _ = make_split(full.sample_dates, cfg)
    n_val, n_train = len(val_idx), len(train_idx)
    val_ds = Subset(full, val_idx)
    log(f"split: total={len(full)} train={n_train} val={n_val}  (n_folds={cfg.get('n_folds')} val_fold={cfg.get('val_fold')})")

    USE_DOY = bool((ckpt.get("config") or {}).get("use_doy", cfg.get("use_doy", False)))
    full.set_use_doy(USE_DOY)
    model = PRAfricaDustRouteMeteoNet(
        route_channel_names=route_channel_names, station_names=station_names,
        route_patch_size=tuple(cfg["route_patch_size"]), embed_dim=cfg["embed_dim"],
        num_heads_space=cfg["num_heads_space"], num_heads_fusion=cfg["num_heads_fusion"],
        dropout=cfg["dropout"], out_dim=cfg["out_dim"], T_in=cfg["t_in"],
        H_route=route_da.shape[2], W_route=route_da.shape[3], use_doy=USE_DOY,
        fusion=(ckpt.get("config") or {}).get("fusion", cfg.get("fusion", "attn")),
        concat_dim=int((ckpt.get("config") or {}).get("concat_dim", cfg.get("concat_dim", 8))),
        dust_encoder=(ckpt.get('config') or {}).get('dust_encoder', cfg.get('dust_encoder', 'cnn')),
        dust_patch_size=tuple((ckpt.get('config') or {}).get('dust_patch_size', cfg.get('dust_patch_size', [1, 6, 7]))),
        T_dust=cfg['t_dust'], H_dust=dust_da.shape[2], W_dust=dust_da.shape[3],
        mix_layers=int((ckpt.get('config') or {}).get('mix_layers', cfg.get('mix_layers', 0))),
    ).to(device)
    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    log(f"ckpt {args.checkpoint}: epoch={ckpt.get('epoch')} val_loss={ckpt.get('val_loss')}  "
        f"missing keys={len(missing)} unexpected={len(unexpected)}  target_tf={'identity' if TargetTransform.from_dict(ckpt.get('target_tf')).identity else 'transformed'}")
    cc = ckpt.get("config") or {}
    diff = {k: (cc[k], cfg.get(k)) for k in cc if k in cfg and cc[k] != cfg.get(k) and k not in ("run_name",)}
    log(f"config keys that differ (checkpoint vs yaml): {diff if diff else 'none'}")
    if missing or unexpected:
        log(f"  missing[:5]={list(missing)[:5]} unexpected[:5]={list(unexpected)[:5]}")
    model.eval()

    # ── Resolve specs -> channel index lists ────────────────────────────────
    specs = {}
    expanded = []
    for s in args.channels:
        if s == "all":                      # every route channel individually + dust (+ doy)
            expanded += list(route_channel_names) + ["dust"] + (["doy"] if USE_DOY else [])
        elif s == "groups":                 # variable groups (u_*, v_*, ...) and pressure-level groups (*_700, ...)
            vars_ = sorted({n.split("_")[0] for n in route_channel_names if n.rsplit("_", 1)[-1].isdigit()})
            lvls = sorted({n.rsplit("_", 1)[-1] for n in route_channel_names if n.rsplit("_", 1)[-1].isdigit()}, key=int)
            expanded += [f"{v}_*" for v in vars_] + [f"*_{l}" for l in lvls]
        else:
            expanded.append(s)
    for s in expanded:
        if s == "dust":
            specs[s] = "dust"
        elif s == "doy":
            if USE_DOY:
                specs[s] = "doy"
            else:
                log("skipping 'doy': the model has no day-of-year token")
        elif s.endswith("*") or s.startswith("*"):
            idx = [i for i, n in enumerate(route_channel_names)
                   if (n.startswith(s[:-1]) if s.endswith("*") else n.endswith(s[1:]))]
            if idx:
                specs[s] = idx
            else:
                log(f"skipping {s!r}: no matching channels")
        elif s in route_channel_names:
            specs[s] = [route_channel_names.index(s)]
        else:
            log(f"skipping {s!r}: not a route channel")
    log(f"ablating: { {k: (v if isinstance(v, str) else len(v)) for k, v in specs.items()} }  (mode={args.mode})")
    if not specs:
        raise SystemExit(f"no channels to ablate from --channels {args.channels!r} (use e.g. pv_700 \"pv_*\" dust, or `all`)")

    rng = np.random.default_rng(args.seed)
    use_donor = args.mode in ("shuffle", "shuffle_season")
    n_rep = args.n_repeats if use_donor else 1
    if args.mode == "shuffle_season":
        vd = pd.DatetimeIndex([full.sample_dates[i] for i in val_idx])
        doy = vd.dayofyear.values
        circ = np.abs(doy[:, None] - doy[None, :]); circ = np.minimum(circ, 365 - circ)
        gap = np.abs((vd.values[:, None] - vd.values[None, :]).astype("timedelta64[D]").astype(int))
        cands = []
        for i in range(n_val):
            c = np.where((circ[i] <= args.season_window) & (gap[i] >= args.min_gap_days))[0]
            if len(c) == 0:                       # nothing that close in season (edge of the val window): widen
                c = np.where(gap[i] >= args.min_gap_days)[0]
                c = c[np.argsort(circ[i][c])[:5]]
            cands.append(c)
        log(f"shuffle_season: donors per val day: median={int(np.median([len(c) for c in cands]))} "
            f"min={min(len(c) for c in cands)} (window +/-{args.season_window} d of year, >= {args.min_gap_days} d apart)")
        perms = [np.array([rng.choice(c) for c in cands]) for _ in range(n_rep)]
    else:
        perms = [rng.permutation(n_val) for _ in range(n_rep)]

    B = cfg["batch_size"]
    y_all = np.array([np.atleast_1d(full.samples[val_idx[i]][1])[0] for i in range(n_val)])   # targets only; no data loading
    se_base = np.zeros(n_val)
    se_abl = {k: np.zeros((n_rep, n_val)) for k in specs}

    tf = TargetTransform.from_dict(ckpt.get("target_tf"))      # identity for runs trained without a target transform
    vdates = [full.sample_dates[i] for i in val_idx]
    cur = {"ids": []}

    @torch.no_grad()
    def predict(xd, xr, dy=None):
        p = model(xd, xr, station=inference_station, return_attn=False, doy=dy).squeeze(-1).cpu().numpy()
        p = p if tf.identity else tf.inverse([vdates[i] for i in cur["ids"]], p)   # always compare in AOD units
        p = p[:, 0] if p.ndim > 1 else p                                            # several outputs: the first one
        return sigmoid(p) if TASK_CLS else p                                        # dust task: logit -> probability

    # what is stored per day: the dust probability (dust task) or the squared error (AOD task)
    sc = (lambda p, yy: p) if TASK_CLS else (lambda p, yy: (p - yy) ** 2)

    for start in range(0, n_val, B):
        ids = list(range(start, min(start + B, n_val)))
        cur["ids"] = ids
        xr = torch.stack([val_ds[i][0] for i in ids]).to(device)
        xd = torch.stack([val_ds[i][1] for i in ids]).to(device)
        dy = torch.stack([val_ds[i][3] for i in ids]).to(device) if USE_DOY else None
        y = y_all[ids]
        se_base[ids] = sc(predict(xd, xr, dy), y)

        for r in range(n_rep):
            if use_donor:
                donors = [int(perms[r][i]) for i in ids]
                dr = torch.stack([val_ds[j][0] for j in donors]).to(device)
                dd = torch.stack([val_ds[j][1] for j in donors]).to(device)
                ddy = torch.stack([val_ds[j][3] for j in donors]).to(device) if USE_DOY else None
            for k, v in specs.items():
                if v == "dust":
                    xd_m = dd if use_donor else torch.zeros_like(xd)
                    pred = predict(xd_m, xr, dy)
                elif v == "doy":                                  # ablate the season token only
                    pred = predict(xd, xr, ddy if use_donor else torch.zeros_like(dy))
                else:
                    xr_m = xr.clone()                           # [B, T_in, C_r, H, W]
                    xr_m[:, :, v] = dr[:, :, v] if use_donor else 0.0
                    pred = predict(xd, xr_m, dy)
                se_abl[k][r, ids] = sc(pred, y)
        log(f"batch {start // B + 1}/{int(np.ceil(n_val / B))}")

    # ── Dust yes/no: how much do AUC and Brier DROP when an input is removed? ───────────────────────────
    if TASK_CLS:
        y, p0 = y_all, se_base                                    # se_* hold probabilities here
        base = seasonal_base(full, train_idx, vdates)
        seas, min_d = season_of(vdates), int(cfg.get("min_dust_days", 15))
        brier = lambda p: float(np.mean((p - y) ** 2))
        auc0, br0, br_clim = _auc(p0, y), brier(p0), float(np.mean((base - y) ** 2))
        log(f"val intact: AUC={auc0:.4f}  Brier={br0:.4f}   season-frequency baseline Brier={br_clim:.4f}  "
            f"skill={1 - br0 / br_clim:+.3f}   ({int(y.sum())} dust of {n_val} days)")
        boot_rng = np.random.default_rng(args.seed + 1)
        bi = boot_rng.integers(0, n_val, size=(args.n_boot, n_val))
        auc0_b = np.array([_auc(p0[b], y[b]) for b in bi])
        def ok(m):
            return int(y[m].sum()) >= min_d and int((1 - y[m]).sum()) >= min_d
        jja = np.asarray(seas) == "JJA"
        def split_auc(p, i):                                      # (AUC summer + AUC other months) / 2 on the days i
            m = jja[i]
            return (_auc(p[i][m], y[i][m]) + _auc(p[i][~m], y[i][~m])) / 2
        every = np.arange(n_val)
        split0 = split_auc(p0, every)
        split0_b = np.array([split_auc(p0, b) for b in bi])
        log(f"val intact: summer-split AUC={split0:.4f}")
        rows = []
        for k in specs:
            pk = se_abl[k]                                        # [n_rep, n_val]
            aucs = np.array([_auc(pk[r], y) for r in range(n_rep)])
            auc_b = np.array([[_auc(pk[r][b], y[b]) for r in range(n_rep)] for b in bi]).mean(axis=1)
            dA_b = auc0_b - auc_b
            dB_i = ((pk - y) ** 2).mean(axis=0) - (p0 - y) ** 2   # paired per-day Brier increase
            dB_b = dB_i[bi].mean(axis=1)
            row = {"ablation": k, "auc": aucs.mean(), "dAUC": auc0 - aucs.mean(),
                   "dAUC_lo": np.nanpercentile(dA_b, 2.5), "dAUC_hi": np.nanpercentile(dA_b, 97.5),
                   "brier": br0 + dB_i.mean(), "dBrier": dB_i.mean(),
                   "dBrier_lo": np.percentile(dB_b, 2.5), "dBrier_hi": np.percentile(dB_b, 97.5)}
            for s_ in SEASONS:                                    # per-season drop (only seasons with enough dust AND no-dust days)
                m = seas == s_
                row[f"dAUC_{s_}"] = (_auc(p0[m], y[m]) - np.mean([_auc(pk[r][m], y[m]) for r in range(n_rep)])) if m.any() and ok(m) else np.nan
            split_k = np.mean([split_auc(pk[r], every) for r in range(n_rep)])
            d_split_b = split0_b - np.array([np.mean([split_auc(pk[r], b) for r in range(n_rep)]) for b in bi])
            row.update({"split_auc": split_k, "dSplit": split0 - split_k,
                        "dSplit_lo": np.nanpercentile(d_split_b, 2.5), "dSplit_hi": np.nanpercentile(d_split_b, 97.5)})
            rows.append(row)
        res = pd.DataFrame(rows).sort_values("dSplit", ascending=False)
        res.to_csv(out_dir / "ablation.csv", index=False)
        pdy = pd.DataFrame({"date": pd.to_datetime(vdates).normalize(), "label": y, "season": seas, "prob_intact": p0})
        for k in specs:
            pdy[f"prob_{k}"] = se_abl[k].mean(axis=0)
        pdy.to_csv(out_dir / "per_day.csv", index=False)
        log("\n" + res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        with open(out_dir / "ablation_summary.txt", "w") as f:
            f.write(f"mode={args.mode} repeats={n_rep} val_days={n_val} dust_days={int(y.sum())}\n"
                    f"intact: summer-split AUC={split0:.4f} AUC={auc0:.4f} Brier={br0:.4f}   season-frequency baseline Brier={br_clim:.4f}\n\n"
                    + res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        r = res.iloc[::-1]
        fig, axs = plt.subplots(1, 2, figsize=(14, 0.45 * len(r) + 2.4), sharey=True)
        for ax, col, lab in ((axs[0], "dSplit", "Summer-split AUC drop"), (axs[1], "dBrier", "Brier increase")):
            ax.barh(r["ablation"], r[col], color="#2a78d6",
                    xerr=[r[col] - r[f"{col}_lo"], r[f"{col}_hi"] - r[col]], capsize=3, error_kw={"ecolor": "#52514e", "elinewidth": 1.0})
            ax.axvline(0, color="#0b0b0b", linewidth=1); ax.grid(axis="x", alpha=0.3)
            ax.set_xlabel(f"{lab} when the input is removed (95% bootstrap CI over days)")
        axs[1].axvline(br_clim - br0, color="#eb6834", linestyle="--", linewidth=1.5, label="gap: season-frequency Brier - model Brier")
        axs[1].legend(frameon=False, loc="lower right")
        fig.suptitle(f"Dust yes/no channel ablation ({args.mode}); intact summer-split AUC={split0:.3f}, Brier={br0:.3f}  ({int(y.sum())} dust / {n_val} days)")
        fig.tight_layout()
        fig.savefig(out_dir / "ablation.png", dpi=170)
        log(f"saved {out_dir}/ablation.csv, per_day.csv, ablation_summary.txt, ablation.png")
        return

    # ── Statistics ──────────────────────────────────────────────────────────
    train_mean = float(np.mean([np.atleast_1d(full.samples[i][1])[0] for i in train_idx]))
    mse_clim = float(np.mean((y_all - train_mean) ** 2))
    mse_base = float(se_base.mean())
    log(f"val MSE intact={mse_base:.6f}   climatology (train-mean AOD)={mse_clim:.6f}   "
        f"skill vs clim={1 - mse_base / mse_clim:.3f}")

    boot_rng = np.random.default_rng(args.seed + 1)
    boot_idx = boot_rng.integers(0, n_val, size=(args.n_boot, n_val))
    rows = []
    for k in specs:
        d_i = se_abl[k].mean(axis=0) - se_base                  # paired per-day increase
        boots = d_i[boot_idx].mean(axis=1)
        rows.append({"ablation": k, "mse": mse_base + d_i.mean(), "dMSE": d_i.mean(),
                     "ci_lo": np.percentile(boots, 2.5), "ci_hi": np.percentile(boots, 97.5),
                     "pct_of_clim_gap": 100 * d_i.mean() / max(mse_clim - mse_base, 1e-12)})
    res = pd.DataFrame(rows).sort_values("dMSE", ascending=False)
    res.to_csv(out_dir / "ablation.csv", index=False)
    pdy = pd.DataFrame({"date": pd.to_datetime(vdates).normalize(), "target": y_all, "se_intact": se_base})
    for k in specs:
        pdy[f"se_{k}"] = se_abl[k].mean(axis=0)          # mean over the shuffle repeats
    pdy.to_csv(out_dir / "per_day.csv", index=False)      # per-day squared errors: lets us split the ablation by aerosol type etc.
    log("\n" + res.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    with open(out_dir / "ablation_summary.txt", "w") as f:
        f.write(f"mode={args.mode} repeats={n_rep} val_days={n_val}\n"
                f"MSE intact={mse_base:.6f}  climatology={mse_clim:.6f}\n\n"
                + res.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    # ── Plot: increase in MSE per ablation, with bootstrap CI ───────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = res.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(r) + 2.2))
    ax.barh(r["ablation"], r["dMSE"], color="#2a78d6",
            xerr=[r["dMSE"] - r["ci_lo"], r["ci_hi"] - r["dMSE"]], capsize=3,
            error_kw={"ecolor": "#52514e", "elinewidth": 1.0})
    ax.axvline(0, color="#0b0b0b", linewidth=1)
    ax.axvline(mse_clim - mse_base, color="#eb6834", linestyle="--", linewidth=1.5,
               label="gap: climatology MSE - model MSE")
    ax.set_xlabel("Increase in val MSE when the input is removed (95% bootstrap CI over days)")
    ax.set_title(f"Channel ablation ({args.mode}); intact MSE={mse_base:.4f}, climatology={mse_clim:.4f}")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "ablation.png", dpi=170)
    log(f"saved {out_dir}/ablation.csv, ablation_summary.txt, ablation.png")


if __name__ == "__main__":
    main()
