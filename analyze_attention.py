"""
Extract and aggregate attention weights from the two attention gates in
PRAfricaDustRouteMeteoNet, on the val split, using a saved checkpoint.

Gate 1 (per-channel space-time gate, inside RouteMeteoEncoder):
    one learnable token per meteo channel attends over that channel's
    space-time patches -> shows WHERE in the domain / WHEN in the T_in-day
    window the model focuses, per variable.

Gate 2 (fusion gate, pr_to_fused):
    the PR token attends over [dust_source_summary, route_channel_summaries...]
    -> shows WHICH source/variable matters most for the final prediction.

This mirrors infer.py's data pipeline exactly, but calls the model with
return_attn=True and aggregates the attention maps instead of (only) MSE.
Heavy (loads full ERA5/CAMS) -- run this on the HPC the same way you run
infer.py, then scp the two output files to your local machine and plot
with plot_attention.py.

Usage:
    python analyze_attention.py --checkpoint outputs/run_3_stations_/best.pt \
        --config config_hpc.yaml --out_dir outputs/run_3_stations_/attention
    python analyze_attention.py --checkpoint ... --config ... --n_batches 20   # quick test yada
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from pr_VIT_dustmeteo import PRAfricaDustRouteMeteoNet
from train_main import (
    load_config, load_all_files, load_norm_stats, channel_index, crop_dust_lat,
    crop_area, build_route_dataset, build_dust_dataset,
    load_station_targets, PRLazyDataset, make_split, apply_split_override, TargetTransform, unpack_batch,
)
from dust_class_task import sync_cfg_from_ckpt, is_dust_task, dust_label_series, seasonal_base, sigmoid, report


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--config",     default="config_hpc.yaml")
    parser.add_argument("--n_batches",  type=int, default=0,
                        help="Number of val batches to run (0 = all)")
    parser.add_argument("--out_dir",    default="attention_out",
                        help="Directory to save fusion_weights.csv and route_attention.npz")
    parser.add_argument("--high_q", type=float, default=0.90,
                        help="Val samples with observed AOD >= this quantile form the HIGH-AOD group")
    parser.add_argument("--low_q",  type=float, default=0.50,
                        help="Val samples with observed AOD <= this quantile form the LOW-AOD group")
    parser.add_argument("--infer_csv", default="infer.csv",
                        help="Also write the predictions in the same format as infer.py (date, pred, target, cams_*; plus pred_/target_ "
                             "columns when the model has several outputs). A bare name is created inside --out_dir; '' turns it off.")
    parser.add_argument("--n_folds",  type=int, default=None, help="Split: number of time blocks (default: split.json next to the checkpoint, else config)")
    parser.add_argument("--val_fold", type=int, default=None, help="Split: which block is the val set")
    parser.add_argument("--per_day", action="store_true",
                        help="Also save route_attention_per_day.npz: each val day's [Tp] time profile per channel (to split by aerosol type)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    apply_split_override(cfg, args.n_folds, args.val_fold, args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    # ── Load checkpoint (mirrors infer.py) ─────────────────────────────────
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    route_channel_names = ckpt["route_channel_names"]
    sync_cfg_from_ckpt(cfg, ckpt, log)            # same network + same dust rule as in training
    TASK_CLS = is_dust_task(cfg)                  # dust yes/no: groups = dust / no-dust days, outputs = probabilities
    inference_station = ckpt.get("inference_station", cfg["inference_station"])
    station_names = ckpt.get("station_names", [inference_station])
    log(f"ckpt epoch={ckpt['epoch']}  val_loss={ckpt['val_loss']:.6f}  "
        f"inference_station={inference_station!r}")

    primary_cfg = next(s for s in cfg["stations"] if s["name"] == inference_station)

    # ── Data pipeline (identical to infer.py / train_main.py) ─────────────
    ERA5_DIR = Path(cfg["era5_dir"])
    CAMS_DIR = Path(cfg["cams_dir"])
    chunks   = {"time": cfg["chunk_time"]}
    T_STEP   = cfg["t_step_hours"]

    log("loading ERA5 PL ...")
    ds_pl = load_all_files(ERA5_DIR, cfg["pattern_era5_pl"], chunks=chunks)
    log("loading ERA5 SL ...")
    ds_sl = load_all_files(ERA5_DIR, cfg["pattern_era5_sl"], chunks=chunks)
    log("loading CAMS ...")
    ds_cams = load_all_files(CAMS_DIR, cfg["pattern_cams"], chunks=chunks)

    ds_pl_route    = crop_area(ds_pl,   cfg["area_route"])
    ds_sl_route    = crop_area(ds_sl,   cfg["area_route"])
    ds_cams_africa = crop_area(ds_cams, cfg["area_africa"])

    route_da = build_route_dataset(ds_pl_route, ds_sl_route)
    dust_da  = build_dust_dataset(ds_cams_africa)

    _, py, px = tuple(cfg["route_patch_size"])
    H_trim = (route_da.shape[2] // py) * py
    W_trim = (route_da.shape[3] // px) * px
    if H_trim != route_da.shape[2] or W_trim != route_da.shape[3]:
        route_da = route_da.isel(latitude=slice(0, H_trim), longitude=slice(0, W_trim))

    all_times    = pd.DatetimeIndex(route_da.time.values)
    target_times = all_times[all_times.hour % T_STEP == 0]
    route_da = route_da.sel(time=target_times)
    dust_da  = dust_da.sel(time=target_times)
    times    = route_da.time.values

    targets = dust_label_series(primary_cfg, cfg) if TASK_CLS else load_station_targets(primary_cfg, default_agg=cfg.get("target_agg", "median"))

    dust_da, dust_rows = crop_dust_lat(dust_da, (ckpt.get("config") or {}).get("dust_lat_range"))   # same Africa rows as in training
    route_mean, route_std, dust_mean, dust_std = load_norm_stats(cfg["norm_stats_path"])

    full_dataset = PRLazyDataset(
        route_da, dust_da, targets, times,
        cfg["t_in"], cfg["t_dust"],
        route_mean, route_std, dust_mean, dust_std,
        memmap_dir=cfg.get("memmap_dir"),
        station_name=inference_station,
        norm_eps=cfg["norm_eps"], dust_offset=cfg["dust_offset"], dust_rows=dust_rows, channel_idx=channel_index(list(route_da.coords["channel"].values), route_channel_names), z_clip=float(cfg.get("z_clip", 0) or 0), drop_nan=bool(cfg.get("drop_nan_inputs", False)), nan_cache=(Path(cfg["memmap_dir"]).name if cfg.get("memmap_dir") else None),
    )

    train_idx, val_idx, _ = make_split(full_dataset.sample_dates, cfg)
    val_ds  = Subset(full_dataset, val_idx)
    log(f"split: total={len(full_dataset)}  train={len(train_idx)}  val={len(val_ds)}  "
        f"(n_folds={cfg.get('n_folds')} val_fold={cfg.get('val_fold')})")

    USE_DOY = bool((ckpt.get("config") or {}).get("use_doy", cfg.get("use_doy", False)))
    full_dataset.set_use_doy(USE_DOY)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)

    # ── Build model and load weights ───────────────────────────────────────
    model = PRAfricaDustRouteMeteoNet(
        route_channel_names=route_channel_names,
        station_names=station_names,
        route_patch_size=tuple(cfg["route_patch_size"]),
        embed_dim=cfg["embed_dim"],
        num_heads_space=cfg["num_heads_space"],
        num_heads_fusion=cfg["num_heads_fusion"],
        dropout=cfg["dropout"],
        out_dim=cfg["out_dim"],
        T_in=cfg["t_in"],
        H_route=route_da.shape[2],
        W_route=route_da.shape[3],
        use_doy=USE_DOY,
        fusion=(ckpt.get("config") or {}).get("fusion", cfg.get("fusion", "attn")),
        concat_dim=int((ckpt.get("config") or {}).get("concat_dim", cfg.get("concat_dim", 8))),
        dust_encoder=(ckpt.get('config') or {}).get('dust_encoder', cfg.get('dust_encoder', 'cnn')),
        dust_patch_size=tuple((ckpt.get('config') or {}).get('dust_patch_size', cfg.get('dust_patch_size', [1, 6, 7]))),
        T_dust=cfg['t_dust'], H_dust=dust_da.shape[2], W_dust=dust_da.shape[3],
        mix_layers=int((ckpt.get('config') or {}).get('mix_layers', cfg.get('mix_layers', 0))),
    ).to(device)

    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    if unexpected:
        log(f"ignored keys not in model: {unexpected}")
    if missing:
        log(f"missing keys (will use random init): {missing}")
    model.eval()
    tf = TargetTransform.from_dict(ckpt.get("target_tf"))      # identity for runs trained without a target transform
    log("model loaded — starting attention extraction")

    # ── Collect dates for each val sample (mirrors infer.py) ──────────────
    T_IN = cfg["t_in"]
    val_dates = [
        pd.Timestamp(times[full_dataset.samples[val_idx[k]][0] + T_IN - 1]).normalize()
        for k in range(len(val_ds))
    ]

    # ── High / low observed-AOD groups (for conditional Gate-1 attention) ──
    # The all-sample average smears dust events together with clean days. Splitting by the
    # OBSERVED target lets us ask whether attention differs (e.g. follows a route) on high-AOD
    # days. Thresholds come from the val targets only, so no extra data loading.
    val_targets = np.array([np.atleast_1d(full_dataset.samples[val_idx[k]][1])[0] for k in range(len(val_ds))])
    if TASK_CLS:                                       # dust task: "high" = dust days (label 1), "low" = no-dust days (label 0)
        thr_hi, thr_lo = 1.0, 0.0
        group = (val_targets >= 0.5).astype(int)
        n_hi, n_lo = int((group == 1).sum()), int((group == 0).sum())
        log(f"dust groups: high = dust days n={n_hi}  |  low = no-dust days n={n_lo}")
    else:
        thr_hi = np.quantile(val_targets, args.high_q)
        thr_lo = np.quantile(val_targets, args.low_q)
        group = np.full(len(val_ds), -1, dtype=int)      # 1 = high AOD, 0 = low AOD, -1 = neither
        group[val_targets <= thr_lo] = 0
        group[val_targets >= thr_hi] = 1
        n_hi, n_lo = int((group == 1).sum()), int((group == 0).sum())
        log(f"AOD groups: high (>= {thr_hi:.3f}, q={args.high_q}) n={n_hi}  |  "
            f"low (<= {thr_lo:.3f}, q={args.low_q}) n={n_lo}")

    fusion_token_names = None
    fusion_rows = []          # one row per sample: date, pred, target, <token weights...>
    infer_rows = []           # same samples in infer.py's CSV format (+ the CAMS dust input means)
    extra_p, extra_t = [], []

    # Running sums for the Gate-1 (per-channel space-time) attention, so we
    # never hold [N, Tp, Hp, Wp] per channel in memory at once — only the
    # aggregated mean pattern, which is what's actually useful to plot.
    spatial_sum  = {}   # ch -> [Hp, Wp]     running sum (mean over T per sample, summed over samples)
    temporal_sum = {}   # ch -> [Tp]         running sum (mean over H,W per sample, summed over samples)
    joint_sum    = {}   # ch -> [Tp, Hp, Wp] running sum, summed over samples (no marginalizing) --
                         # this is what lets you ask "which patch, at which time" -- tiny (Tp*Hp*Wp
                         # per channel, ~6k floats), no OOM risk even for all 48 channels at once.
    joint_hi = {}       # ch -> [Tp, Hp, Wp] running sum over HIGH-AOD samples
    joint_lo = {}       # ch -> [Tp, Hp, Wp] running sum over LOW-AOD samples
    n_seen = 0
    per_day_temporal = {}   # ch -> list of [B, Tp] (mean over H,W, ONE ROW PER VAL DAY) -- lets you split the time profile by aerosol type
    n_hi_seen = n_lo_seen = 0
    Tp = Hp = Wp = None

    limit = args.n_batches if args.n_batches > 0 else len(val_loader)

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            if batch_idx >= limit:
                break

            x_route, x_dust, y, doy, _ = unpack_batch(batch, USE_DOY)
            x_route = x_route.to(device)
            x_dust  = x_dust.to(device)

            y_hat, attn_route, attn_fusion, meta = model(
                x_dust, x_route, station=inference_station, return_attn=True,
                doy=None if doy is None else doy.to(device)
            )
            preds = y_hat.squeeze(-1).cpu().numpy()
            tgts  = y.numpy()
            bs = len(preds)
            _s0 = batch_idx * cfg["batch_size"]
            if not tf.identity:                                  # report predictions in AOD units (targets are raw AOD)
                preds = tf.inverse(val_dates[_s0 : _s0 + bs], preds)
            if TASK_CLS:
                preds = sigmoid(preds)                           # logit -> dust probability (saved as "pred"; "target" = 0/1 label)
            if preds.ndim > 1:                                   # several outputs: the first one
                extra_p.append(preds); extra_t.append(tgts)
                preds, tgts = preds[:, 0], tgts[:, 0]
            _cams = (x_dust.cpu() * dust_std + dust_mean).mean(dim=(1, 3, 4)).numpy()   # mean CAMS [total, dust] of the input
            for _k in range(bs):
                infer_rows.append({"date": val_dates[_s0 + _k].date(), "pred": float(preds[_k]), "target": float(tgts[_k]),
                                   "cams_total_aod": float(_cams[_k, 0]), "cams_dust_aod": float(_cams[_k, 1])})

            if fusion_token_names is None:
                fusion_token_names = meta["fusion_token_names"]
                Tp, Hp, Wp = meta["meta_route"]["Tp"], meta["meta_route"]["Hp"], meta["meta_route"]["Wp"]
                for ch in route_channel_names:
                    spatial_sum[ch]  = np.zeros((Hp, Wp), dtype=np.float64)
                    temporal_sum[ch] = np.zeros((Tp,), dtype=np.float64)
                    joint_sum[ch]    = np.zeros((Tp, Hp, Wp), dtype=np.float64)
                    joint_hi[ch]     = np.zeros((Tp, Hp, Wp), dtype=np.float64)
                    joint_lo[ch]     = np.zeros((Tp, Hp, Wp), dtype=np.float64)
                log(f"Gate 1 grid: Tp={Tp} Hp={Hp} Wp={Wp}  |  Gate 2 tokens: {fusion_token_names}")

            # -- Gate 2: fusion weights, kept per-sample (small: N x (1+C_r)) --
            fw = attn_fusion.squeeze(1).cpu().numpy() if attn_fusion is not None else None   # [B, 1+C_r]; None for fusion="concat"
            start = batch_idx * cfg["batch_size"]
            for k in range(bs):
                row = {
                    "date":   val_dates[start + k].date(),
                    "pred":   float(preds[k]),
                    "target": float(tgts[k]),
                }
                if fw is not None:
                    row.update({name: float(fw[k, i]) for i, name in enumerate(fusion_token_names)})
                fusion_rows.append(row)

            # -- Gate 1: per-channel space-time attention, accumulated as running mean --
            g = group[start:start + bs]                 # AOD group of each sample in this batch
            n_hi_seen += int((g == 1).sum())
            n_lo_seen += int((g == 0).sum())
            for ch, a in attn_route.items():
                a = a.squeeze(1).cpu().numpy()          # [B, Tp, Hp, Wp]
                if (g == 1).any():
                    joint_hi[ch] += a[g == 1].sum(axis=0)
                if (g == 0).any():
                    joint_lo[ch] += a[g == 0].sum(axis=0)
                spatial_sum[ch]  += a.mean(axis=1).sum(axis=0)          # mean over T, sum over batch
                temporal_sum[ch] += a.mean(axis=(2, 3)).sum(axis=0)     # mean over H,W, sum over batch
                if args.per_day:
                    per_day_temporal.setdefault(ch, []).append(a.mean(axis=(2, 3)).astype(np.float32))
                joint_sum[ch]    += a.sum(axis=0)                       # no marginalizing, sum over batch

            n_seen += bs
            log(f"batch {batch_idx + 1}/{limit}  ({n_seen} samples so far)")

    # ── Save Gate 2 (fusion) weights — per-sample CSV ──────────────────────
    fusion_df = pd.DataFrame(fusion_rows)
    fusion_csv = out_dir / "fusion_weights.csv"
    fusion_df.to_csv(fusion_csv, index=False)
    log(f"saved {fusion_csv}  ({len(fusion_df)} rows)")

    if fusion_token_names and all(n in fusion_df.columns for n in fusion_token_names):
        mean_importance = fusion_df[fusion_token_names].mean().sort_values(ascending=False)
        log("Gate 2 mean attention weight per token (sorted):")
        for name, val in mean_importance.items():
            log(f"    {name:25s} {val:.4f}")
    else:
        log("no Gate 2 attention in this model (fusion=concat): fusion_weights.csv holds only date, pred, target")

    # ── Save Gate 1 (per-channel space-time) aggregated maps — npz ─────────
    npz_path = out_dir / "route_attention.npz"
    save_dict = {
        "channel_names": np.array(route_channel_names),
        "Tp": Tp, "Hp": Hp, "Wp": Wp,
        "n_samples": n_seen,
        "route_patch_size": np.array(cfg["route_patch_size"]),
        "area_route": np.array(cfg["area_route"]),
        "t_step_hours": cfg["t_step_hours"],
        "t_in_days": cfg["t_in_days"],
        "n_high": n_hi_seen, "n_low": n_lo_seen,
        "thr_high": thr_hi, "thr_low": thr_lo,
        "high_q": args.high_q, "low_q": args.low_q,
    }
    for ch in route_channel_names:
        # mean attention over the high-/low-AOD samples (each sums to 1 over t,h,w per sample)
        save_dict[f"joint_high__{ch}"] = (joint_hi[ch] / max(n_hi_seen, 1)).astype(np.float32)
        save_dict[f"joint_low__{ch}"]  = (joint_lo[ch] / max(n_lo_seen, 1)).astype(np.float32)
        save_dict[f"spatial__{ch}"]  = (spatial_sum[ch] / n_seen).astype(np.float32)
        save_dict[f"temporal__{ch}"] = (temporal_sum[ch] / n_seen).astype(np.float32)
        save_dict[f"joint__{ch}"]    = (joint_sum[ch] / n_seen).astype(np.float32)   # [Tp,Hp,Wp] -- which patch, at which time
    np.savez(npz_path, **save_dict)
    if args.per_day:
        pd_path = out_dir / "route_attention_per_day.npz"
        np.savez(pd_path,
                 dates=np.array([str(d.date()) for d in val_dates[:n_seen]]),
                 channel_names=np.array(route_channel_names), t_step_hours=cfg["t_step_hours"],
                 **{f"temporal_day__{ch}": np.concatenate(per_day_temporal[ch], axis=0) for ch in route_channel_names})
        log(f"saved {pd_path}  (per-day time profile, [N, Tp] per channel)")
    log(f"saved {npz_path}  ({len(route_channel_names)} channels, averaged over {n_seen} samples; "
        f"high-AOD n={n_hi_seen}, low-AOD n={n_lo_seen})")

    if args.infer_csv:
        icsv = Path(args.infer_csv) if Path(args.infer_csv).is_absolute() or Path(args.infer_csv).parent != Path(".") else out_dir / args.infer_csv
        idf = pd.DataFrame(infer_rows)
        if extra_p:
            EP, ET = np.concatenate(extra_p), np.concatenate(extra_t)
            names = cfg["stations"][0].get("target_cols") or [f"out{k}" for k in range(EP.shape[1])]
            for k, nm in enumerate(names):
                idf[f"pred_{nm}"], idf[f"target_{nm}"] = EP[:len(idf), k], ET[:len(idf), k]
        idf.to_csv(icsv, index=False)
        if TASK_CLS:
            idf_dates = pd.to_datetime(idf["date"])
            base = seasonal_base(full_dataset, train_idx, idf_dates)
            report(idf.pred.values, idf.target.values, idf_dates, base, int(cfg.get("min_dust_days", 15)), log)
            log(f"saved {icsv}  ({len(idf)} rows; pred = dust probability, target = 0/1 label)")
            log("done")
            return
        mse = float(np.mean((idf.pred - idf.target) ** 2))
        log(f"saved {icsv}  ({len(idf)} rows)   MSE={mse:.4f}  R²={1 - mse / (float(np.var(idf.target)) + 1e-9):.4f}   "
            f"(same format as infer.py, so infer.py is no longer needed for this checkpoint)")

    log("done")


if __name__ == "__main__":
    main()
