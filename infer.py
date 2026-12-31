"""
Inference on the val split using a saved checkpoint.

Usage:
    python infer.py --checkpoint checkpoints/best.pt --config config_hpc.yaml
    python infer.py --checkpoint checkpoints/best.pt --config config_hpc.yaml --n_batches 20
    python infer.py --checkpoint checkpoints/best.pt --config config_hpc.yaml --out results.csv
"""

import argparse
from datetime import datetime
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
from pathlib import Path
from dust_class_task import sync_cfg_from_ckpt, is_dust_task, dust_label_series, seasonal_base, sigmoid, report, season_of


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--config",     default="config_hpc.yaml")
    parser.add_argument("--n_batches",  type=int, default=0,
                        help="Number of batches to run (0 = all val set)")
    parser.add_argument("--out",        default="infer_results.csv",
                        help="Path to save predictions CSV")
    parser.add_argument("--n_folds",  type=int, default=None, help="Split: number of time blocks (default: from split.json next to the checkpoint, else config)")
    parser.add_argument("--val_fold", type=int, default=None, help="Split: which block is the val set")
    args = parser.parse_args()

    cfg = load_config(args.config)
    apply_split_override(cfg, args.n_folds, args.val_fold, args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    # ── Load checkpoint ────────────────────────────────────────────────────────
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    route_channel_names = ckpt["route_channel_names"]
    sync_cfg_from_ckpt(cfg, ckpt, log)            # same network + same dust rule as in training
    TASK_CLS = is_dust_task(cfg)
    inference_station = ckpt.get("inference_station", cfg["inference_station"])
    station_names = ckpt.get("station_names", [inference_station])
    log(f"ckpt epoch={ckpt['epoch']}  val_loss={ckpt['val_loss']:.6f}  "
        f"inference_station={inference_station!r}")

    primary_cfg = next(s for s in cfg["stations"] if s["name"] == inference_station)
    USE_DOY = bool((ckpt.get("config") or {}).get("use_doy", cfg.get("use_doy", False)))
    if USE_DOY:
        log("model uses the day-of-year token")

    # ── Data pipeline (mirrors train_main.py exactly) ─────────────────────────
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

    if TASK_CLS:
        log("task = dust_class: logit -> probability, labels from the AERONET dust rule (as in train_main.py)")
        targets = dust_label_series(primary_cfg, cfg)
    else:
        targets = load_station_targets(primary_cfg, default_agg=cfg.get("target_agg", "median"))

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

    full_dataset.set_use_doy(USE_DOY)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)

    # ── Build model and load weights ───────────────────────────────────────────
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
    tf = TargetTransform.from_dict(ckpt.get("target_tf"))      # identity for runs trained before this option existed
    if not tf.identity:
        log(f"target transform: kind={tf.kind} anomaly={tf.anomaly} -> predictions are converted back to AOD")
    log("model loaded — starting inference")

    # ── Collect dates for each val sample ─────────────────────────────────────
    T_IN = cfg["t_in"]
    val_dates = [
        pd.Timestamp(times[full_dataset.samples[val_idx[k]][0] + T_IN - 1]).normalize()
        for k in range(len(val_ds))
    ]

    # ── Inference ─────────────────────────────────────────────────────────────
    all_preds, all_targets, all_dates = [], [], []
    all_cams_total, all_cams_dust = [], []
    all_extra_p, all_extra_t = [], []
    limit = args.n_batches if args.n_batches > 0 else len(val_loader)

    print(f"\n{'Batch':>5}  {'pred_min':>9} {'pred_max':>9} {'pred_mean':>10} "
          f"{'tgt_min':>8} {'tgt_max':>8} {'tgt_mean':>9}  {'MSE':>8}")
    print("-" * 80)

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            if batch_idx >= limit:
                break

            x_route, x_dust, y, doy, _ = unpack_batch(batch, USE_DOY)
            x_route = x_route.to(device)
            x_dust  = x_dust.to(device)

            y_hat = model(x_dust, x_route, station=inference_station, return_attn=False,
                          doy=None if doy is None else doy.to(device))
            preds = y_hat.squeeze(-1).cpu().numpy()
            tgts  = y.numpy()
            if not tf.identity:
                _s = batch_idx * cfg["batch_size"]
                preds = tf.inverse(val_dates[_s : _s + len(preds)], preds)
            if preds.ndim > 1:                       # several outputs: keep the rest for the CSV, report the first one
                all_extra_p.append(preds); all_extra_t.append(tgts)
                preds, tgts = preds[:, 0], tgts[:, 0]

            # De-normalize the dust input and average over time+space per
            # sample, so we can compare the raw CAMS signal to pred/target.
            x_dust_raw = x_dust.cpu() * dust_std + dust_mean
            cams_mean = x_dust_raw.mean(dim=(1, 3, 4)).numpy()  # [B, 2]
            all_cams_total.append(cams_mean[:, 0])
            all_cams_dust.append(cams_mean[:, 1])

            start = batch_idx * cfg["batch_size"]
            all_dates.extend(val_dates[start : start + len(preds)])

            mse = float((((sigmoid(preds) if TASK_CLS else preds) - tgts) ** 2).mean())      # dust task: Brier of this batch
            print(f"{batch_idx+1:>5}  "
                  f"{preds.min():>9.4f} {preds.max():>9.4f} {preds.mean():>10.4f} "
                  f"{tgts.min():>8.4f} {tgts.max():>8.4f} {tgts.mean():>9.4f}  "
                  f"{mse:>8.4f}")

            all_preds.append(preds)
            all_targets.append(tgts)

    all_preds   = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    all_cams_total = np.concatenate(all_cams_total)
    all_cams_dust  = np.concatenate(all_cams_dust)
    if TASK_CLS:
        # ── Dust yes/no: same scores as the per-epoch validation in train_main.py, plus every season ──────────
        prob = sigmoid(all_preds)
        base = seasonal_base(full_dataset, train_idx, all_dates)
        log(f"inference done — {len(prob)} samples, {int(all_targets.sum())} dust days")
        report(prob, all_targets, all_dates, base, int(cfg.get("min_dust_days", 15)), log)
        out_path = Path(args.out)
        pd.DataFrame({"date": [d.date() for d in all_dates], "logit": all_preds, "prob": prob, "label": all_targets,
                      "season": season_of(all_dates), "season_base_rate": base,
                      "cams_total_aod": all_cams_total, "cams_dust_aod": all_cams_dust}).to_csv(out_path, index=False)
        log(f"saved {out_path}  ({len(prob)} rows)")
        return

    overall_mse  = float(((all_preds - all_targets) ** 2).mean())
    baseline_mse = float(((all_targets - all_targets.mean()) ** 2).mean())
    r2 = 1.0 - overall_mse / (baseline_mse + 1e-9)

    log(f"inference done — {len(all_preds)} samples")
    print("-" * 80)
    log(f"pred  min={all_preds.min():.4f}  max={all_preds.max():.4f}  "
        f"mean={all_preds.mean():.4f}  std={all_preds.std():.4f}")
    log(f"tgt   min={all_targets.min():.4f}  max={all_targets.max():.4f}  "
        f"mean={all_targets.mean():.4f}  std={all_targets.std():.4f}")
    log(f"MSE={overall_mse:.4f}  baseline_MSE={baseline_mse:.4f}  R²={r2:.4f}")

    # ── Save CSV ───────────────────────────────────────────────────────────────
    out_path = Path(args.out)
    out_df = pd.DataFrame({
        "date":             [d.date() for d in all_dates],
        "pred":             all_preds,
        "target":           all_targets,
        "cams_total_aod":   all_cams_total,
        "cams_dust_aod":    all_cams_dust,
    })
    if all_extra_p:                                  # one pred_/target_ column pair per output (output 0 = pred/target)
        EP, ET = np.concatenate(all_extra_p), np.concatenate(all_extra_t)
        names = cfg["stations"][0].get("target_cols") or [f"out{k}" for k in range(EP.shape[1])]
        for k, nm in enumerate(names):
            out_df[f"pred_{nm}"], out_df[f"target_{nm}"] = EP[:, k], ET[:, k]
            mse_k = float(np.mean((EP[:, k] - ET[:, k]) ** 2))
            log(f"{nm}: MSE={mse_k:.5f}  R²={1 - mse_k / (float(np.var(ET[:, k])) + 1e-9):.4f}")
    out_df.to_csv(out_path, index=False)
    log(f"saved {out_path}  ({len(all_preds)} rows)")


if __name__ == "__main__":
    main()
