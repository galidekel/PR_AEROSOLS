"""
Shared helpers so infer.py / ablate_channels.py / analyze_attention.py can evaluate a checkpoint trained with
`task: dust_class` (dust yes/no, one logit per day, BCE) EXACTLY the way train_main.py did:

  * same network   : the architecture keys are read from the checkpoint's saved config, not from the yaml
  * same labels    : AERONET rule (train_main.load_dust_flag) with the checkpoint's dust_rule / target_agg
  * same baseline  : training-period dust frequency per day of year (TargetTransform clim) for the Brier skill
  * same metrics   : train_main.cls_metrics (AUC, PR-AUC, Brier, skill vs season frequency; whole val set + seasons)

Runs trained for the AOD regression task are untouched: is_dust_task() is False and the scripts keep their old path.
"""
import numpy as np
import pandas as pd

from train_main import (
    load_dust_flag, TargetTransform, cls_metrics, _auc, SEASONS, SEASON_OF_MONTH,
)

# architecture keys: take them from the checkpoint so inference builds the network that was trained
NET_KEYS = ["embed_dim", "num_heads_space", "num_heads_fusion", "dropout", "out_dim", "route_patch_size",
            "fusion", "concat_dim", "mix_layers", "t_dust_days", "dust_offset_days", "use_doy", "dust_encoder", "dust_patch_size", "z_clip", "drop_nan_inputs"]
# label keys: the rule that defines "dust" must be the one used in training
LABEL_KEYS = ["task", "dust_rule", "target_agg", "min_dust_days"]


def sync_cfg_from_ckpt(cfg, ckpt, log=print):
    """Overwrite architecture + label settings in cfg with the checkpoint's own. Returns the changed keys."""
    cc = ckpt.get("config") or {}
    cfg["norm_eps"] = float(cc.get("norm_eps", 1e-6))     # input scaling of the training run (older checkpoints: 1e-6)
    log(f"input z-score uses std + {cfg['norm_eps']:g} (as this checkpoint was trained)")
    changed = {}
    for k in NET_KEYS + LABEL_KEYS:
        if k in cc and cc[k] != cfg.get(k):
            changed[k] = (cfg.get(k), cc[k])
            cfg[k] = tuple(cc[k]) if k in ("route_patch_size", "dust_patch_size") else cc[k]
    # the dust window actually used in training: the derived step counts saved in the checkpoint (not the *_days keys,
    # which an older train_main did not turn into steps when they were overridden on the command line)
    spd = cfg.get("steps_per_day", 8)
    cfg["t_dust"] = int(cc["t_dust"]) if "t_dust" in cc else int(cfg["t_dust_days"] * spd)
    cfg["dust_offset"] = int(cc.get("dust_offset", 0))     # checkpoints from before this key existed used the window start
    if changed:
        log(f"config differs from the checkpoint -> using the CHECKPOINT's value for: {changed}")
    return changed


def is_dust_task(cfg):
    return cfg.get("task", "aod") == "dust_class"


def dust_label_series(primary_cfg, cfg):
    """{day: 0/1} dust label of the primary station, same as train_main (rule AOD500 > aod_min & AE < ae_max)."""
    rule = cfg.get("dust_rule") or {"aod_min": 0.1545, "ae_max": 0.4605}
    fl = load_dust_flag(primary_cfg, rule, default_agg=cfg.get("target_agg", "median"))
    lab = pd.Series({t: float(v) for t, v in fl.items()}).sort_index()
    print(f"[targets:{primary_cfg['name']}] dust yes/no (AOD500>{rule['aod_min']} & AE<{rule['ae_max']}): "
          f"{len(lab)} labelled days, {int(lab.sum())} dust ({lab.mean() * 100:.1f}%)")
    return lab


def seasonal_base(full, train_idx, val_dates):
    """Training-period dust frequency of each val day's day-of-year (train_main's clim_raw)."""
    tr_dates = [full.sample_dates[i] for i in train_idx]
    tr_raw = [full.samples[i][1] for i in train_idx]
    clim = TargetTransform.fit("none", True, tr_dates, tr_raw).clim
    return clim[pd.DatetimeIndex(val_dates).dayofyear.values - 1]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def report(prob, y, dates, base, min_dust, log=print):
    """Log + return cls_metrics: whole val set and every season."""
    cm = cls_metrics(prob, y, dates, base, min_dust)
    for k in ["all"] + SEASONS:
        r = cm[k]
        if r:
            log(f"  {k:>3s}: n={r['n']:4d} dust={r['n_dust']:3d} ({r['base'] * 100:4.1f}%)  AUC={r['auc']:.3f}  "
                f"PR-AUC={r['ap']:.3f}  Brier={r['brier']:.4f}  skill vs season freq={r['brier_skill']:+.3f}")
    return cm


def season_of(dates):
    return np.array([SEASON_OF_MONTH[m] for m in pd.DatetimeIndex(dates).month])
