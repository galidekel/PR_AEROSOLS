"""
Map AERONET (AOD500, Angstrom exponent 440-1020) -> aerosol type, with the labels taken from the CSJ in-situ instrument.

In-situ labels (days with both instruments):
    dust   Bs >= 35 Mm^-1 and AAE_PM10 >= 1.5
    salt   (not dust) blue PM10 absorption < 1 Mm^-1 and coarse fraction (PM10-PM1)/PM10 >= 0.7   (proxy: coarse + non-absorbing)
    fine   (not dust/salt) coarse fraction < 0.5                                                   (fine-dominated: smoke / pollution)
    mixed  everything else (dropped from the fit)
Days with no absorption / PM1 scattering (instrument not running) are removed first.
A shallow decision tree on (AOD500, AE) learns the AERONET-only rule; scored with leave-one-year-out CV (days are autocorrelated).

Usage: python aeronet_to_aerosol_type.py [--depth 3] [--no-show]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.tree import DecisionTreeClassifier, export_text

import train_main as tm

p = argparse.ArgumentParser()
p.add_argument("--depth", type=int, default=3)
p.add_argument("--no-show", action="store_true")
a = p.parse_args()

XLSX = "Aerosol optical properties_CSJ (1).xlsx"
AERONET = ("/Users/galidek/Desktop/PR AEROSOLS DATA/OneDrive_2_02-12-2025/AERONET_20040101_20251231_Cape_San_Juan/"
           "20040101_20251231_Cape_San_Juan.tot_lev20")

raw = pd.read_excel(XLSX, header=None); d = raw.iloc[2:].reset_index(drop=True)
num = lambda c: pd.to_numeric(d[c], errors="coerce"); day = lambda c: pd.to_datetime(d[c], errors="coerce").dt.normalize()
S = pd.DataFrame({"date": day(0), "Bs": num(2), "Bs1": num(8)}).dropna(subset=["date"]).drop_duplicates("date").set_index("date")
A = pd.DataFrame({"date": day(14), "AAE": num(19), "BaB": num(15)}).dropna(subset=["date"]).drop_duplicates("date").set_index("date")
A.loc[~A.AAE.between(-1, 4), "AAE"] = np.nan
X = S.join(A, how="left"); X = X[X.Bs > 0]
X["cf"] = (X.Bs - X.Bs1) / X.Bs
n0 = len(X)
X = X.dropna(subset=["AAE", "BaB", "cf"])       # drop days where the absorption / PM1 instrument was not running
print(f"in-situ days: {n0} -> {len(X)} after dropping days with no absorption or PM1 scattering")
dust = (X.Bs >= 35) & (X.AAE >= 1.5)
salt = (X.BaB < 1) & (X.cf >= 0.7) & ~dust
fine = (X.cf < 0.5) & ~dust & ~salt
X["cls"] = np.select([dust, salt, fine], ["dust", "salt", "fine"], default="mixed")

aer = tm.load_station_targets(dict(name="CSJ", format="tot_lev20", path=AERONET,
                                   target_cols=["AOD_500nm-AOD", "AOD_440nm-AOD", "AOD_1020nm-AOD"]))
aer.columns = ["aod", "t440", "t1020"]
aer["ae"] = -np.log(aer.t440 / aer.t1020) / np.log(440 / 1020)
J = aer[["aod", "ae"]].join(X[["cls"]], how="inner").dropna()
print(f"days with in-situ + AERONET: {len(J)}\n{J.cls.value_counts().to_string()}")
D = J[J.cls != "mixed"]
Xf, y, grp = D[["aod", "ae"]].values, D.cls.values, D.index.year.values

tree = DecisionTreeClassifier(max_depth=a.depth, min_samples_leaf=15, class_weight="balanced", random_state=0)
pred = cross_val_predict(tree, Xf, y, groups=grp, cv=LeaveOneGroupOut())
labs = ["dust", "salt", "fine"]
cm = pd.DataFrame(confusion_matrix(y, pred, labels=labs), index=[f"true {l}" for l in labs], columns=[f"pred {l}" for l in labs])
print(f"\nleave-one-year-out confusion matrix (n={len(D)}):\n{cm.to_string()}")
for i, l in enumerate(labs):
    tp = cm.values[i, i]
    print(f"  {l:5s} recall {tp / cm.values[i].sum():.2f}   precision {tp / max(cm.values[:, i].sum(), 1):.2f}")
print(f"  overall accuracy {np.trace(cm.values) / cm.values.sum():.2f}")

tree.fit(Xf, y)
print("\nrule (fit on all days):\n" + export_text(tree, feature_names=["AOD500", "AE"]))

# decision regions + the days
g_aod, g_ae = np.meshgrid(np.linspace(0.0, 1.5, 400), np.linspace(-0.3, 2.0, 300))
Z = tree.predict(np.c_[g_aod.ravel(), g_ae.ravel()]).reshape(g_aod.shape)
COL = {"dust": "#c0261f", "salt": "#2a78d6", "fine": "#e0a82e", "mixed": "#c8ccd0"}
fig, ax = plt.subplots(figsize=(10, 7.5), constrained_layout=True)
from matplotlib.colors import ListedColormap
codes = np.vectorize({"dust": 0, "salt": 1, "fine": 2}.get)(Z)
ax.pcolormesh(g_aod, g_ae, codes, cmap=ListedColormap([COL["dust"], COL["salt"], COL["fine"]]), alpha=0.25, shading="auto", zorder=0)
ax.contour(g_aod, g_ae, codes, levels=[0.5, 1.5], colors="k", linewidths=1.2, zorder=1)     # rule boundaries
for l in ["mixed", "fine", "salt", "dust"]:
    g = J[J.cls == l]
    ax.scatter(g.aod, g.ae, s=14, color=COL[l], alpha=0.8, linewidths=0, zorder=2, label=f"{l} (n={len(g)})")
ax.set_xlim(0, 1.5); ax.set_ylim(-0.3, 2.0)
ax.set_xlabel("AERONET AOD 500 nm"); ax.set_ylabel("AERONET Ångström exponent 440-1020")
ax.set_title(f"AERONET -> aerosol type learned from in-situ labels (tree depth {a.depth}, LOYO acc {np.trace(cm.values) / cm.values.sum():.2f})")
ax.legend(frameon=False); ax.grid(alpha=0.3)
fig.savefig("aeronet_to_aerosol_type.png", dpi=140)
print("Saved aeronet_to_aerosol_type.png")

# apply the rule to EVERY AERONET day and save it
full = aer[["aod", "ae"]].dropna()
full["type"] = tree.predict(full[["aod", "ae"]].values)
full.to_csv("aeronet_aerosol_type.csv", index_label="date")
print(f"Saved aeronet_aerosol_type.csv ({len(full)} days)\n{full.type.value_counts().to_string()}")
# apply the SAME rule (fit on Cape San Juan in-situ labels) to the other stations' daily AERONET files.
# Assumes the CSJ-trained AOD500 / AE(440-1020) rule transfers to nearby sites; AE is built the same way (440 and 1020 nm AOD).
OTHERS = {"La_Parguera": "La_Parguera_all_years_lev20_daily.txt", "NEON_GUAN": "NEON_GUAN_all_years_lev20_daily.txt"}
for name, path in OTHERS.items():
    df = pd.read_csv(path, skiprows=5); df.columns = [c.strip() for c in df.columns]
    df["date"] = pd.to_datetime(df["Date(dd:mm:yyyy)"], format="%d:%m:%Y")
    cols = ["AOD_500nm", "AOD_440nm", "AOD_1020nm"]
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").mask(lambda x: x <= 0)
    dd = df.groupby("date")[cols].mean().dropna()
    o = pd.DataFrame({"aod": dd.AOD_500nm, "ae": -np.log(dd.AOD_440nm / dd.AOD_1020nm) / np.log(440 / 1020)}).dropna()
    o["type"] = tree.predict(o[["aod", "ae"]].values)
    o.to_csv(f"aeronet_aerosol_type_{name}.csv", index_label="date")
    print(f"Saved aeronet_aerosol_type_{name}.csv ({len(o)} days)\n{o.type.value_counts().to_string()}")
if not a.no_show:
    plt.show()
