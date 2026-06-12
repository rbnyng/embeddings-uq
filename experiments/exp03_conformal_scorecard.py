"""Exp 03 - Mondrian (stratified) split-conformal scorecard on biomass (native Mg/ha).
Ship model = concat-4 ridge; conformity score = |y - yhat|. Only the STRATIFICATION varies:
global | density | cross-4 disagreement | bootstrap-AE sigma. 5-group rotation (train/calib/test
= 3/1/1), random and spatial groups.

Result: all stratifications give valid marginal coverage and restore the per-stratum coverage
that global conformal lacks, but none beats global on average width (heavy-tailed biomass).
"""
import numpy as np
from scipy.stats import zscore
from sklearn.linear_model import Ridge
import _common
from eo_uq import data, metrics, io

ALPHA, B = 0.10, 20


def ridge_fit(Xtr, ytr, Xq):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    return Ridge(1.0).fit((Xtr - mu) / sd, ytr).predict((Xq - mu) / sd)


def groups(ds, kind, seed):
    if kind == "random":
        return np.random.default_rng(seed).integers(0, 5, len(ds.y))
    cells = (np.floor(ds.lat / 5).astype(int) * 1000 + np.floor(ds.lon / 5).astype(int))
    uniq, cnt = np.unique(cells, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(uniq))
    load = np.zeros(5); c2g = {}
    for i in order:
        g = int(np.argmin(load)); c2g[uniq[i]] = g; load[g] += cnt[i]
    return np.array([c2g[c] for c in cells])


def run(seed, quick):
    ds = data.load_biomass()
    y, AE, Xcat = ds.y, ds.X["AE"], ds.Xcat
    dens_all = metrics.knn_density(Xcat, seed=seed)
    records = []
    for kind in (["spatial"] if quick else ["random", "spatial"]):
        g = groups(ds, kind, seed)
        agg = {m: {"cov": [], "w": [], "wmed": [], "ps": []} for m in
               ["global", "density", "cross4", "boot_AE"]}
        for tf in range(5):
            cf = (tf + 1) % 5
            te, cal, tr = np.where(g == tf)[0], np.where(g == cf)[0], np.where((g != tf) & (g != cf))[0]
            q = np.concatenate([cal, te]); nc = len(cal)
            yhat = ridge_fit(Xcat[tr], y[tr], Xcat[q]); sc, st = np.abs(y[cal] - yhat[:nc]), np.abs(y[te] - yhat[nc:])
            sig = {"density": dens_all[q],
                   "cross4": np.stack([ridge_fit(ds.X[n][tr], y[tr], ds.X[n][q]) for n in ds.X], 0).std(0),
                   "boot_AE": np.stack([ridge_fit(*_boot(AE[tr], y[tr], b, seed), AE[q]) for b in range(B)], 0).std(0)}
            for m in agg:
                if m == "global":
                    qh = metrics.conformal_quantile(sc, ALPHA)
                    agg[m]["cov"].append(st <= qh); agg[m]["w"].append(np.full(len(te), 2 * qh)); agg[m]["wmed"].append(2 * qh)
                else:
                    r = metrics.mondrian_conformal(sig[m][:nc], sc, sig[m][nc:], st, ALPHA)
                    agg[m]["cov"].append(np.array([r["coverage"]] * len(te)))
                    agg[m]["w"].append(np.array([r["mean_width"]])); agg[m]["wmed"].append(r["median_width"])
                    agg[m]["ps"].append(r["per_stratum_coverage"])
        for m, a in agg.items():
            records.append({"split": kind, "stratification": m,
                            "coverage": float(np.concatenate(a["cov"]).mean()),
                            "mean_width": float(np.mean(np.concatenate(a["w"]))),
                            "median_width": float(np.mean(a["wmed"]))})
    io.write_results("exp03_conformal_scorecard", {"seed": seed, "task": "biomass", "alpha": ALPHA}, records)


def _boot(X, y, b, seed):
    r = np.random.default_rng(1000 * b + seed).integers(0, len(X), len(X))
    return X[r], y[r]


if __name__ == "__main__":
    a = _common.parse_args()
    for s in a.seeds:
        run(s, a.quick)
        print(f"exp03 seed {s} done")
