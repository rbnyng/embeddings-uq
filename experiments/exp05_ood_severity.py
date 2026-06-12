"""Exp 05 - Disagreement-UQ across an OOD-severity gradient (linear probe).
Leave-one-cluster-out at decreasing k (= larger held-out regions = harder extrapolation),
both geographically (sphere) and in embedding space. Land cover, ridge.

Result: with a linear probe, estimation (bootstrap/subspace) beats representational at every
severity; no reversal (the gap is largest at the most extreme OOD).
"""
import _common
from eo_uq import data, splits, probes, ensembles, metrics, io


def schemes(quick):
    ks = [4, 2] if quick else [8, 4, 2]
    return [("random", None)] + [("spatial_loo", k) for k in ks] + [("feature_loo", k) for k in ks]


def run(seed, quick):
    ds = data.load_landcover()
    Dcat = probes.design(ds.Xcat, "linear")
    M = 4 if quick else 6
    records = []
    for kind, k in schemes(quick):
        folds = splits.make_splits(kind, ds, k=(5 if k is None else k), seed=seed)
        R = ensembles.per_loc_error(probes.oof_predict(Dcat, ds.Y, folds, "reg"), ds.Y, "reg")
        ens = {"repr": ensembles.members_cross(ds.X, list(ds.X), ds.Y, folds, "reg", "linear", seed),
               "boot": ensembles.members_bootstrap(Dcat, ds.Y, folds, M, "reg", seed),
               "subspace": ensembles.members_subspace(Dcat, ds.Y, folds, M, "reg", seed)}
        for name, mem in ens.items():
            D = ensembles.disagreement(mem, "reg")
            records.append({"scheme": kind, "k": k, "ship_r2": float(1 - R.mean()),
                            "type": name, "rho_bar": ensembles.rho_bar(mem, ds.Y, "reg"),
                            "corr_D_R": metrics.corr_DR(D, R), "ause": metrics.ause(D, R)})
    io.write_results("exp05_ood_severity",
                     {"seed": seed, "task": "land_cover", "probe": "linear"}, records)


if __name__ == "__main__":
    a = _common.parse_args()
    for s in a.seeds:
        run(s, a.quick)
        print(f"exp05 seed {s} done")
