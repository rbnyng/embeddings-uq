"""Exp 01 - Does cross-embedding disagreement track held-out error, and does it survive
the cheap heterogeneity baselines (Dynamic World entropy, embedding-space density)?

Also verifies the Krogh-Vedelsby ambiguity identity (correctness anchor).
Land cover, ridge probe, random + spatial (grid) CV.
"""
import _common
from eo_uq import data, splits, probes, ensembles, metrics, io


def run(seed, quick):
    ds = data.load_landcover()
    Dcat = probes.design(ds.Xcat, "linear")
    dens = metrics.knn_density(ds.Xcat, seed=seed)
    records = []
    for cv in ["random", "grid"]:
        folds = splits.make_splits(cv, ds, k=5 if quick else 10, seed=seed)
        mem = ensembles.members_cross(ds.X, list(ds.X), ds.Y, folds, "reg", "linear", seed)
        Pdep = probes.oof_predict(Dcat, ds.Y, folds, "reg")
        R = ensembles.per_loc_error(Pdep, ds.Y, "reg")
        D = ensembles.disagreement(mem, "reg")
        records.append({
            "cv": cv,
            "ship_r2": float(1 - R.mean()),
            "ambiguity_gap": metrics.ambiguity_gap(mem, ds.Y, "reg"),
            "corr_D_R": metrics.corr_DR(D, R),
            "corr_entropy_R": metrics.corr_DR(ds.entropy, R),
            "corr_density_R": metrics.corr_DR(dens, R),
            "partial_D_R_entropy": metrics.partial_spearman(D, R, [ds.entropy]),
            "partial_D_R_all": metrics.partial_spearman(D, R, [ds.entropy, dens]),
            "ause_D": metrics.ause(D, R),
        })
    io.write_results("exp01_disagreement_floor",
                     {"seed": seed, "task": "land_cover", "probe": "linear"}, records)


if __name__ == "__main__":
    a = _common.parse_args()
    for s in a.seeds:
        run(s, a.quick)
        print(f"exp01 seed {s} done")
