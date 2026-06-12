"""Exp 02 (headline) - Estimation diversity (bootstrap-of-one-embedding) vs representational
diversity (cross-embedding) as a disagreement-UQ signal, scored against the deployed
concat-4 ship model. Land cover, regression and classification (BALD), random + spatial CV.

Result: bootstrap-of-one dominates cross-embedding across tasks, CV schemes, and OOD severities.
"""
import _common
from eo_uq import data, splits, probes, ensembles, metrics, io


def build(ds, target, task, folds, probe, seed, M):
    Dcat = probes.design(ds.Xcat, probe, seed=seed)
    Dae = probes.design(ds.X["AE"], probe, seed=seed)
    return {
        "cross-4": ensembles.members_cross(ds.X, list(ds.X), target, folds, task, probe, seed),
        "cross-2(AE,Te)": ensembles.members_cross(ds.X, ["AE", "Te"], target, folds, task, probe, seed),
        "boot-AE": ensembles.members_bootstrap(Dae, target, folds, M, task, seed),
        "subspace-AE": ensembles.members_subspace(Dae, target, folds, M, task, seed),
        "boot-concat4": ensembles.members_bootstrap(Dcat, target, folds, M, task, seed),
    }, Dcat


def run(seed, quick):
    ds = data.load_landcover()
    dens = metrics.knn_density(ds.Xcat, seed=seed)
    M = 4 if quick else 6
    records = []
    for task in ["reg", "clf"]:
        target = ds.Y if task == "reg" else ds.ycls
        for cv in ["random", "grid"]:
            folds = splits.make_splits(cv, ds, k=5 if quick else 10, seed=seed)
            ens, Dcat = build(ds, target, task, folds, "linear", seed, M)
            R = ensembles.per_loc_error(probes.oof_predict(Dcat, target, folds, task), target, task)
            for name, mem in ens.items():
                D = ensembles.disagreement(mem, task)
                records.append({
                    "task": task, "cv": cv, "ensemble": name,
                    "rho_bar": ensembles.rho_bar(mem, target, task),
                    "corr_D_R": metrics.corr_DR(D, R),
                    "ause": metrics.ause(D, R),
                    "partial_D_R_density": metrics.partial_spearman(D, R, [dens]),
                })
    io.write_results("exp02_bootstrap_vs_cross",
                     {"seed": seed, "task": "land_cover", "probe": "linear"}, records)


if __name__ == "__main__":
    a = _common.parse_args()
    for s in a.seeds:
        run(s, a.quick)
        print(f"exp02 seed {s} done")
