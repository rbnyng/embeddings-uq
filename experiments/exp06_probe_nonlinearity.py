"""Exp 06 - Does the estimation>representational winner depend on the readout?
Same EO OOD splits, linear vs RBF-random-feature (nonlinear) probe.

Result: the sign flips. Linear -> estimation wins everywhere; RFF -> representational wins
everywhere (including in-distribution). The winner is set by the probe, not the OOD regime.
"""
import _common
from eo_uq import data, splits, probes, ensembles, metrics, io


def run(seed, quick):
    ds = data.load_landcover()
    M = 4 if quick else 5
    ks = [4, 2] if quick else [8, 4, 2]
    schemes = [("random", None)] + [("feature_loo", k) for k in ks]
    records = []
    for probe in ["linear", "rff"]:
        Dcat = probes.design(ds.Xcat, probe, seed=seed)
        for kind, k in schemes:
            folds = splits.make_splits(kind, ds, k=(5 if k is None else k), seed=seed)
            R = ensembles.per_loc_error(probes.oof_predict(Dcat, ds.Y, folds, "reg"), ds.Y, "reg")
            ens = {"repr": ensembles.members_cross(ds.X, list(ds.X), ds.Y, folds, "reg", probe, seed),
                   "boot": ensembles.members_bootstrap(Dcat, ds.Y, folds, M, "reg", seed),
                   "subspace": ensembles.members_subspace(Dcat, ds.Y, folds, M, "reg", seed)}
            for name, mem in ens.items():
                D = ensembles.disagreement(mem, "reg")
                records.append({"probe": probe, "scheme": kind, "k": k,
                                "ship_r2": float(1 - R.mean()), "type": name,
                                "corr_D_R": metrics.corr_DR(D, R), "ause": metrics.ause(D, R)})
    io.write_results("exp06_probe_nonlinearity",
                     {"seed": seed, "task": "land_cover"}, records)


if __name__ == "__main__":
    a = _common.parse_args()
    for s in a.seeds:
        run(s, a.quick)
        print(f"exp06 seed {s} done")
