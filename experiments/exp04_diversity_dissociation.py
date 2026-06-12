"""Exp 04 - Is the estimation>representational gap about diversity TYPE or just AMOUNT?
For each feature set F the deployed model is concat(F) (identical regardless of how members
are generated) -> accuracy AND information held fixed; only the diversity mechanism varies.
Records feed the accuracy/amount-controlled regression in scripts/aggregate.py.
"""
import itertools
import _common
from eo_uq import data, splits, probes, ensembles, metrics, io

EMB = ["AE", "Te", "Sa", "Ge"]


def feature_sets(task):
    pairs = [tuple(c) for c in itertools.combinations(EMB, 2)]
    if task == "clf":
        return [(e,) for e in EMB] + pairs + [tuple(EMB)]
    triples = [tuple(c) for c in itertools.combinations(EMB, 3)]
    return [(e,) for e in EMB] + pairs + triples + [tuple(EMB)]


def run(seed, quick):
    ds = data.load_landcover()
    M = 4 if quick else 6
    records = []
    for task in ["reg", "clf"]:
        target = ds.Y if task == "reg" else ds.ycls
        for cv in (["grid"] if quick else ["random", "grid"]):
            folds = splits.make_splits(cv, ds, k=5 if quick else 8, seed=seed)
            for F in feature_sets(task):
                Dcat = probes.design(_cat(ds, F), "linear", seed=seed)
                R = ensembles.per_loc_error(probes.oof_predict(Dcat, target, folds, task), target, task)
                acc = float(1 - R.mean()) if task == "reg" else None
                ens = {"boot": ensembles.members_bootstrap(Dcat, target, folds, M, task, seed),
                       "subspace": ensembles.members_subspace(Dcat, target, folds, M, task, seed)}
                if len(F) >= 2:
                    ens["repr"] = ensembles.members_cross(ds.X, list(F), target, folds, task, "linear", seed)
                for name, mem in ens.items():
                    D = ensembles.disagreement(mem, task)
                    records.append({"task": task, "cv": cv, "F": "+".join(F), "nF": len(F),
                                    "type": name, "acc": acc, "rho_bar": ensembles.rho_bar(mem, target, task),
                                    "corr_D_R": metrics.corr_DR(D, R), "ause": metrics.ause(D, R)})
    io.write_results("exp04_diversity_dissociation",
                     {"seed": seed, "task": "land_cover", "probe": "linear"}, records)


def _cat(ds, F):
    import numpy as np
    return np.hstack([ds.X[e] for e in F])


if __name__ == "__main__":
    a = _common.parse_args()
    for s in a.seeds:
        run(s, a.quick)
        print(f"exp04 seed {s} done")
