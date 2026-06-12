"""Exp 07 - Does the in-distribution estimation>representational result generalise off Earth
observation? UCI regression datasets, encoders of the same rows ({linear, RFF-lo, RFF-hi, Nystroem})
as representational diversity vs bootstrap/subspace as estimation diversity. Random and
leave-one-cluster-out (extrapolation) splits.

Result: in-distribution the EO result replicates (estimation wins); under severe extrapolation
the gap closes (driven by nonlinear-encoder extrapolation, cf. exp06).
"""
import numpy as np
from scipy.stats import zscore, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.kernel_approximation import RBFSampler, Nystroem
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_openml, fetch_california_housing, load_diabetes
import _common
from eo_uq import metrics, io

SPECS = [("cali", None), ("diab", None), ("openml", "kin8nm"), ("openml", "wine-quality-red"),
         ("openml", "cpu_act"), ("openml", "bank8FM"), ("openml", "puma8NH"), ("openml", "house_8L")]
ENC = ["raw", "rff_lo", "rff_hi", "nystroem"]


def load(spec, seed):
    kind, arg = spec
    try:
        if kind == "cali":
            d = fetch_california_housing(); X, y, nm = d.data, d.target, "california"
        elif kind == "diab":
            d = load_diabetes(); X, y, nm = d.data, d.target, "diabetes"
        else:
            d = fetch_openml(name=arg, version=1, as_frame=True, parser="auto"); nm = arg
            df = d.frame.apply(__import__("pandas").to_numeric, errors="coerce")
            tgt = d.target.name if getattr(d.target, "name", None) in df else df.columns[-1]
            y = df[tgt].values; X = df.drop(columns=[tgt]).select_dtypes("number").values
        X, y = np.asarray(X, float), np.asarray(y, float)
        m = np.isfinite(X).all(1) & np.isfinite(y); X, y = X[m], y[m]
        if len(y) < 200 or X.shape[1] < 3 or len(np.unique(y)) < 20:
            return None
        if len(y) > 4000:
            i = np.random.default_rng(seed).choice(len(y), 4000, replace=False); X, y = X[i], y[i]
        return nm, X, y
    except Exception:
        return None


def encoders(Xs, seed):
    g = 1.0 / (np.median(((Xs[np.random.default_rng(seed).choice(len(Xs), min(400, len(Xs)), False)][:, None]
                           - Xs[np.random.default_rng(seed + 1).choice(len(Xs), min(400, len(Xs)), False)][None]) ** 2).sum(-1)) + 1e-9)
    E = {"raw": Xs,
         "rff_lo": RBFSampler(gamma=g / 4, n_components=80, random_state=seed).fit_transform(Xs),
         "rff_hi": RBFSampler(gamma=g * 4, n_components=80, random_state=seed + 1).fit_transform(Xs),
         "nystroem": Nystroem(kernel="rbf", gamma=g, n_components=80, random_state=seed + 2).fit_transform(Xs)}
    return {k: StandardScaler().fit_transform(v) for k, v in E.items()}


def folds_of(Xs, scheme, seed):
    if scheme == "random":
        return list(KFold(5, shuffle=True, random_state=seed).split(Xs))
    lab = KMeans(5, n_init=10, random_state=seed).fit_predict(Xs)
    return [(np.where(lab != c)[0], np.where(lab == c)[0]) for c in range(5)]


def oof(M, y, folds, boot=None, cols=None):
    P = np.zeros(len(y))
    for fi, (tr, te) in enumerate(folds):
        Xt = M[tr][:, cols] if cols is not None else M[tr]
        Xq = M[te][:, cols] if cols is not None else M[te]; yt = y[tr]
        if boot is not None:
            r = np.random.default_rng(1000 * boot + fi).integers(0, len(tr), len(tr)); Xt, yt = Xt[r], yt[r]
        P[te] = Ridge(1.0).fit(Xt, yt).predict(Xq)
    return P


def run(seed, quick):
    specs = SPECS[:4] if quick else SPECS
    records = []
    for spec in specs:
        r = load(spec, seed)
        if not r:
            continue
        nm, X, y = r
        Xs = StandardScaler().fit_transform(X)
        if Xs.shape[1] > 50:
            Xs = PCA(50, random_state=seed).fit_transform(Xs)
        E = encoders(Xs, seed); M = 5
        Fsets = [(e,) for e in ENC] + [("raw", e) for e in ENC if e != "raw"] + [tuple(ENC)]
        for scheme in ["random", "cluster"]:
            fl = folds_of(Xs, scheme, seed)
            single = {e: oof(E[e], y, fl) for e in ENC}
            for F in Fsets:
                Mt = np.hstack([E[e] for e in F]); Rd = (oof(Mt, y, fl) - y) ** 2
                acc = float(1 - Rd.mean() / y.var()); nc = Mt.shape[1]
                ens = {"boot": [oof(Mt, y, fl, boot=b) for b in range(M)],
                       "subspace": [oof(Mt, y, fl, cols=np.random.default_rng(b).permutation(nc)[:max(2, nc // 2)]) for b in range(M)]}
                if len(F) >= 2:
                    ens["repr"] = [single[e] for e in F]
                for ty, mem in ens.items():
                    S = np.stack(mem, 0); D = S.var(0)
                    es = [(m - y) ** 2 for m in mem]
                    rb = float(np.mean([spearmanr(es[i], es[j]).correlation for i in range(len(es)) for j in range(i + 1, len(es))]))
                    records.append({"ds": nm, "scheme": scheme, "F": "+".join(F), "nF": len(F), "type": ty,
                                    "acc": acc, "rho_bar": rb, "corr_D_R": float(spearmanr(D, Rd).correlation),
                                    "ause": metrics.ause(D, Rd)})
    io.write_results("exp07_uci_generalization", {"seed": seed}, records)


if __name__ == "__main__":
    a = _common.parse_args()
    for s in a.seeds:
        run(s, a.quick)
        print(f"exp07 seed {s} done")
