"""Readout probes and out-of-fold cross-fitting.

A `probe` maps a feature matrix to a design matrix:
  - "linear" : z-scored features (ridge probe -> linear extrapolation)
  - "rff"    : RBF random Fourier features (nonlinear, divergent extrapolation)

`oof_predict` returns out-of-fold predictions (the held-out fold predictions ARE the
conformity scores / disagreement inputs — no separate split needed), with optional
bootstrap resampling or random-subspace masking to build ensemble members.
"""
import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.kernel_approximation import RBFSampler
from scipy.stats import zscore


def _median_gamma(M, seed=0):
    s = M[np.random.default_rng(seed).choice(len(M), min(400, len(M)), replace=False)]
    return 1.0 / (np.median(((s[:, None] - s[None]) ** 2).sum(-1)) + 1e-9)


def design(X, probe="linear", n_rff=512, seed=0):
    Xz = zscore(X, axis=0)
    if probe == "linear":
        return Xz
    if probe == "rff":
        return RBFSampler(gamma=_median_gamma(Xz, seed), n_components=n_rff,
                          random_state=seed).fit_transform(Xz)
    raise ValueError(probe)


def oof_predict(D, target, folds, task="reg", boot_seed=None, cols=None, alpha=1.0):
    """Out-of-fold predictions for design matrix D.
    task='reg' -> Ridge (multi-output); task='clf' -> LogisticRegression predict_proba (N,K)."""
    if task == "reg":
        P = np.zeros_like(target, dtype=float)
        if P.ndim == 1:
            P = P[:, None]
        Y = target if target.ndim == 2 else target[:, None]
    else:
        K = int(target.max()) + 1
        P = np.zeros((len(target), K))
        Y = target

    for fi, (tr, te) in enumerate(folds):
        Xt = D[tr][:, cols] if cols is not None else D[tr]
        Xq = D[te][:, cols] if cols is not None else D[te]
        yt = Y[tr]
        if boot_seed is not None:
            r = np.random.default_rng(1000 * boot_seed + fi).integers(0, len(tr), len(tr))
            Xt, yt = Xt[r], yt[r]
        if task == "reg":
            P[te] = Ridge(alpha=alpha).fit(Xt, yt).predict(Xq).reshape(len(te), -1)
        else:
            clf = LogisticRegression(max_iter=200).fit(Xt, yt)
            P[np.ix_(te, clf.classes_)] = clf.predict_proba(Xq)

    if task == "clf":
        P = P / np.clip(P.sum(1, keepdims=True), 1e-9, None)
    return P
