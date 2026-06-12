"""Ensemble member construction and disagreement.

Two diversity families:
  representational : members are probes on DIFFERENT frozen embeddings (cross-embedding)
  estimation       : members are bootstrap resamples / random subspaces of ONE feature set

Disagreement D(l):
  reg : variance of member predictions around their mean (mean over outputs)
  clf : mutual information / BALD = H(mean_m p_m) - mean_m H(p_m)
"""
import numpy as np
from scipy.stats import spearmanr

from .probes import design, oof_predict


def members_cross(X_by_emb, names, target, folds, task="reg", probe="linear", seed=0):
    """Representational diversity: one probe per embedding."""
    return [oof_predict(design(X_by_emb[n], probe, seed=seed), target, folds, task) for n in names]


def members_bootstrap(Dcat, target, folds, M, task="reg", seed=0):
    """Estimation diversity: M bootstrap resamples of one (concatenated) feature set."""
    return [oof_predict(Dcat, target, folds, task, boot_seed=seed * 100 + m) for m in range(M)]


def members_subspace(Dcat, target, folds, M, task="reg", seed=0):
    """Estimation diversity: M random half-subspaces of one feature set."""
    nc = Dcat.shape[1]
    return [oof_predict(Dcat, target, folds, task,
                        cols=np.random.default_rng(seed * 100 + m).permutation(nc)[:max(2, nc // 2)])
            for m in range(M)]


def _entropy(p):
    p = np.clip(p, 1e-12, 1.0)
    return -(p * np.log(p)).sum(1)


def disagreement(members, task="reg"):
    S = np.stack(members, 0)
    if task == "reg":
        return ((S - S.mean(0)) ** 2).mean(2).mean(0)
    return _entropy(S.mean(0)) - np.mean([_entropy(m) for m in members], 0)


def per_loc_error(pred, target, task="reg"):
    if task == "reg":
        Y = target if target.ndim == 2 else target[:, None]
        return ((pred - Y) ** 2).mean(1)
    oh = np.eye(pred.shape[1])[target]
    return ((pred - oh) ** 2).sum(1)   # Brier


def rho_bar(members, target, task="reg"):
    """Mean pairwise Spearman of member error vectors = diversity AMOUNT (high = redundant)."""
    es = [per_loc_error(m, target, task) for m in members]
    return float(np.mean([spearmanr(es[i], es[j]).correlation
                          for i in range(len(es)) for j in range(i + 1, len(es))]))
