"""UQ-quality metrics, the ambiguity-identity correctness anchor, and Mondrian conformal."""
import numpy as np
from scipy.stats import spearmanr, rankdata
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from .ensembles import per_loc_error


def corr_DR(D, R):
    return float(spearmanr(D, R).correlation)


def ause(unc, err):
    """Area under the sparsification-error curve, normalised: 0 = oracle, 1 = random (lower better)."""
    n = len(err)
    f = np.linspace(0, 0.95, 96)
    cu = np.array([err[np.argsort(-unc)[int(t * n):]].mean() for t in f])
    co = np.array([err[np.argsort(-err)[int(t * n):]].mean() for t in f])
    den = np.trapezoid(np.full_like(f, err.mean()) - co, f)
    return float(np.trapezoid(cu - co, f) / den) if abs(den) > 1e-12 else np.nan


def partial_spearman(x, y, covs):
    """Partial Spearman of x,y controlling for covariates (rank-residualised)."""
    covs = [covs] if np.ndim(covs[0]) == 0 else list(covs)
    Rm = np.column_stack([np.ones(len(x))] + [rankdata(c) for c in covs])
    rx, ry = rankdata(x), rankdata(y)
    ex = rx - Rm @ np.linalg.lstsq(Rm, rx, rcond=None)[0]
    ey = ry - Rm @ np.linalg.lstsq(Rm, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def knn_density(Xcat, k=10, n_pca=50, seed=0):
    """Mean distance to k nearest neighbours in PCA space (input-novelty / OOD proxy)."""
    from scipy.stats import zscore
    Z = PCA(n_pca, random_state=seed).fit_transform(zscore(Xcat, axis=0))
    dist, _ = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
    return dist[:, 1:].mean(1)


def ambiguity_gap(members, target, task="reg"):
    """Krogh-Vedelsby identity: mean_member_error - averaging_ensemble_error - disagreement == 0.
    Returns max abs residual; should be ~1e-12 for the averaging (equal-weight) regression ensemble."""
    from .ensembles import disagreement
    S = np.stack(members, 0)
    mme = np.mean([per_loc_error(m, target, task) for m in members], 0)
    R_avg = per_loc_error(S.mean(0), target, task)
    return float(np.abs((mme - R_avg) - disagreement(members, task)).max())


def conformal_quantile(scores, alpha):
    n = len(scores)
    lvl = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, lvl, method="higher"))


def mondrian_conformal(signal_cal, score_cal, signal_test, score_test, alpha=0.1, n_strata=5):
    """Stratified split-conformal: bin by `signal`, per-stratum quantile of |y-yhat|.
    Returns marginal coverage, mean/median interval width, and per-stratum coverage."""
    edges = np.quantile(signal_cal, np.linspace(0, 1, n_strata + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    bc = np.clip(np.digitize(signal_cal, edges[1:-1]), 0, n_strata - 1)
    bt = np.clip(np.digitize(signal_test, edges[1:-1]), 0, n_strata - 1)
    qh = np.array([conformal_quantile(score_cal[bc == b], alpha) if (bc == b).sum() else np.nan
                   for b in range(n_strata)])
    width = 2 * qh[bt]
    covered = score_test <= qh[bt]
    return {"coverage": float(covered.mean()), "mean_width": float(np.nanmean(width)),
            "median_width": float(np.nanmedian(width)),
            "per_stratum_coverage": [float(covered[bt == b].mean()) if (bt == b).sum() else None
                                     for b in range(n_strata)]}
