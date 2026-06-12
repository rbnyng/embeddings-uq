"""Cross-validation / OOD split generators. Each returns a list of (train_idx, test_idx)
giving every point exactly one out-of-fold prediction.

- random      : i.i.d. KFold (in-distribution reference)
- grid        : geographic block CV — 5deg cells greedily balanced into k folds (no spatial leakage)
- spatial_loo : leave-one-cluster-out on the sphere (geographic extrapolation; severity knob = k)
- feature_loo : leave-one-cluster-out in embedding space (representation extrapolation; severity knob = k)
"""
import numpy as np
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans


def sphere_xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def _loo(labels):
    return [(np.where(labels != c)[0], np.where(labels == c)[0]) for c in np.unique(labels)]


def random_kfold(n, k=5, seed=0):
    return list(KFold(k, shuffle=True, random_state=seed).split(np.zeros(n)))


def grid_block_kfold(lat, lon, k=5, seed=0, deg=5):
    """Assign 5deg cells to k folds, greedily balancing point counts -> spatial k-fold CV."""
    cells = (np.floor(lat / deg).astype(int) * 1000 + np.floor(lon / deg).astype(int))
    uniq, cnt = np.unique(cells, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(uniq))
    load = np.zeros(k)
    cell2fold = {}
    for i in order:
        f = int(np.argmin(load))
        cell2fold[uniq[i]] = f
        load[f] += cnt[i]
    fold = np.array([cell2fold[c] for c in cells])
    return [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(k)]


def spatial_loo(lat, lon, k=2, seed=0):
    labels = KMeans(k, n_init=5, random_state=seed).fit_predict(sphere_xyz(lat, lon))
    return _loo(labels)


def feature_loo(Z, k=2, seed=0):
    labels = KMeans(k, n_init=5, random_state=seed).fit_predict(Z)
    return _loo(labels)


def make_splits(kind, ds, k=5, seed=0, Z=None):
    if kind == "random":
        return random_kfold(len(ds.lat), k, seed)
    if kind == "grid":
        return grid_block_kfold(ds.lat, ds.lon, k, seed)
    if kind == "spatial_loo":
        return spatial_loo(ds.lat, ds.lon, k, seed)
    if kind == "feature_loo":
        if Z is None:
            from sklearn.decomposition import PCA
            from scipy.stats import zscore
            Z = PCA(50, random_state=seed).fit_transform(zscore(ds.Xcat, axis=0))
        return feature_loo(Z, k, seed)
    raise ValueError(kind)
