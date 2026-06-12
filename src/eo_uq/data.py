"""Data loading: id-joined frozen embeddings + targets, for the two EO tasks.

Land cover  : predict the 9 Dynamic World class fractions (z-scored) / dominant class.
Biomass     : predict above-ground biomass (Mg/ha, native units).

Returns a `Dataset` with per-embedding feature matrices aligned on a common id index,
so cross-embedding fusion and disagreement are well defined point-by-point.
"""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy.stats import zscore

from . import config


@dataclass
class Dataset:
    task: str
    X: dict                       # embedding name -> (N, d) feature matrix
    lat: np.ndarray
    lon: np.ndarray
    ids: np.ndarray
    Y: np.ndarray = None          # land cover: (N, 9) z-scored fractions
    ycls: np.ndarray = None       # land cover: (N,) dominant class index
    entropy: np.ndarray = None    # land cover: (N,) DW class-mixture entropy (baseline)
    y: np.ndarray = None          # biomass: (N,) Mg/ha
    meta: dict = field(default_factory=dict)

    @property
    def Xcat(self):
        return np.hstack([self.X[k] for k in self.X])


def _read(path):
    df = pd.read_csv(path)
    if "index" in df.columns and "id" not in df.columns:
        df = df.rename(columns={"index": "id"})
    return df


def _emb_frame(name, task):
    df = _read(config.embedding_csv(name, task))
    cols = [c for c in df.columns if c.startswith("emb_")]
    ren = {c: f"{name}__{c}" for c in cols}
    return df.rename(columns=ren)[["id"] + list(ren.values())], list(ren.values())


def _join(base, names, task):
    cols = {}
    df = base
    for n in names:
        fr, c = _emb_frame(n, task)
        cols[n] = c
        df = df.merge(fr, on="id", how="inner")
    df = df.sort_values("id").reset_index(drop=True)
    X = {n: df[cols[n]].values.astype(float) for n in names}
    return df, X


def load_landcover(zscore_features=True):
    dwloc = next(config.DATA.glob("dw_locations_*.csv"))
    base = pd.read_csv(dwloc)
    base = base[base["lc_stratified_sample"] == True][["id", "lat", "lon"] + config.DW_CLASSES]
    base = base.drop_duplicates("id")
    df, X = _join(base, list(config.EMBEDDINGS), "lc_stratified_sample")
    if zscore_features:
        X = {n: zscore(v, axis=0) for n, v in X.items()}
    frac = df[config.DW_CLASSES].values
    p = frac / frac.sum(1, keepdims=True)
    p = np.clip(p, 1e-12, None)
    return Dataset(task="land_cover", X=X, lat=df.lat.values, lon=df.lon.values, ids=df.id.values,
                   Y=zscore(frac, axis=0), ycls=frac.argmax(1), entropy=-(p * np.log(p)).sum(1),
                   meta={"n_classes": len(config.DW_CLASSES)})


def load_biomass(zscore_features=True, target="biomass_mean"):
    base = _read(config.DATA / "downstream_tasks" / "biomass_cleaned_centre.csv")
    base = base[["id", "lon", "lat", target]]
    df, X = _join(base, list(config.EMBEDDINGS), "biomass")
    mask = df[target].notna().values
    df = df[mask].reset_index(drop=True)
    X = {n: X[n][mask] for n in X}
    if zscore_features:
        X = {n: zscore(v, axis=0) for n, v in X.items()}
    return Dataset(task="biomass", X=X, lat=df.lat.values, lon=df.lon.values, ids=df.id.values,
                   y=df[target].values.astype(float))


def load(task, **kw):
    return load_landcover(**kw) if task in ("land_cover", "lc") else load_biomass(**kw)
