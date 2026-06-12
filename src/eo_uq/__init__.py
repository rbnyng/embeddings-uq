"""eo_uq: zero-training-cost disagreement uncertainty from frozen Earth-observation embeddings.

Headline finding: in the standard frozen-embedding + linear-probe regime, cross-embedding
disagreement is a *worse* UQ signal than a trivial single-embedding bootstrap, across tasks,
CV schemes, and OOD severities -- and the winner flips with probe nonlinearity.
"""
from . import config, data, splits, probes, ensembles, metrics, io

__all__ = ["config", "data", "splits", "probes", "ensembles", "metrics", "io"]
