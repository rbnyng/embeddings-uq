"""Aggregate seed-swept results into mean +/- std tables and a machine-readable
results/summary.json. Reads results/<exp>/*.json."""
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eo_uq import io, config  # noqa: E402

pd.set_option("display.width", 160, "display.max_columns", 30)
EXPERIMENTS = ["exp01_disagreement_floor", "exp02_bootstrap_vs_cross", "exp03_conformal_scorecard",
               "exp04_diversity_dissociation", "exp05_ood_severity", "exp06_probe_nonlinearity",
               "exp07_uci_generalization"]
# columns that identify a condition (everything else numeric is averaged over seeds)
KEYS = ["task", "cv", "ensemble", "scheme", "k", "type", "probe", "split", "stratification", "F", "nF", "ds"]


def summarise(exp):
    rows = io.load_results(exp)
    if not rows:
        return None
    df = pd.DataFrame(rows)
    keys = [c for c in KEYS if c in df.columns]
    metrics = [c for c in df.columns if c not in keys + ["seed"] and pd.api.types.is_numeric_dtype(df[c])]
    # dropna=False so conditions with a null key (e.g. random split has k=None) are kept
    g = df.groupby(keys, dropna=False)[metrics].agg(["mean", "std"]) if keys else df[metrics].agg(["mean", "std"])
    return df, g


def _clean(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if math.isnan(f) else round(f, 4)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return v


def build_summary():
    """Write results/summary.json: per experiment, seed mean/std for every condition."""
    summary = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "git_commit": io._git_commit(), "experiments": {}}
    for exp in EXPERIMENTS:
        rows = io.load_results(exp)
        if not rows:
            continue
        df = pd.DataFrame(rows)
        keys = [c for c in KEYS if c in df.columns]
        metrics = [c for c in df.columns if c not in keys + ["seed"] and pd.api.types.is_numeric_dtype(df[c])]
        conditions = []
        for gk, gd in (df.groupby(keys, dropna=False) if keys else [((), df)]):
            gk = gk if isinstance(gk, tuple) else (gk,)
            cond = {k: _clean(v) for k, v in zip(keys, gk)}
            cond["metrics"] = {m: {"mean": _clean(gd[m].mean()), "std": _clean(gd[m].std())} for m in metrics}
            conditions.append(cond)
        entry = {"n_seeds": int(df.seed.nunique()), "seeds": sorted(int(s) for s in df.seed.unique()),
                 "n_conditions": len(conditions), "conditions": conditions}
        if exp == "exp04_diversity_dissociation":
            entry["type_vs_amount_regression"] = [
                {"task": t, "cv": cv, "model": lab, "coefs": {k: float(v) for k, v in coefs.items()}}
                for t, cv, lab, coefs in amount_vs_type_regression(df)]
        summary["experiments"][exp] = entry
    out = config.RESULTS / "summary.json"
    out.write_text(json.dumps(summary, indent=2))
    return out


def amount_vs_type_regression(df):
    """exp04: does diversity TYPE survive controlling for accuracy and amount (rho_bar)?"""
    out = []
    for (task, cv), d in df.dropna(subset=["corr_D_R", "rho_bar"]).groupby(["task", "cv"]):
        d = d.copy(); d["est"] = (d["type"] != "repr").astype(float)
        for label, cols in [("acc+est", ["acc", "est"]), ("acc+rho+est", ["acc", "rho_bar", "est"])]:
            cc = [c for c in cols if d[c].notna().all()]
            X = np.column_stack([np.ones(len(d))] + [d[c].values for c in cc]); y = d["corr_D_R"].values
            b, *_ = np.linalg.lstsq(X, y, rcond=None)
            out.append((task, cv, label, dict(zip(cc, np.round(b[1:], 3)))))
    return out


if __name__ == "__main__":
    for exp in EXPERIMENTS:
        res = summarise(exp)
        if res is None:
            print(f"\n### {exp}: (no results yet)")
            continue
        df, g = res
        print(f"\n{'='*80}\n### {exp}   (seeds: {sorted(df.seed.unique())})\n{'='*80}")
        print(g.round(3))
        if exp == "exp04_diversity_dissociation":
            print("\n-- type effect, accuracy- then amount-controlled (corr_D_R ~ ...) --")
            for t, cv, lab, coefs in amount_vs_type_regression(df):
                print(f"   {t:3s} {cv:6s} {lab:12s} {coefs}")
    out = build_summary()
    print(f"\nwrote {out.relative_to(config.REPO)}")
