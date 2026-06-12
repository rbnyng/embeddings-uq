"""Regenerate paper figures from results/ (seed-averaged, with error bars). -> figures/."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eo_uq import io, config  # noqa: E402

config.FIGURES.mkdir(exist_ok=True)
COL = {"repr": "#d1495b", "boot": "#2e6fab", "subspace": "#3a9b6e",
       "cross-4": "#d1495b", "cross-2(AE,Te)": "#e8826b", "boot-AE": "#2e6fab",
       "boot-concat4": "#5aa0d6", "subspace-AE": "#3a9b6e"}


def _ms(df, by, val):
    g = df.groupby(by)[val].agg(["mean", "std"]).reset_index()
    return g


def fig_bootstrap_vs_cross():
    rows = io.load_results("exp02_bootstrap_vs_cross")
    if not rows:
        return
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, task in zip(axes, ["reg", "clf"]):
        d = df[(df.task == task) & (df.cv == "grid")]
        g = _ms(d, "ensemble", "corr_D_R").sort_values("mean")
        ax.barh(g.ensemble, g["mean"], xerr=g["std"].fillna(0),
                color=[COL.get(e, "#888") for e in g.ensemble])
        ax.set_title(f"land cover ({task}), spatial CV"); ax.set_xlabel("corr(D, residual)")
    fig.suptitle("Exp02: bootstrap-of-one dominates cross-embedding disagreement", y=1.02)
    fig.tight_layout(); fig.savefig(config.FIGURES / "exp02_bootstrap_vs_cross.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_ood_and_probe():
    for exp, fname, title in [("exp05_ood_severity", "exp05_ood_severity.png",
                               "Exp05: OOD severity (linear probe) — no reversal"),
                              ("exp06_probe_nonlinearity", "exp06_probe_nonlinearity.png",
                               "Exp06: linear vs RFF probe — the winner flips")]:
        rows = io.load_results(exp)
        if not rows:
            continue
        df = pd.DataFrame(rows)
        facets = (["linear", "rff"] if exp == "exp06_probe_nonlinearity" else ["all"])
        fig, axes = plt.subplots(1, len(facets), figsize=(6.5 * len(facets), 5), sharey=True, squeeze=False)
        for ax, fc in zip(axes[0], facets):
            d = df if fc == "all" else df[df.probe == fc]
            d = d[d.scheme.isin(["feature_loo", "random"])] if "scheme" in d else d
            for ty in ["repr", "boot", "subspace"]:
                s = _ms(d[d.type == ty], "ship_r2", "corr_D_R").sort_values("ship_r2", ascending=False)
                if len(s):
                    ax.errorbar(s.ship_r2, s["mean"], yerr=s["std"].fillna(0), fmt="o-",
                                color=COL[ty], label=ty, ms=6, capsize=2)
            ax.invert_xaxis(); ax.grid(alpha=.25); ax.set_xlabel("deployed R²  (harder OOD →)")
            ax.set_title(fc if fc != "all" else "feature-cluster OOD")
        axes[0][0].set_ylabel("corr(D, residual)"); axes[0][0].legend()
        fig.suptitle(title, y=1.02); fig.tight_layout()
        fig.savefig(config.FIGURES / fname, dpi=140, bbox_inches="tight"); plt.close(fig)


def fig_uci_rho():
    rows = io.load_results("exp07_uci_generalization")
    if not rows:
        return
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, sch in zip(axes, ["random", "cluster"]):
        d = df[df.scheme == sch]
        for ty in ["repr", "boot", "subspace"]:
            s = d[d.type == ty]
            if len(s):
                ax.scatter(s.rho_bar, s.corr_D_R, c=COL[ty], s=26, alpha=.7, label=ty, edgecolor="white", lw=.3)
        ax.set_xlabel("member error-correlation ρ̄"); ax.set_title(f"UCI — {sch}"); ax.grid(alpha=.25)
    axes[0].set_ylabel("corr(D, residual)"); axes[0].legend()
    fig.suptitle("Exp07: UCI generalization — UQ quality vs diversity amount", y=1.02)
    fig.tight_layout(); fig.savefig(config.FIGURES / "exp07_uci_rho.png", dpi=140, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    fig_bootstrap_vs_cross()
    fig_ood_and_probe()
    fig_uci_rho()
    print("figures ->", config.FIGURES)
