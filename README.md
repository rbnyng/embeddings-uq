# zero-cost disagreement uncertainty from frozen Earth-observation embeddings

Foundation-model embeddings of the same location (AlphaEarth, Tessera, SatCLIP, GeoCLIP) are spatially aligned, so you can fuse them for free — and, the tempting idea goes, read off a free uncertainty estimate from how much per-embedding predictions disagree. This repo tests that idea.

Built on the data and pipeline of [*Better Together*](https://arxiv.org/abs/2605.18667) (van der Plas et al., 2026).

## Headline findings

1. **The ambiguity identity.** Cross-embedding disagreement is *identically* the local skill gain of
   fusion (Krogh–Vedelsby), verified to ~1e-15. So "where embeddings disagree" = "where fusion helps",
   which is **orthogonal to where the fused model is still wrong** (corr ≈ 0). Skill complementarity
   does not transfer to UQ.
2. **Bootstrap-of-one beats cross-embedding (the main result).** In the standard *frozen-embedding +
   linear-probe* regime, disagreement among bootstraps of a single strong embedding is a markedly
   better held-out-error signal than disagreement across the four embeddings — across regression and
   classification (BALD), random and spatial CV, and every OOD severity.

   | signal (land cover, spatial CV) | corr(D, residual) — reg | clf (BALD) |
   |---|---|---|
   | cross-4 (representational) | ~0.14 | ~0.20 |
   | **bootstrap-of-one (estimation)** | **~0.42** | **~0.62** |

3. **It's diversity amount, not "type" (with caveats).** Representational diversity is worse largely
   because it produces lower member error-correlation ρ̄, and lower ρ̄ → worse disagreement-UQ. The
   accuracy- vs amount-controlled decomposition is collinear and not cleanly identified.
4. **The winner is readout-dependent.** Swap the linear probe for a nonlinear (RBF-random-feature) one
   and the sign flips — representational disagreement wins everywhere. So "which free UQ signal is
   best" is a property of your probe, not the embeddings.
5. **Conformal.** Mondrian/stratified conformal restores the per-stratum coverage that global
   split-conformal lacks, but no stratifier beats global on *average* width for heavy-tailed biomass.

**Practical takeaway:** for the linear-probe setups people actually use on frozen EO embeddings,
don't use cross-embedding disagreement for UQ — bootstrap a single strong embedding (optionally
wrapped in Mondrian conformal). The cross-embedding signal is dominated by that trivial baseline.

## Layout

```
src/eo_uq/        package: data · splits · probes · ensembles · metrics · io
experiments/      exp01..exp07 (writes results/<exp>/<exp>_seed<NN>.json)
scripts/          run_all.sh · aggregate.py · make_figures.py
data/             frozen embeddings (AE/Te/Sa/Ge) + Dynamic World labels + biomass
```

| experiment | question |
|---|---|
| exp01 | does disagreement track error, and survive entropy/density baselines? |
| exp02 | bootstrap-of-one vs cross-embedding (the headline) |
| exp03 | Mondrian conformal scorecard (biomass, native Mg/ha) |
| exp04 | is the gap diversity *type* or *amount*? (matched deployed model) |
| exp05 | OOD-severity gradient (linear probe) |
| exp06 | linear vs nonlinear probe — the sign flip |
| exp07 | UCI generalization (random + extrapolation splits) |

## Attribution & license

Forked from [`vdplasthijs/better_together`](https://github.com/vdplasthijs/better_together). The
embeddings and Dynamic World data originate there (code MIT, data **CC-BY-SA**). This repo reuses
that data and reimplements the probing pipeline for the uncertainty-quantification study above.