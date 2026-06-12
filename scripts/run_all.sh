#!/usr/bin/env bash
# Reproduce the full study: seed-swept experiments (in parallel) -> results/ -> aggregate + figures.
# Usage:  bash scripts/run_all.sh [N_SEEDS] [N_JOBS]
#   N_SEEDS default 10; N_JOBS default = CPU cores.  Use SEEDS env to override the seed list.
set -euo pipefail
cd "$(dirname "$0")/.."

N="${1:-10}"
JOBS="${2:-$(nproc 2>/dev/null || echo 4)}"
SEEDS="${SEEDS:-$(seq 0 $((N-1)))}"
echo "seeds: $SEEDS | jobs: $JOBS"

python3 scripts/run_parallel.py --seeds $SEEDS --jobs "$JOBS"

python3 scripts/aggregate.py
python3 scripts/make_figures.py
echo "done."
