#!/usr/bin/env python3
"""Parallel sweep driver. Each (experiment, seed) is independent and writes its own JSON,
so we run them as subprocesses across cores, pinning each to ONE BLAS thread (otherwise
sklearn oversubscribes). Logistic-bound experiments (exp02/exp04 clf) gain the most.

Usage:
  python scripts/run_parallel.py                       # all exps, seeds 0..9, jobs=cores
  python scripts/run_parallel.py --seeds 0 1 2 --jobs 4
  python scripts/run_parallel.py --exps exp02_bootstrap_vs_cross --quick
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPS = ["exp01_disagreement_floor", "exp02_bootstrap_vs_cross", "exp03_conformal_scorecard",
        "exp04_diversity_dissociation", "exp05_ood_severity", "exp06_probe_nonlinearity",
        "exp07_uci_generalization"]
_THREADS = {k: "1" for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]}


def run_task(exp, seed, quick):
    cmd = [sys.executable, str(ROOT / "experiments" / f"{exp}.py"), "--seeds", str(seed)]
    if quick:
        cmd.append("--quick")
    t0 = time.time()
    p = subprocess.run(cmd, env={**os.environ, **_THREADS}, cwd=ROOT,
                       capture_output=True, text=True)
    return exp, seed, p.returncode, time.time() - t0, (p.stderr or "")[-800:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--exps", nargs="+", default=EXPS)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()

    tasks = [(e, s) for e in a.exps for s in a.seeds]
    print(f"{len(tasks)} tasks over {a.jobs} workers (1 BLAS thread each)", flush=True)
    done, fails, t0 = 0, [], time.time()
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs = [ex.submit(run_task, e, s, a.quick) for e, s in tasks]
        for f in as_completed(futs):
            exp, seed, rc, dt, err = f.result()
            done += 1
            print(f"[{done}/{len(tasks)}] {'OK  ' if rc == 0 else 'FAIL'} "
                  f"{exp} seed{seed:02d} ({dt:.0f}s)", flush=True)
            if rc:
                fails.append((exp, seed, err))
    print(f"\nwall {time.time() - t0:.0f}s; {len(tasks) - len(fails)}/{len(tasks)} ok")
    for exp, seed, err in fails:
        print(f"\n--- FAILED {exp} seed{seed} ---\n{err}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
