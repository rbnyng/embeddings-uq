"""Standardised JSON result records: every experiment writes one file per seed."""
import json
import subprocess
from datetime import datetime, timezone

from . import config


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=config.REPO, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def write_results(experiment, cfg, records, subdir=None):
    """Write {meta, config, records} -> results/<experiment>/<experiment>_seed<NN>.json."""
    out_dir = config.RESULTS / (subdir or experiment)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = cfg.get("seed", 0)
    path = out_dir / f"{experiment}_seed{seed:02d}.json"
    payload = {
        "experiment": experiment,
        "git_commit": _git_commit(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": cfg,
        "records": records,
    }
    path.write_text(json.dumps(payload, indent=2))
    return path


def load_results(experiment, subdir=None):
    """Load all seed JSONs for an experiment into a flat list of records (config merged in)."""
    out_dir = config.RESULTS / (subdir or experiment)
    rows = []
    for p in sorted(out_dir.glob(f"{experiment}_seed*.json")):
        d = json.loads(p.read_text())
        for r in d["records"]:
            rows.append({**d["config"], **r})
    return rows
