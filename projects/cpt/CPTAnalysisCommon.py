"""Read saved CPT runs without rerunning the simulation."""

import csv
import json
from pathlib import Path


def discover_runs(study_dir: Path):
    study_dir = Path(study_dir)
    if not study_dir.is_dir():
        raise FileNotFoundError(study_dir)
    runs = sorted(path for path in study_dir.iterdir()
                  if path.is_dir() and (path / "config.json").is_file())
    if not runs:
        raise FileNotFoundError(f"no CPT runs in {study_dir}")
    for run in runs:
        if not is_complete(run):
            print(f"Incomplete run: {run.name}")
    return runs


def is_complete(run_dir: Path) -> bool:
    manifest = Path(run_dir) / "manifest.json"
    return manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")).get("status") == "complete"


def load_run(run_dir: Path):
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    with (run_dir / "history.csv").open(newline="", encoding="utf-8") as stream:
        history = list(csv.DictReader(stream))
    snapshots = sorted((run_dir / "particle_states").glob("step_*.npz"))
    if not history or not snapshots:
        raise ValueError(f"incomplete CPT run: {run_dir}")
    return config, history, snapshots
