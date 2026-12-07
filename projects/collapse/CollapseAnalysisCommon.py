"""Shared I/O and plotting conventions for saved collapse runs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from SimParams import SimParams

PROJECT_DIR = Path(__file__).resolve().parent
FIGSIZE = (5.0, 3.2)


def configure_plotting() -> None:
    plt.rcParams.update({
        "mathtext.fontset": "cm",
        "font.family": "serif",
        "font.size": 12,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
    })


def discover_runs(study_dir: Path) -> list[Path]:
    if not study_dir.is_dir():
        raise FileNotFoundError(study_dir)
    complete = []
    for run_dir in sorted(path for path in study_dir.iterdir() if path.is_dir()):
        if not (run_dir / "config.json").exists():
            continue
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        if manifest.get("status") == "complete":
            complete.append(run_dir)
        else:
            print(f"Skipping incomplete run: {run_dir.name}")
    return complete


def load_run(run_dir: Path) -> tuple[SimParams, list[Path]]:
    config = json.loads((run_dir / "config.json").read_text())
    config.pop("build", None)
    config["origin"] = tuple(config["origin"])
    config["end"] = tuple(config["end"])
    params = SimParams(**config)
    snapshots = sorted((run_dir / "particle_states").glob("step_*.npz"))
    if not snapshots:
        raise FileNotFoundError(f"no particle snapshots in {run_dir}")
    return params, snapshots


def load_snapshot(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        required = {"step", "time", "position", "velocity", "mass", "volume", "density", "stress"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"{path} is missing {sorted(missing)}")
        return {name: np.asarray(archive[name]) for name in required}


def save_figure(fig: plt.Figure, output_dir: Path, filename: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path
