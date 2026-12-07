"""Compare the latest saved equivalent solid-height profiles across a study."""

from __future__ import annotations

import argparse
import csv
import json
from zipfile import BadZipFile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import jax.numpy as jnp
import hydraxmpm as hdx

from CollapseAnalysisCommon import FIGSIZE, PROJECT_DIR, configure_plotting, load_run, load_snapshot, save_figure
from SimParams import SimParams


def equivalent_height_profile(snapshot: dict[str, np.ndarray], params: SimParams) -> tuple[np.ndarray, np.ndarray]:
    """Project saved particle solid volume to nodes, as in the inverse run."""
    domain = hdx.GridDomain.create(params.origin, params.end, params.cell_size, padding=0)
    mapping = hdx.ShapeFunctionMapping(params.shapefunction, dim=2)
    cache = mapping.compute(
        jnp.asarray(snapshot["position"]),
        domain.origin, domain.grid_size, domain._inv_cell_size,
    )
    solid_volume = jnp.asarray(snapshot["mass"]) / params.material.grain_density
    nodal_volume = mapping.scatter_to_grid(
        cache, jnp.ones_like(solid_volume), solid_volume, domain.num_cells,
        normalize=False,
    ).reshape(domain.grid_size)
    height = np.asarray(jnp.sum(nodal_volume, axis=1)) / (
        params.cell_size * params.material.initial_solid_fraction
    )
    x = params.origin[0] + params.cell_size * np.arange(height.size, dtype=np.float32)
    return x, height


def analyze_study(study_dir: Path) -> Path:
    configure_plotting()
    if not study_dir.is_dir():
        raise FileNotFoundError(study_dir)
    runs = sorted(
        run_dir for run_dir in study_dir.iterdir()
        if run_dir.is_dir()
        and (run_dir / "config.json").exists()
        and any((run_dir / "particle_states").glob("step_*.npz"))
    )
    if not runs:
        raise ValueError(f"no collapse runs with particle snapshots in {study_dir}")
    fig, axis = plt.subplots(figsize=FIGSIZE)
    profile_rows = []
    for run_dir in runs:
        params, snapshots = load_run(run_dir)
        for snapshot_path in reversed(snapshots):
            try:
                snapshot = load_snapshot(snapshot_path)
                break
            except (OSError, ValueError, EOFError, BadZipFile):
                print(f"Skipping unreadable snapshot: {snapshot_path}")
        else:
            print(f"Skipping run without a readable snapshot: {run_dir.name}")
            continue
        manifest_path = run_dir / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        except (OSError, ValueError):
            manifest = {}
        status = "complete" if manifest.get("status") == "complete" else "incomplete"
        step = int(snapshot["step"])
        time = float(snapshot["time"])
        x, height = equivalent_height_profile(snapshot, params)
        label = run_dir.name if status == "complete" else f"{run_dir.name} (t={time:.4g} s, incomplete)"
        axis.plot(x, height, label=label)
        profile_rows.extend(
            {"run_name": run_dir.name, "status": status, "step": step, "time_s": time,
             "x_m": float(xi), "equivalent_height_m": float(hi)}
            for xi, hi in zip(x, height, strict=True)
        )
    if not profile_rows:
        plt.close(fig)
        raise ValueError(f"no readable particle snapshots in {study_dir}")
    axis.set(xlabel=r"$x$ [m]", ylabel=r"Equivalent solid height $h_v$ [m]")
    axis.legend(frameon=False)
    path = save_figure(fig, study_dir / "figures", "collapse_height_profiles.png")
    with (study_dir / "collapse_height_profiles.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("run_name", "status", "step", "time_s", "x_m", "equivalent_height_m"))
        writer.writeheader()
        writer.writerows(profile_rows)
    print(f"Saved {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    args = parser.parse_args()
    if args.study in ("", ".", "..") or Path(args.study).name != args.study:
        parser.error("study must be one directory name")
    analyze_study(PROJECT_DIR / "output" / args.study)


if __name__ == "__main__":
    main()
