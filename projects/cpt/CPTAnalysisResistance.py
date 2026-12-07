"""Plot conical-tip and sleeve-region axial reaction against tip depth."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from CPTAnalysisCommon import discover_runs, is_complete, load_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    args = parser.parse_args()
    study_dir = Path(__file__).resolve().parent / "output" / args.study
    if args.study in ("", ".", "..") or Path(args.study).name != args.study:
        parser.error("study must be one directory name")
    fig, (tip_ax, sleeve_ax) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for run in discover_runs(study_dir):
        config, history, _ = load_run(run)
        if not is_complete(run):
            continue
        if "tip_reaction_y_N" not in history[0] or "sleeve_reaction_y_N" not in history[0]:
            raise ValueError(f"{run} has no tip/sleeve force split; rerun this case")
        depth = np.array([float(row["probe_displacement_m"]) for row in history])
        depth -= config["initial_tip_gap"]
        below_surface = depth >= 0.0
        tip_force = np.array([float(row["tip_reaction_y_N"]) for row in history])
        sleeve_force = np.array([float(row["sleeve_reaction_y_N"]) for row in history])
        area = np.pi * config["cone_radius"] ** 2
        tip_ax.plot(tip_force[below_surface] / area * 1e-3,
                    depth[below_surface] * 1e3, label=run.name)
        sleeve_ax.plot(sleeve_force[below_surface],
                       depth[below_surface] * 1e3, label=run.name)
    tip_ax.set_xlabel("Tip axial reaction / projected area (kPa)")
    sleeve_ax.set_xlabel("Sleeve axial reaction (N)")
    tip_ax.set_ylabel("Tip depth below initial surface (mm)")
    tip_ax.invert_yaxis()
    for ax in (tip_ax, sleeve_ax):
        ax.grid(alpha=0.3)
    if tip_ax.lines:
        tip_ax.legend()
    fig.tight_layout()
    output = study_dir / "probe_reaction.png"
    fig.savefig(output, dpi=180)
    print(output)


if __name__ == "__main__":
    main()
