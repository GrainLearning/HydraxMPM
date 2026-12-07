"""Discover and load completed MCC triaxial runs for study analyses."""

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams

from SimParams import SimParams

A4_FIGSIZE = (11.69 * 2 / 3, 8.27 / 3)
PANEL_FIGSIZE = (A4_FIGSIZE[0] / 2, A4_FIGSIZE[1])
MODE_COLORS = {"drained": "#0072B2", "undrained": "black"}
MODE_LINESTYLES = {"drained": "-", "undrained": "--"}
MODE_MARKERS = {"drained": "o", "undrained": "s"}


def configure_plotting() -> None:
    rcParams["mathtext.fontset"] = "cm"
    rcParams["font.family"] = "serif"
    rcParams["font.size"] = 14
    plt.rcParams.update(
        {
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "axes.labelsize": 12,
            "legend.fontsize": 9,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )


def annotate_axes(ax, label: str) -> None:
    """Add annotation to top-left corner of axes."""
    ax.annotate(
        label,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(+0.25, -0.25),
        textcoords="offset fontsize",
        fontsize=13,
        verticalalignment="top",
        fontfamily="serif",
        zorder=2000,
        bbox=dict(facecolor="0.8", alpha=0.5, edgecolor="none", pad=3.0),
    )


def save_figure(fig: plt.Figure, filename: str, figure_dir: Path, *, dpi: int = 300) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    png_path = figure_dir / filename
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(png_path.with_suffix(".pdf"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


@dataclass(frozen=True)
class ReferenceResult:
    axial_strain: np.ndarray
    radial_strain: np.ndarray
    pressure: np.ndarray
    deviatoric_stress: np.ndarray
    volumetric_strain: np.ndarray
    specific_volume: np.ndarray
    preconsolidation_pressure: np.ndarray
    stress_strain_tangent: np.ndarray


def discover_runs(study_dir: Path) -> list[Path]:
    if not study_dir.is_dir():
        raise FileNotFoundError(f"study directory does not exist: {study_dir}")
    complete = []
    for run_dir in sorted(path for path in study_dir.iterdir() if path.is_dir()):
        config_path = run_dir / "config.json"
        if not config_path.is_file():
            continue
        config = json.loads(config_path.read_text())
        if "mode" not in config.get("params", {}):
            print(f"Skipping run with the earlier combined-mode layout: {run_dir.name}")
            continue
        manifest_path = run_dir / "manifest.json"
        manifest = (json.loads(manifest_path.read_text())
                    if manifest_path.is_file() else {})
        if manifest.get("status") == "complete":
            complete.append(run_dir)
        else:
            print(f"Skipping incomplete run: {run_dir.name}")
    return complete


def load_run(run_dir: Path) -> tuple[SimParams, ReferenceResult | None, np.ndarray]:
    saved = json.loads((run_dir / "config.json").read_text())
    params = SimParams(**saved["params"])
    mode = params.mode
    data_dir = run_dir / "benchmark_data"
    reference_path = data_dir / f"mcc_reference_{mode}.csv"
    prediction_path = data_dir / f"mcc_numerical_{mode}.csv"
    prediction = np.genfromtxt(prediction_path, delimiter=",", names=True)
    if len(prediction) != params.num_steps + 1:
        raise ValueError(f"unexpected history length in {run_dir}")
    if not reference_path.is_file():
        return params, None, prediction
    reference = np.genfromtxt(reference_path, delimiter=",", names=True)
    if len(reference) != params.num_steps + 1:
        raise ValueError(f"unexpected reference history length in {run_dir}")
    tangent = np.stack(
        (np.stack((reference["dp_daxial_Pa"], reference["dp_dradial_Pa"]), axis=-1),
         np.stack((reference["dq_daxial_Pa"], reference["dq_dradial_Pa"]), axis=-1)),
        axis=1,
    )
    result = ReferenceResult(
        axial_strain=reference["axial_strain"],
        radial_strain=reference["radial_strain"],
        pressure=reference["pressure_Pa"],
        deviatoric_stress=reference["q_Pa"],
        volumetric_strain=reference["volumetric_strain"],
        specific_volume=reference["specific_volume"],
        preconsolidation_pressure=reference["pc_Pa"],
        stress_strain_tangent=tangent,
    )
    return params, result, prediction
