"""Plot the mean streamwise velocity history for a chute study."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ChuteAnalysisCommon import (HISTORY_END, MODEL_COLORS, MODEL_LABELS, annotate_axes, configure_plotting, load_config, load_study_cases, load_steady_measurements, load_velocity_history, velocity_reference)
from SimParams import SimParams

CASES = ()
RESULTS_DIR = Path(__file__).resolve().parent / "results"

def save_figure(fig: plt.Figure, filename: str | Path) -> None:
    figure_dir = RESULTS_DIR / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    prefix = {"models": "24deg", "models_18deg": "18deg"}.get(RESULTS_DIR.name)
    png_path = figure_dir / (f"{prefix}_{Path(filename).name}" if prefix else filename)
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(png_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)

def generate_figures(
    parameters: dict[str, SimParams], label: str | None = None,
    hide_legend: bool = False,
) -> None:
    plot_mean_horizontal_velocity_history(parameters, label, hide_legend)
    plot_momentum_balance_history(hide_legend)

def main() -> None:
    global CASES, RESULTS_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--label", help="Optional mean-velocity figure label, e.g. '(a)'")
    parser.add_argument("--hide-legend", action="store_true")
    args = parser.parse_args()
    if args.study in ("", ".", "..") or Path(args.study).name != args.study:
        parser.error("study must be one directory name")
    RESULTS_DIR = Path(__file__).resolve().parent / "output" / args.study
    CASES, parameters = load_study_cases(RESULTS_DIR)
    configure_plotting()
    generate_figures(parameters, args.label, args.hide_legend)

def plot_mean_horizontal_velocity_history(
    parameters: dict[str, SimParams],
    label: str | None = None,
    hide_legend: bool = False,
) -> None:
    """Plot configured mean streamwise-velocity histories."""
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    reference_speeds: list[float] = []
    for model_index, case in enumerate(CASES):
        case_parameters = parameters[case["name"]]
        case_label = MODEL_LABELS[case_parameters.model]
        color = MODEL_COLORS[case_parameters.model]
        time, mean_vx = load_grid_velocity_history(case["directory"])
        valid = (
            np.isfinite(time)
            & np.isfinite(mean_vx)
            & (time >= 0.0)
            & (time <= HISTORY_END + 1.0e-6)
        )
        if not np.any(valid):
            raise ValueError(
                f"no finite velocity history through {HISTORY_END:g} s "
                f"in {case['directory']}"
            )
        order = np.argsort(time[valid])
        marker_stride = max(1, int(np.ceil(order.size / 31)))
        marker_offset = (2 * model_index) % marker_stride
        plot_indices = np.arange(marker_offset, order.size, marker_stride)
        ax.plot(
            time[valid][order][plot_indices],
            mean_vx[valid][order][plot_indices],
            color=color, linestyle="None", marker="o", markersize=4,
            label=case_label,
        )
        flow_depth = load_steady_measurements(case["directory"])["flow_depth"]
        reference = velocity_reference(
            case_parameters, case["directory"], flow_depth
        )
        if reference is not None and not any(
            np.isclose(reference[2], speed, rtol=1.0e-9, atol=1.0e-9)
            for speed in reference_speeds
        ):
            reference_speeds.append(reference[2])
            ax.axhline(
                reference[2],
                color="black" if case_parameters.model in ("mu_LC", "mu_phi") else "0.35",
                linewidth=1.5,
                label=reference[3],
            )
    windows = [load_steady_measurements(case["directory"]) for case in CASES]
    window_start = min(item["window_start"] for item in windows)
    window_end = max(item["window_end"] for item in windows)
    ax.axvspan(window_start, window_end, color="0.97", zorder=-1)
    ax.set(
        xlabel="Time [s]",
        ylabel=r"$\langle v_x\rangle_g$ [m s$^{-1}$]",
        xlim=(0.0, HISTORY_END),
        ylim=(-0.1, 3.0),
    )
    ax.grid(True, linestyle="--", linewidth=0.7)
    if not hide_legend:
        ax.legend(frameon=False, loc="upper right")
    if label:
        annotate_axes(ax, label)
    save_figure(fig, "chute_mean_horizontal_velocity.png")


def load_grid_velocity_history(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Compute each saved frame's mass-weighted mean nodal streamwise speed."""
    snapshots = sorted((run_dir / "grid_fields").glob("step_*.npz"))
    if not snapshots:
        raise FileNotFoundError(f"no saved grid fields in {run_dir / 'grid_fields'}")
    times = []
    means = []
    for path in snapshots:
        with np.load(path) as frame:
            time = float(frame["time"])
            mass = np.asarray(frame["nodal_mass"], dtype=float).reshape(-1)
            velocity_x = np.asarray(frame["velocity"], dtype=float)[:, 0]
            supported = np.asarray(frame["supported"], dtype=bool).reshape(-1)
            valid = supported & np.isfinite(mass) & np.isfinite(velocity_x)
            if not np.any(valid):
                continue
            times.append(time)
            means.append(np.average(velocity_x[valid], weights=mass[valid]))
    if not times:
        raise ValueError(f"no supported grid velocities in {run_dir / 'grid_fields'}")
    return np.asarray(times), np.asarray(means)


def plot_momentum_balance_history(hide_legend: bool = False) -> None:
    """Compare mean acceleration with the measured fixed-base reaction."""
    required = {
        "time",
        "basal_reaction_x",
        "downslope_weight",
    }
    histories = []
    for case in CASES:
        history = load_velocity_history(case["directory"])
        if required.issubset(history.dtype.names or ()):
            histories.append((case, history))
    if not histories:
        print(
            "Skipping momentum-balance plot: rerun the simulations to record "
            "Dirichlet-node reactions."
        )
        return

    fig, axes = plt.subplots(3, 1, figsize=(4.5, 6.0), sharex=True)
    for case, history in histories:
        time, mean_vx = load_grid_velocity_history(case["directory"])
        order = np.argsort(time)
        time, mean_vx = time[order], mean_vx[order]
        if len(time) < 2 or np.any(np.diff(time) <= 0.0):
            raise ValueError(f"need distinct grid output times in {case['directory']}")
        acceleration = np.gradient(mean_vx, time)
        history_time = np.asarray(history["time"], dtype=float)
        weight = np.interp(time, history_time, history["downslope_weight"])
        reaction = np.interp(time, history_time, history["basal_reaction_x"])
        mass = weight / float(
            load_config(case["directory"]).gravity[0]
        )
        residual = mass * acceleration - weight - reaction
        model = load_config(case["directory"]).model
        plot_indices = np.unique(np.linspace(0, time.size - 1, min(41, time.size), dtype=int))
        marker_style = dict(color=MODEL_COLORS[model], linestyle="None", marker="o", markersize=4)
        axes[0].plot(time[plot_indices], acceleration[plot_indices],
                     label=MODEL_LABELS[model], **marker_style)
        axes[1].plot(time[plot_indices], (-reaction / weight)[plot_indices],
                     label=MODEL_LABELS[model], **marker_style)
        axes[2].plot(time[plot_indices], (residual / weight)[plot_indices],
                     label=MODEL_LABELS[model], **marker_style)
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    axes[2].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_ylabel(r"$d\bar v_x/dt$ [m s$^{-2}$]")
    axes[1].set_ylabel(r"$-R_x/(Mg\sin\theta)$")
    axes[2].set_ylabel("Momentum residual\n/ downslope weight")
    axes[2].set_xlabel("Time [s]")
    if not hide_legend:
        for axis in axes:
            axis.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "chute_momentum_balance.png")

if __name__ == "__main__":
    main()

