"""Plot combined and per-run chute depth profiles."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from ChuteAnalysisCommon import (MODEL_COLORS, MODEL_LABELS, annotate_axes, configure_plotting, grid_depth_profile, load_study_cases, load_csv, load_steady_measurements, velocity_reference)
from SimParams import SimParams
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

PROFILE_FIGURE_WIDTH_IN = 7.5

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
    parameters: dict[str, SimParams], labels: tuple[str, ...] | None = None,
    hide_legend: bool = False,
) -> None:
    volume_fraction_xlim = (0.58, 0.62)
    plot_depth_profiles(CASES, parameters, volume_fraction_xlim, "chute_depth_profiles.png", labels, hide_legend)

def main() -> None:
    global CASES, RESULTS_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--label", help="Four subplot labels separated by colons, e.g. '(a):(b):(c):(d)'")
    parser.add_argument("--hide-legend", action="store_true")
    args = parser.parse_args()
    if args.study in ("", ".", "..") or Path(args.study).name != args.study:
        parser.error("study must be one directory name")
    labels = None if args.label is None else tuple(part.strip() for part in args.label.split(":"))
    if labels is not None and (len(labels) != 4 or any(not part for part in labels)):
        parser.error("--label requires four nonempty labels separated by colons")
    RESULTS_DIR = Path(__file__).resolve().parent / "output" / args.study
    CASES, parameters = load_study_cases(RESULTS_DIR)
    configure_plotting()
    generate_figures(parameters, labels, args.hide_legend)

def plot_depth_profiles(
    cases: list[dict],
    parameters: dict[str, SimParams],
    volume_fraction_xlim: tuple[float, float],
    filename: str,
    labels: tuple[str, ...] | None = None,
    hide_legend: bool = False,
) -> None:
    """Plot depth-resolved stress, packing, and velocity for selected runs."""
    fig, axes = plt.subplots(
        1, 4, figsize=(PROFILE_FIGURE_WIDTH_IN + 3.0, 3.0), sharey=True
    )
    bagnold_plotted = False
    for model_index, case in enumerate(cases):
        name = case["name"]
        case_parameters = parameters[name]
        output_dir = case["directory"]
        fields = load_csv(output_dir / "steady_grid_fields.csv")
        ranges = load_csv(output_dir / "steady_depth_profile_range.csv")
        flow_depth = load_steady_measurements(output_dir)["flow_depth"]
        y_yy, sigma_yy = grid_depth_profile(fields, "sigma_yy", case_parameters, flow_depth)
        y_yx, sigma_yx = grid_depth_profile(fields, "sigma_yx", case_parameters, flow_depth)
        y_phi, volume_fraction = grid_depth_profile(fields, "volume_fraction", case_parameters, flow_depth)
        y_velocity, velocity = grid_depth_profile(fields, "velocity_x", case_parameters, flow_depth)
        color = MODEL_COLORS[case_parameters.model]
        marker_style = dict(color=color, linestyle="None", marker="o", markersize=4,
                            markeredgewidth=0.5)
        marker_offset = model_index % 3
        axes[0].plot(sigma_yy[marker_offset::3] / 1.0e3, y_yy[marker_offset::3],
                     label=MODEL_LABELS[case_parameters.model],
                     **marker_style)
        axes[1].plot(sigma_yx[marker_offset::3] / 1.0e3, y_yx[marker_offset::3], **marker_style)
        axes[2].plot(volume_fraction[marker_offset::3], y_phi[marker_offset::3], **marker_style)
        axes[3].plot(velocity[marker_offset::3], y_velocity[marker_offset::3], **marker_style)
        for axis, y, field_name, scale in (
            (axes[0], y_yy, "sigma_yy", 1.0e3),
            (axes[1], y_yx, "sigma_yx", 1.0e3),
            (axes[2], y_phi, "volume_fraction", 1.0),
            (axes[3], y_velocity, "velocity_x", 1.0),
        ):
            lower = np.interp(y, ranges["y"], ranges[f"{field_name}_min"],
                              left=np.nan, right=np.nan)
            upper = np.interp(y, ranges["y"], ranges[f"{field_name}_max"],
                              left=np.nan, right=np.nan)
            axis.fill_betweenx(
                y, lower / scale, upper / scale,
                color=color, alpha=0.18, linewidth=0,
            )
        reference = velocity_reference(case_parameters, output_dir, flow_depth)
        if reference is not None:
            is_bagnold = case_parameters.model in ("mu_LC", "mu_phi")
            axes[3].plot(
                reference[0], reference[1],
                color="black" if is_bagnold else "0.35", linewidth=1.5,
                label="Bagnold ref." if is_bagnold and not bagnold_plotted
                else (reference[3] if not is_bagnold else None),
            )
            bagnold_plotted |= is_bagnold

    axes[0].set_xlabel(r"$\sigma_{yy}$ [kPa]")
    axes[0].set_ylabel(r"$y$ [m]")
    axes[1].set_xlabel(r"$\tau_{yx}$ [kPa]")
    axes[2].set_xlabel(r"$\phi$ [-]")
    axes[2].set_xlim(volume_fraction_xlim)
    axes[3].set_xlabel(r"$v_x$ [m s$^{-1}$]")
    axes[3].set_xlim(-0.1, 3.1)

    for ax in axes:
        ax.set_ylim(0.0, 0.12)
        ax.set_frame_on(True)
        ax.grid(True, linestyle="--", linewidth=0.7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    if labels is not None:
        for ax, label in zip(axes, labels, strict=True):
            annotate_axes(ax, label)
    axes[2].set_xticks(np.linspace(*volume_fraction_xlim, 3))
    axes[2].xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    if not hide_legend:
        handles, legend_labels = axes[0].get_legend_handles_labels()
        reference_handles, reference_labels = axes[3].get_legend_handles_labels()
        axes[3].legend(
            handles + reference_handles + [Patch(facecolor="0.5", alpha=0.18)],
            legend_labels + reference_labels + ["Spread (8–10 s)"],
            frameon=False,
            loc="upper right",
            bbox_to_anchor=(0.98, 0.82),
            fontsize=8,
            handlelength=1.5,
            ncol=1,
        )
    fig.subplots_adjust(
        left=0.055,
        right=0.96,
        bottom=0.20,
        top=0.96,
        wspace=0.2,
    )
    save_figure(fig, filename)


def shared_volume_fraction_limits(
    parameters: dict[str, SimParams],
) -> tuple[float, float]:
    """Return rounded packing-fraction bounds shared by all depth plots."""
    values = []
    for case in CASES:
        name = case["name"]
        fields = load_csv(case["directory"] / "steady_grid_fields.csv")
        flow_depth = load_steady_measurements(case["directory"])["flow_depth"]
        surface_y = parameters[name].base_y + flow_depth
        supported = (
            np.asarray(fields["physical_node"], dtype=bool)
            & (fields["support_fraction"] > 0.0)
            & (fields["y"] <= surface_y + 1.0e-9)
            & np.isfinite(fields["volume_fraction"])
        )
        values.append(np.asarray(fields["volume_fraction"], dtype=float)[supported])
        ranges = load_csv(case["directory"] / "steady_depth_profile_range.csv")
        values.extend((ranges["volume_fraction_min"], ranges["volume_fraction_max"]))
    combined = np.concatenate(values)
    combined = combined[np.isfinite(combined)]
    lower = np.floor(float(np.min(combined)) * 20.0) / 20.0
    upper = np.ceil(float(np.max(combined)) * 20.0) / 20.0
    if upper - lower < 0.1 - 1.0e-9:
        lower -= 0.05
        upper += 0.05
    return lower, upper


if __name__ == "__main__":
    main()
