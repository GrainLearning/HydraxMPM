"""Compare completed MCC drainage-mode runs and save study-level figures."""
# ruff: noqa: E402, I001

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from MccAnalysisCommon import (
    MODE_COLORS,
    MODE_LINESTYLES,
    MODE_MARKERS,
    PANEL_FIGSIZE,
    annotate_axes,
    configure_plotting,
    discover_runs,
    load_run,
    save_figure,
)
from SimParams import SimParams


def comparison_metrics(
    analytical,
    prediction: np.ndarray,
    params: SimParams,
    *,
    is_undrained: bool,
) -> dict[str, float]:
    p_error = prediction["pressure_Pa"] - analytical.pressure
    q_error = prediction["q_Pa"] - analytical.deviatoric_stress
    ev_error = prediction["volumetric_strain"] - analytical.volumetric_strain
    pc_error = prediction["pc_Pa"] - analytical.preconsolidation_pressure
    return {
        "p_nrmse_percent": 100.0 * np.sqrt(np.mean(p_error**2)) / params.confine,
        "q_nrmse_percent": 100.0 * np.sqrt(np.mean(q_error**2)) / (params.material.M * params.confine),
        "eps_v_rmse": np.sqrt(np.mean(ev_error**2)),
        "pc_nrmse_percent": 100.0 * np.sqrt(np.mean(pc_error**2)) / params.confine,
        "final_p_error_percent": 100.0 * p_error[-1] / analytical.pressure[-1],
        "final_q_error_percent": 100.0 * q_error[-1] / analytical.deviatoric_stress[-1],
        "max_drained_confinement_error_Pa": float(
            np.max(
                np.abs(
                    prediction["pressure_Pa"]
                    - prediction["q_Pa"] / 3.0
                    - params.confine
                )
            )
        )
        if not is_undrained
        else np.nan,
        "max_undrained_abs_eps_v": float(
            np.max(np.abs(prediction["volumetric_strain"]))
        )
        if is_undrained
        else np.nan,
    }


def numerical_tangent(prediction: np.ndarray) -> np.ndarray:
    """Read the in-memory AD tangent exported by ``MccNumerical.py``."""

    return np.stack(
        (
            np.stack(
                (prediction["ad_dp_daxial_Pa"], prediction["ad_dp_dradial_Pa"]),
                axis=-1,
            ),
            np.stack(
                (prediction["ad_dq_daxial_Pa"], prediction["ad_dq_dradial_Pa"]),
                axis=-1,
            ),
        ),
        axis=1,
    )


def compute_tangent_sensitivities(
    mode: str,
    prediction: np.ndarray,
    analytical,
    params: SimParams,
) -> list[dict[str, float | str]]:
    steps = np.rint(np.asarray(params.sensitivity_axial_strains) / (params.axial_rate * params.dt)).astype(
        int
    )
    ad_tangents = numerical_tangent(prediction)[steps]
    rows = []
    for step, ad_tangent in zip(steps, ad_tangents, strict=True):
        reference = analytical.stress_strain_tangent[step]
        relative_error = np.linalg.norm(ad_tangent - reference) / np.linalg.norm(
            reference
        )
        rows.append(
            {
                "mode": mode,
                "axial_strain": prediction["axial_strain"][step],
                "radial_strain": prediction["radial_strain"][step],
                "pressure_Pa": prediction["pressure_Pa"][step],
                "q_Pa": prediction["q_Pa"][step],
                "analytical_pressure_Pa": analytical.pressure[step],
                "analytical_q_Pa": analytical.deviatoric_stress[step],
                "probe_increment_scale": params.sensitivity_probe_scale,
                "ad_dp_daxial_Pa": ad_tangent[0, 0],
                "ad_dp_dradial_Pa": ad_tangent[0, 1],
                "ad_dq_daxial_Pa": ad_tangent[1, 0],
                "ad_dq_dradial_Pa": ad_tangent[1, 1],
                "analytical_dp_daxial_Pa": reference[0, 0],
                "analytical_dp_dradial_Pa": reference[0, 1],
                "analytical_dq_daxial_Pa": reference[1, 0],
                "analytical_dq_dradial_Pa": reference[1, 1],
                "tangent_relative_error_percent": 100.0 * relative_error,
            }
        )
    return rows


def compute_tangent_error_history(
    mode: str,
    prediction: np.ndarray,
    analytical,
    params: SimParams,
) -> dict[str, np.ndarray | str]:
    steps = np.arange(1, params.num_steps + 1)
    ad_tangent = numerical_tangent(prediction)[steps]
    reference = analytical.stress_strain_tangent[steps]
    reference_norm = np.linalg.norm(reference, axis=(1, 2))
    component_error = (
        100.0
        * np.abs(ad_tangent - reference)
        / reference_norm[:, np.newaxis, np.newaxis]
    )
    total_error = (
        100.0 * np.linalg.norm(ad_tangent - reference, axis=(1, 2)) / reference_norm
    )
    return {
        "mode": mode,
        "axial_strain": prediction["axial_strain"][steps],
        "dp_daxial_error_percent": component_error[:, 0, 0],
        "dp_dradial_error_percent": component_error[:, 0, 1],
        "dq_daxial_error_percent": component_error[:, 1, 0],
        "dq_dradial_error_percent": component_error[:, 1, 1],
        "tangent_norm_error_percent": total_error,
    }


def write_rows(path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_error_histories(histories, study_dir: Path) -> None:
    fieldnames = [
        "mode",
        "axial_strain",
        "dp_daxial_error_percent",
        "dp_dradial_error_percent",
        "dq_daxial_error_percent",
        "dq_dradial_error_percent",
        "tangent_norm_error_percent",
    ]
    rows = []
    for mode in ("drained", "undrained"):
        history = histories[mode]
        for index, strain in enumerate(history["axial_strain"]):
            rows.append(
                {
                    "mode": mode,
                    "axial_strain": strain,
                    **{key: history[key][index] for key in fieldnames[2:]},
                }
            )
    write_rows(study_dir / "stress_strain_tangent_error_history.csv", rows)


def plot_comparison(analytical, predictions, params: SimParams, figure_dir: Path) -> None:
    stress_ratio_fig, stress_ratio_axis = plt.subplots(
        figsize=PANEL_FIGSIZE, constrained_layout=True
    )
    volumetric_strain_fig, volumetric_strain_axis = plt.subplots(
        figsize=PANEL_FIGSIZE, constrained_layout=True
    )
    path_fig, path_axis = plt.subplots(
        figsize=PANEL_FIGSIZE, constrained_layout=True
    )
    path_labels = {"drained": "TRX CD", "undrained": "TRX CU"}
    for mode in ("drained", "undrained"):
        ref = analytical[mode]
        prediction = predictions[mode]
        has_reference = ref is not None
        marker_steps = (np.linspace(0, len(prediction) - 1, 30, dtype=int)
                        if has_reference else slice(None))
        if has_reference:
            stress_ratio_axis.plot(
                ref.axial_strain,
                ref.deviatoric_stress / ref.pressure,
                color=MODE_COLORS[mode],
                linestyle=MODE_LINESTYLES[mode],
                linewidth=1.2,
                label=rf"{mode} $q/p$ (ref.)",
            )
        stress_ratio_axis.plot(
            prediction["axial_strain"][marker_steps],
            (prediction["q_Pa"] / prediction["pressure_Pa"])[marker_steps],
            linestyle="none" if has_reference else MODE_LINESTYLES[mode],
            marker=MODE_MARKERS[mode] if has_reference else None,
            ms=4.0,
            markerfacecolor="none",
            color=MODE_COLORS[mode],
            label=rf"{mode} $q/p$ (num.)",
        )
        if has_reference:
            volumetric_strain_axis.plot(
                ref.axial_strain,
                ref.volumetric_strain,
                color=MODE_COLORS[mode],
                linewidth=1.0,
                linestyle=MODE_LINESTYLES[mode],
                label=rf"{mode} $\varepsilon_v$ (ref.)",
            )
        volumetric_strain_axis.plot(
            prediction["axial_strain"][marker_steps],
            prediction["volumetric_strain"][marker_steps],
            linestyle="none" if has_reference else MODE_LINESTYLES[mode],
            marker=MODE_MARKERS[mode] if has_reference else None,
            ms=4.0,
            markerfacecolor="none",
            color=MODE_COLORS[mode],
            label=rf"{mode} $\varepsilon_v$ (num.)",
        )
        if has_reference:
            path_axis.plot(
                ref.pressure / 1_000.0,
                ref.deviatoric_stress / 1_000.0,
                color=MODE_COLORS[mode],
                linestyle=MODE_LINESTYLES[mode],
                linewidth=1.2,
                label=f"{path_labels[mode]} (ref.)",
            )
        path_axis.plot(
            prediction["pressure_Pa"][marker_steps] / 1_000.0,
            prediction["q_Pa"][marker_steps] / 1_000.0,
            linestyle="none" if has_reference else MODE_LINESTYLES[mode],
            marker=MODE_MARKERS[mode] if has_reference else None,
            ms=4.0,
            markerfacecolor="none",
            color=MODE_COLORS[mode],
            label=f"{path_labels[mode]} (num.)",
        )
    p_line = np.linspace(0.0, 16.0, 100)
    path_axis.plot(p_line, params.material.M * p_line, color="darkred", lw=1.0, label=r"CSL $q=Mp$")
    stress_ratio_axis.set_ylim(ymax=1.0)
    stress_ratio_axis.set(xlabel=r"$\varepsilon_a$ [-]", ylabel=r"$q/p$ [-]")
    volumetric_strain_axis.set_ylim(ymax=0.25)
    volumetric_strain_axis.set(
        xlabel=r"$\varepsilon_a$ [-]", ylabel=r"$\varepsilon_v$ [-]"
    )
    path_axis.set(
        xlabel=r"$p$ [kPa]",
        ylabel=r"$q$ [kPa]",
    )
    annotate_axes(stress_ratio_axis, "(a)")
    annotate_axes(volumetric_strain_axis, "(b)")
    annotate_axes(path_axis, "(c)")
    path_axis.legend(
        frameon=False,
        ncol=1,
        loc="upper left",
        bbox_to_anchor=(0.0, 0.88),
    )
    prefix = "mcc_" if analytical["drained"] is not None else "mcc_numerical_"
    save_figure(stress_ratio_fig, f"{prefix}stress_ratio_response.png", figure_dir)
    save_figure(volumetric_strain_fig, f"{prefix}volumetric_strain_response.png", figure_dir)
    save_figure(path_fig, f"{prefix}stress_path.png", figure_dir)


def plot_heatmaps(rows, params: SimParams, figure_dir: Path) -> None:
    pairs = (
        ("ad_dp_daxial_Pa", "analytical_dp_daxial_Pa"),
        ("ad_dp_dradial_Pa", "analytical_dp_dradial_Pa"),
        ("ad_dq_daxial_Pa", "analytical_dq_daxial_Pa"),
        ("ad_dq_dradial_Pa", "analytical_dq_dradial_Pa"),
    )
    labels = (
        r"$\partial p/\partial\varepsilon_a$",
        r"$\partial p/\partial\varepsilon_r$",
        r"$\partial q/\partial\varepsilon_a$",
        r"$\partial q/\partial\varepsilon_r$",
    )
    errors_by_mode = {}
    for mode in ("drained", "undrained"):
        mode_rows = [row for row in rows if row["mode"] == mode]
        errors = np.empty((4, len(mode_rows)))
        for column, row in enumerate(mode_rows):
            analytical_tangent = np.array(
                [
                    [row[pairs[0][1]], row[pairs[1][1]]],
                    [row[pairs[2][1]], row[pairs[3][1]]],
                ]
            )
            norm = np.linalg.norm(analytical_tangent)
            for component, (ad_key, ref_key) in enumerate(pairs):
                errors[component, column] = 100.0 * (row[ad_key] - row[ref_key]) / norm
        errors_by_mode[mode] = errors
    limit = max(np.max(np.abs(errors)) for errors in errors_by_mode.values())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for axis, mode in zip(axes, ("drained", "undrained"), strict=True):
        errors = errors_by_mode[mode]
        image = axis.imshow(
            errors,
            cmap="coolwarm",
            vmin=-limit,
            vmax=limit,
            aspect="auto",
        )
        axis.set_title(mode.capitalize())
        axis.set_xlabel(r"Axial strain $\varepsilon_a$")
        axis.set_xticks(
            np.arange(len(params.sensitivity_axial_strains)),
            [f"{100 * strain:g}%" for strain in params.sensitivity_axial_strains],
        )
        axis.set_yticks(np.arange(4), labels)
        for row_index, column_index in np.ndindex(errors.shape):
            value = errors[row_index, column_index]
            color = "white" if abs(value) > 0.55 * limit else "black"
            axis.text(
                column_index,
                row_index,
                f"{value:+.3f}",
                ha="center",
                va="center",
                color=color,
            )
    colorbar = fig.colorbar(image, ax=axes, shrink=0.9)
    colorbar.set_label(
        r"Signed component error $100(D^{AD}_{ij}-D^{ref}_{ij})/\|D^{ref}\|_F$ [%]"
    )
    save_figure(fig, "mcc_tangent_error_heatmaps.png", figure_dir, dpi=200)


def plot_error_evolution(histories, figure_dir: Path) -> None:
    curves = (
        ("dp_daxial_error_percent", r"$\partial p/\partial\varepsilon_a$"),
        ("dp_dradial_error_percent", r"$\partial p/\partial\varepsilon_r$"),
        ("dq_daxial_error_percent", r"$\partial q/\partial\varepsilon_a$"),
        ("dq_dradial_error_percent", r"$\partial q/\partial\varepsilon_r$"),
    )
    panel_labels = {"drained": "(a) TRX CD", "undrained": "(b) TRX CU"}
    for mode in ("drained", "undrained"):
        fig, axis = plt.subplots(figsize=PANEL_FIGSIZE, constrained_layout=True)
        history = histories[mode]
        max_error = 0.0
        for key, label in curves:
            error = np.maximum(history[key], np.finfo(float).tiny)
            max_error = max(max_error, float(np.max(error)))
            axis.plot(history["axial_strain"], error, lw=1.0, label=label)
        axis.set_yscale("log")
        axis.set_xlabel(r"$\varepsilon_a$ [-]")
        axis.set_ylabel(r" $\|(D^\mathrm{AD}-D^\mathrm{ref})\|/D^\mathrm{ref}$ [%]")
        annotate_axes(axis, panel_labels[mode])
        if mode == "drained":
            axis.set_ylim(top=4.0 * max_error)
        else:
            axis.legend(frameon=False, ncol=2, loc="lower right")
        save_figure(fig, f"mcc_tangent_error_{mode}.png", figure_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    args = parser.parse_args()
    if args.study in ("", ".", "..") or Path(args.study).name != args.study:
        parser.error("study must be one directory name")
    study_dir = Path(__file__).resolve().parent / "output" / args.study
    cases = {}
    for run_dir in discover_runs(study_dir):
        params, reference, prediction = load_run(run_dir)
        if params.mode in cases:
            parser.error(f"multiple {params.mode} runs in {study_dir}")
        cases[params.mode] = (params, reference, prediction)
    if set(cases) != {"drained", "undrained"}:
        parser.error("analysis requires one complete drained and one complete undrained run")
    base = asdict(cases["drained"][0])
    other = asdict(cases["undrained"][0])
    base.pop("mode")
    other.pop("mode")
    if base != other:
        parser.error("drained and undrained runs must have matching inputs")
    params = cases["drained"][0]
    analytical = {mode: cases[mode][1] for mode in cases}
    predictions = {mode: cases[mode][2] for mode in cases}
    reference_modes = {mode for mode, reference in analytical.items() if reference is not None}
    if reference_modes and reference_modes != {"drained", "undrained"}:
        missing = ({"drained", "undrained"} - reference_modes).pop()
        parser.error(
            f"reference missing for {missing}; run just reference {args.study} {missing}"
        )
    figure_dir = study_dir / "figures"
    configure_plotting()
    plot_comparison(analytical, predictions, params, figure_dir)
    if not reference_modes:
        print(f"Saved numerical-only figures to {figure_dir}")
        print("Reference comparisons require both reference CSV files.")
        return
    metrics = {
        mode: comparison_metrics(
            analytical[mode],
            predictions[mode],
            params,
            is_undrained=(mode == "undrained"),
        )
        for mode in ("drained", "undrained")
    }
    write_rows(
        study_dir / "comparison_summary.csv",
        [{"run_name": mode, "mode": mode, **values} for mode, values in metrics.items()],
    )
    sensitivity_rows = [
        row
        for mode in ("drained", "undrained")
        for row in compute_tangent_sensitivities(
            mode, predictions[mode], analytical[mode], params
        )
    ]
    write_rows(study_dir / "stress_strain_tangent_sensitivities.csv", sensitivity_rows)
    plot_heatmaps(sensitivity_rows, params, figure_dir)

    histories = {
        mode: compute_tangent_error_history(mode, predictions[mode], analytical[mode], params)
        for mode in ("drained", "undrained")
    }
    write_error_histories(histories, study_dir)
    plot_error_evolution(histories, figure_dir)

    print("mode,p_NRMSE_percent,q_NRMSE_percent,eps_v_RMSE,final_q_error_percent")
    for mode, values in metrics.items():
        print(
            f"{mode},{values['p_nrmse_percent']:.6f},"
            f"{values['q_nrmse_percent']:.6f},{values['eps_v_rmse']:.6e},"
            f"{values['final_q_error_percent']:.6f}"
        )


if __name__ == "__main__":
    main()
