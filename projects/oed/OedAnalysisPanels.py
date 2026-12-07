"""Plot three oedometric responses and ideal 1D references in Kirchhoff stress."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from OedAnalysisCommon import (
    MODEL_COLORS,
    MODEL_LABELS,
    MODEL_MARKERS,
    annotate_axes,
    configure_plotting,
    discover_runs,
    dp_reference,
    load_run,
    mcc_reference,
    mui_reference,
    read_response,
    save_figure,
)


def make_figure(study_dir: Path, snapshot_stride: int) -> Path:
    runs = discover_runs(study_dir)
    if not runs:
        raise FileNotFoundError(f"no complete runs in {study_dir}")
    cases = {}
    for run_dir in runs:
        params, _, _ = load_run(run_dir)
        if params.model in cases:
            raise ValueError(f"duplicate run for {params.model}")
        cases[params.model] = read_response(run_dir, snapshot_stride)
    unknown = set(cases) - set(MODEL_COLORS)
    if unknown:
        raise ValueError(f"unsupported models: {sorted(unknown)}")

    configure_plotting()
    fig, (ax_v, ax_pq, ax_k0) = plt.subplots(
        1, 3, figsize=(11.69, 3.2), constrained_layout=True
    )
    fig.set_constrained_layout_pads(w_pad=0.02, h_pad=0.02, wspace=0.01)

    maximum_strain = max(float(case["strain"][-1]) for case in cases.values())
    ideal_strain = np.linspace(0.0, maximum_strain, 500)
    ax_v.plot(ideal_strain, -np.log1p(-ideal_strain), "k--", lw=1.6,
              label="Ideal 1D kinematics (ref.)")

    for model_index, (model, color) in enumerate(MODEL_COLORS.items()):
        if model not in cases:
            continue
        case = cases[model]
        label = MODEL_LABELS[model]
        marker_positions = np.linspace(0, len(case["strain"]) - 1, 17)
        marker_positions[1:-1] += model_index * (len(case["strain"]) - 1) / 60
        indices = np.unique(np.clip(np.rint(marker_positions).astype(int),
                                    0, len(case["strain"]) - 1))
        marker_style = dict(color=color, linestyle="None", marker=MODEL_MARKERS[model],
                            markersize=4, markeredgewidth=0.5, label=f"{label} (num.)")
        ax_v.plot(case["strain"][indices], case["eps_v"][indices], **marker_style)
        ax_pq.plot(case["p"][indices] / 1e3, case["q"][indices] / 1e3,
                   **marker_style)
        ax_k0.plot(case["strain"][indices], case["k0"][indices], **marker_style)

        ref_strain = np.linspace(0.0, float(case["strain"][-1]), 500)
        ref = None
        if model == "drucker_prager":
            ref = dp_reference(ref_strain, case["params"])
        elif model == "modified_cam_clay":
            ref = mcc_reference(ref_strain, case["params"])
        elif model == "mu_LC":
            ref = mui_reference(ref_strain, case)

        if ref is not None:
            ref_label = f"{label} 1D (ref.)"
            ax_k0.plot(ref["strain"], ref["k0"], color=color, ls="--", lw=1.5,
                       label=ref_label)
            ax_pq.plot(ref["p"] / 1e3, ref["q"] / 1e3,
                       color=color, ls="--", lw=1.5, label=ref_label)

    csl_slopes = []
    if "modified_cam_clay" in cases:
        csl_slopes.append(float(cases["modified_cam_clay"]["params"].material.mcc_M))
    if "elasto_plastic_inertial_curved" in cases:
        csl_slopes.append(float(cases["elasto_plastic_inertial_curved"]["params"].material.epi_M_csl))
    if csl_slopes:
        if not np.allclose(csl_slopes, csl_slopes[0]):
            raise ValueError("MCC and EPI use different CSL slopes; one CSL line is ambiguous")
        p_csl = np.linspace(0.0, max(float(case["p"].max()) for case in cases.values()) / 1e3, 100)
        ax_pq.plot(p_csl, csl_slopes[0] * p_csl, "k-.", lw=1.3, zorder=1,
                   label=r"CSL $q=M_{\mathrm{CSL}}p$")

    ax_v.set(xlabel=r"$\varepsilon_{a,\mathrm{eng}}$ [-]",
             ylabel=r"$\varepsilon_v$ [-]")
    ax_pq.set(xlabel=r"$p$ [kPa]", ylabel=r"$q$ [kPa]")
    ax_k0.set(xlabel=r"$\varepsilon_{a,\mathrm{eng}}$ [-]",
              ylabel=r"$K_0$ [-]")
    for axis, label in ((ax_v, "(a)"), (ax_pq, "(b)"), (ax_k0, "(c)")):
        annotate_axes(axis, label)

    kinematics_handle = ax_v.get_legend_handles_labels()[0][0]
    ax_v.legend([kinematics_handle], ["Ideal 1D kinematics (ref.)"], fontsize=7,
                frameon=True, facecolor="white", framealpha=0.85,
                loc="upper left", bbox_to_anchor=(0.03, 0.96))
    ax_pq.legend(fontsize=6, frameon=True, facecolor="white", framealpha=0.85,
                 loc="upper left", bbox_to_anchor=(0.03, 0.96), ncol=2)
    figure_dir = study_dir / "figures"
    name = "oed_response_comparison.png"
    save_figure(fig, name, figure_dir)
    return figure_dir / name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_dir", nargs="?", type=Path,
                        default=Path(__file__).resolve().parent / "output" / "models")
    parser.add_argument("--snapshot-stride", type=int, default=1)
    args = parser.parse_args()
    if args.snapshot_stride < 1:
        parser.error("--snapshot-stride must be positive")
    path = make_figure(args.study_dir, args.snapshot_stride)
    print(f"Saved {path} and {path.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
