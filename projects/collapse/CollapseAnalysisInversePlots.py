"""Plot saved collapse inverse analyses for either AD mode."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jax
import matplotlib.pyplot as plt
import numpy as np
from CollapseAnalysisCommon import FIGSIZE, PROJECT_DIR, configure_plotting, save_figure

import hydraxmpm as hdx
from CollapseInverseCheckpoint import ITERATION_FILE_PREFIX
from CollapseRun import DEFAULT_PARAMS, project_nodal_volume_fraction_field, simulate_collapse
from SimParams import SimParams

FIGURES_DIR = PROJECT_DIR / "output" / "inverse" / "fit" / "figures"
FIELD_ERROR_FLOOR = 1.0e-12


def plot_loss_history(
    loss_history: Sequence[float],
    *,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot normalized inverse loss against optimizer iteration."""
    loss = np.asarray(loss_history, dtype=np.float32)
    if loss.ndim != 1 or loss.size == 0:
        raise ValueError("loss_history must be a nonempty one-dimensional sequence")

    iterations = np.arange(loss.size)
    positive_loss = np.maximum(loss, np.finfo(float).tiny)
    fig, axis = plt.subplots(figsize=FIGSIZE, constrained_layout=True)
    axis.semilogy(
        iterations,
        positive_loss,
        color="black",
        linewidth=1.2,
        marker="o",
        markersize=3.5,
        markerfacecolor="white",
    )
    axis.set(
        xlabel="Iteration [-]",
        ylabel=r"Normalized loss $L$ [-]",
        xlim=(0, max(loss.size - 1, 1)),
    )
    return save_figure(fig, output_dir, "collapse_inverse_loss.png")


def plot_parameter_history(
    parameter_history: dict[str, Sequence[float]],
    *,
    reference_parameters: dict[str, float],
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot each identified material-parameter trajectory."""
    if not parameter_history:
        raise ValueError("parameter_history must not be empty")
    labels = {
        "friction_angle": r"Friction angle $\phi$ [$^\circ$]",
        "cohesion": r"Cohesion $c_0$ [Pa]",
        "base_friction": r"Base friction $\mu_b$ [-]",
    }
    count = len(parameter_history)
    fig, axes = plt.subplots(
        1, count, figsize=(FIGSIZE[0] * count, FIGSIZE[1]), constrained_layout=True
    )
    axes = np.atleast_1d(axes)
    for axis, (key, values) in zip(axes, parameter_history.items(), strict=True):
        history = np.asarray(values, dtype=np.float32)
        if history.ndim != 1 or history.size == 0:
            raise ValueError(f"history for {key} must be nonempty")
        iterations = np.arange(history.size)
        axis.plot(
            iterations,
            history,
            color="#0072B2",
            linewidth=1.2,
            marker="o",
            markersize=3.5,
            markerfacecolor="white",
            label="Inferred",
        )
        axis.axhline(
            reference_parameters[key],
            color="darkred",
            linestyle="--",
            linewidth=1.0,
            label="Reference",
        )
        axis.set(
            xlabel="Iteration [-]",
            ylabel=labels[key],
            xlim=(0, max(history.size - 1, 1)),
        )
        axis.legend(frameon=False)
    return save_figure(fig, output_dir, "collapse_inverse_parameter.png")


def project_volume_fraction(
    final_state: Any,
    *,
    params: SimParams = DEFAULT_PARAMS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project actual solid volume fraction with the configured P2G mapping."""
    domain = hdx.GridDomain.create(params.origin, params.end, params.cell_size, padding=0)
    volume_fraction = project_nodal_volume_fraction_field(final_state, params=params)
    position_mesh = domain.position_mesh
    return (
        np.asarray(jax.device_get(position_mesh[..., 0])),
        np.asarray(jax.device_get(position_mesh[..., 1])),
        np.asarray(jax.device_get(volume_fraction.reshape(domain.grid_size))),
    )


def simulate_volume_fraction(
    friction_angle: float,
    *,
    cohesion: float,
    base_friction: float,
    num_steps: int,
    params: SimParams = DEFAULT_PARAMS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run one collapse and return its field and runout extent."""
    result = simulate_collapse(
        fric_angle=friction_angle,
        c0=cohesion,
        base_friction=base_friction,
        params=params,
        num_steps=num_steps,
        compute_local=False,
        return_final_state=True,
    )
    final_state = result["final_state"]
    runout_distance = result["global"]["final_runout_distance"]
    right_extent = float(jax.device_get(params.origin[0] + 2.0 * params.cell_size + runout_distance))
    return (*project_volume_fraction(final_state, params=params), right_extent)


def simulate_height_profile(
    friction_angle: float,
    *,
    cohesion: float,
    base_friction: float,
    num_steps: int,
    params: SimParams = DEFAULT_PARAMS,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run one collapse and return its bulk height profile and endpoint."""
    result = simulate_collapse(
        fric_angle=friction_angle,
        c0=cohesion,
        base_friction=base_friction,
        params=params,
        num_steps=num_steps,
        compute_local=False,
        compute_height_profile=True,
    )
    profile = np.asarray(jax.device_get(result["height_profile"]), dtype=np.float32)
    x = params.origin[0] + params.cell_size * np.arange(profile.size, dtype=np.float32)
    active = np.flatnonzero(profile >= 2.0 * params.cell_size)
    endpoint = float(x[active[-1]]) if active.size else float(params.origin[0])
    return x, profile, endpoint


def plot_height_profile_comparison(
    identified_friction_angle: float,
    *,
    identified_cohesion: float,
    identified_base_friction: float,
    reference_friction_angle: float,
    reference_cohesion: float,
    reference_base_friction: float,
    num_steps: int,
    output_dir: Path = FIGURES_DIR,
    params: SimParams = DEFAULT_PARAMS,
) -> Path:
    """Plot reference and inferred bulk height profiles over their bulk extent."""
    x_ref, reference, reference_endpoint = simulate_height_profile(
        reference_friction_angle,
        cohesion=reference_cohesion,
        base_friction=reference_base_friction,
        num_steps=num_steps,
        params=params,
    )
    x_identified, identified, identified_endpoint = simulate_height_profile(
        identified_friction_angle,
        cohesion=identified_cohesion,
        base_friction=identified_base_friction,
        num_steps=num_steps,
        params=params,
    )
    if not np.array_equal(x_ref, x_identified):
        raise ValueError("reference and identified height-profile grids differ")
    endpoint = max(reference_endpoint, identified_endpoint)
    mask = x_ref <= endpoint
    relative_l2_error = np.linalg.norm(identified[mask] - reference[mask]) / max(
        np.linalg.norm(reference[mask]), FIELD_ERROR_FLOOR
    )

    fig, axis = plt.subplots(figsize=FIGSIZE, constrained_layout=True)
    axis.plot(x_ref[mask], reference[mask], color="black", label="Ground truth")
    axis.plot(
        x_ref[mask],
        identified[mask],
        color="#0072B2",
        linestyle="--",
        label=rf"Inferred ($L_2={relative_l2_error:.2e}$)",
    )
    axis.set(
        xlabel=r"$x$ [m]",
        ylabel=r"Equivalent solid height $h_v(x)$ [m]",
        xlim=(params.origin[0], endpoint),
        ylim=(params.origin[1], params.end[1]),
    )
    axis.legend(frameon=False)
    return save_figure(fig, output_dir, "collapse_inverse_height_profile.png")


def plot_volume_fraction_error(
    identified_friction_angle: float,
    *,
    identified_cohesion: float,
    identified_base_friction: float,
    reference_friction_angle: float,
    reference_cohesion: float,
    reference_base_friction: float,
    num_steps: int,
    output_dir: Path = FIGURES_DIR,
    params: SimParams = DEFAULT_PARAMS,
) -> Path:
    """Plot ground-truth, identified, and signed-error volume-fraction fields."""
    x_ref, y_ref, reference, reference_extent = simulate_volume_fraction(
        reference_friction_angle,
        cohesion=reference_cohesion,
        base_friction=reference_base_friction,
        num_steps=num_steps,
        params=params,
    )
    identified_result = simulate_volume_fraction(
        identified_friction_angle,
        cohesion=identified_cohesion,
        base_friction=identified_base_friction,
        num_steps=num_steps,
        params=params,
    )
    x_identified, y_identified, identified, identified_extent = identified_result
    if reference.shape != identified.shape:
        raise ValueError("reference and identified volume-fraction grids differ")
    if not (
        np.array_equal(x_ref, x_identified) and np.array_equal(y_ref, y_identified)
    ):
        raise ValueError("reference and identified grid coordinates differ")

    crop_extent = min(params.end[0], max(reference_extent, identified_extent))
    crop_mask = x_ref <= crop_extent
    error = identified - reference
    cropped_error = error[crop_mask]
    cropped_reference = reference[crop_mask]
    cropped_identified = identified[crop_mask]
    relative_l2_error = np.linalg.norm(cropped_error) / max(
        np.linalg.norm(cropped_reference),
        FIELD_ERROR_FLOOR,
    )
    field_limit = max(
        float(np.max(cropped_reference)),
        float(np.max(cropped_identified)),
        FIELD_ERROR_FLOOR,
    )
    error_limit = max(float(np.max(np.abs(cropped_error))), FIELD_ERROR_FLOOR)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=[FIGSIZE[0] * 3, FIGSIZE[1] * 2],
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )
    reference_map = axes[0].pcolormesh(
        x_ref,
        y_ref,
        reference,
        shading="nearest",
        cmap="viridis",
        vmin=0.0,
        vmax=field_limit,
    )
    axes[1].pcolormesh(
        x_ref,
        y_ref,
        identified,
        shading="nearest",
        cmap="viridis",
        vmin=0.0,
        vmax=field_limit,
    )
    error_map = axes[2].pcolormesh(
        x_ref,
        y_ref,
        error,
        shading="nearest",
        cmap="RdBu_r",
        vmin=-error_limit,
        vmax=error_limit,
    )
    axes[0].set_title("Ground truth", fontsize=11)
    axes[1].set_title("Inferred", fontsize=11)
    axes[2].set_title(
        rf"Error ($L_2={relative_l2_error:.2e}$)",
        fontsize=11,
    )
    for axis in axes:
        axis.set(
            xlabel=r"$x$ [m]",
            xlim=(params.origin[0], crop_extent),
            ylim=(params.origin[1], params.end[1]),
        )
        axis.set_aspect("equal")
        axis.grid(False)
    axes[0].set_ylabel(r"$y$ [m]")

    field_colorbar = fig.colorbar(
        reference_map,
        ax=axes[:2],
        orientation="horizontal",
        pad=0.08,
        fraction=0.12,
        aspect=30,
    )
    field_colorbar.set_label(r"Volume fraction $\varphi$ [-]", fontsize=9)
    field_colorbar.ax.tick_params(labelsize=8)
    error_colorbar = fig.colorbar(
        error_map,
        ax=axes[2],
        orientation="horizontal",
        pad=0.08,
        fraction=0.12,
        aspect=15,
    )
    error_colorbar.set_label(r"$\varphi_{id}-\varphi_{ref}$ [-]", fontsize=9)
    error_colorbar.ax.tick_params(labelsize=8)
    return save_figure(
        fig,
        output_dir,
        "collapse_inverse_volume_fraction_error.png",
    )


def create_inverse_plots(
    *,
    loss_history: Sequence[float],
    parameter_history: dict[str, Sequence[float]],
    reference_parameters: dict[str, float],
    identified_friction_angle: float,
    identified_cohesion: float,
    identified_base_friction: float,
    reference_friction_angle: float,
    reference_cohesion: float,
    reference_base_friction: float,
    measure_keys: Sequence[str] = (),
    num_steps: int,
    output_dir: str | Path = FIGURES_DIR,
    params: SimParams = DEFAULT_PARAMS,
) -> dict[str, Path]:
    """Create inverse-analysis figures for the selected measures."""
    configure_plotting()
    destination = Path(output_dir)
    paths = {
        "loss": plot_loss_history(loss_history, output_dir=destination),
        "parameter": plot_parameter_history(
            parameter_history,
            reference_parameters=reference_parameters,
            output_dir=destination,
        ),
        "volume_fraction_error": plot_volume_fraction_error(
            identified_friction_angle,
            identified_cohesion=identified_cohesion,
            identified_base_friction=identified_base_friction,
            reference_friction_angle=reference_friction_angle,
            reference_cohesion=reference_cohesion,
            reference_base_friction=reference_base_friction,
            num_steps=num_steps,
            output_dir=destination,
            params=params,
        ),
    }
    if "terminal_height_profile" in measure_keys:
        paths["height_profile"] = plot_height_profile_comparison(
            identified_friction_angle,
            identified_cohesion=identified_cohesion,
            identified_base_friction=identified_base_friction,
            reference_friction_angle=reference_friction_angle,
            reference_cohesion=reference_cohesion,
            reference_base_friction=reference_base_friction,
            num_steps=num_steps,
            output_dir=destination,
            params=params,
        )
    for name, path in paths.items():
        print(f"saved {name} figure: {path}")
    return paths


def load_inverse_plot_data(run_dir: Path):
    """Use the longest saved history, whether the run has finished or not."""
    config = json.loads((run_dir / "config.json").read_text())
    parameter_keys = tuple(config["resolved"]["parameters"])
    measure_keys = tuple(config["resolved"]["measures"])
    forward_steps = int(config["inverse"]["forward_steps"])
    candidates = []

    result_path = run_dir / "result.json"
    if result_path.is_file():
        result = json.loads(result_path.read_text())
        if "parameter_history" in result:
            recovered = result["recovered"]
            if not isinstance(recovered, dict):
                if len(parameter_keys) != 1:
                    raise ValueError("scalar recovered value requires one parameter")
                recovered = {parameter_keys[0]: recovered}
            history = result["loss_history"]
            candidates.append((
                len(history), 1, result_path, history,
                result["parameter_history"], recovered,
            ))

    iteration_dir = run_dir / "iterations"
    checkpoints = sorted(
        (
            path for path in iteration_dir.glob(f"{ITERATION_FILE_PREFIX}*.npz")
            if path.stem.removeprefix(ITERATION_FILE_PREFIX).isdigit()
        ),
        key=lambda path: int(path.stem.removeprefix(ITERATION_FILE_PREFIX)),
    )
    if checkpoints:
        checkpoint_path = checkpoints[-1]
        with np.load(checkpoint_path, allow_pickle=False) as archive:
            required = {
                "loss_history", "parameter_history", "parameter_keys",
                "measure_keys", "best_theta", "forward_steps",
            }
            missing = required - set(archive.files)
            if missing:
                raise ValueError(
                    f"{checkpoint_path} lacks plotting data: {sorted(missing)}"
                )
            stored_parameters = tuple(str(key) for key in archive["parameter_keys"])
            stored_measures = tuple(str(key) for key in archive["measure_keys"])
            if stored_parameters != parameter_keys or stored_measures != measure_keys:
                raise ValueError(f"{checkpoint_path} does not match the run configuration")
            if int(archive["forward_steps"]) != forward_steps:
                raise ValueError(f"{checkpoint_path} has a different forward horizon")
            history = np.asarray(archive["loss_history"], dtype=np.float64).tolist()
            values = np.asarray(archive["parameter_history"], dtype=np.float64)
            best_theta = np.asarray(archive["best_theta"], dtype=np.float64)
            if values.shape != (len(parameter_keys), len(history)):
                raise ValueError(f"{checkpoint_path} has an invalid parameter history")
            if best_theta.shape != (len(parameter_keys),):
                raise ValueError(f"{checkpoint_path} has invalid best parameters")
            candidates.append((
                len(history), 0, checkpoint_path, history,
                {key: values[index].tolist()
                 for index, key in enumerate(parameter_keys)},
                dict(zip(parameter_keys, best_theta.tolist(), strict=True)),
            ))

    if not candidates:
        raise ValueError(
            f"no saved parameter history in {run_dir}; "
            "use a run with result.json or an iteration checkpoint"
        )
    _, _, source, history, parameter_history, recovered = max(
        candidates, key=lambda item: (item[0], item[1])
    )
    if not history or not np.all(np.isfinite(history)):
        raise ValueError(f"{source} has an empty or nonfinite loss history")
    if set(parameter_history) != set(parameter_keys) or set(recovered) != set(parameter_keys):
        raise ValueError(f"{source} has parameters that differ from the run configuration")
    if any(
        len(parameter_history[key]) != len(history)
        or not np.all(np.isfinite(parameter_history[key]))
        or not np.isfinite(recovered[key])
        for key in parameter_keys
    ):
        raise ValueError(f"{source} has incomplete or nonfinite parameter data")
    return config, history, parameter_history, recovered, source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--dry-run", action="store_true", help="inspect saved data without plotting")
    parser.add_argument(
        "--field-comparison",
        action="store_true",
        help="rerun reference and inferred simulations for field comparison plots",
    )
    args = parser.parse_args()
    for label, value in (("study", args.study), ("run-name", args.run_name)):
        if value in ("", ".", "..") or Path(value).name != value:
            parser.error(f"{label} must be one directory name")
    run_dir = PROJECT_DIR / "output" / args.study / args.run_name
    if any(path.is_symlink() for path in (run_dir.parent.parent, run_dir.parent, run_dir)):
        parser.error("output path must not contain a symlink")
    if not run_dir.is_dir():
        parser.error(f"run directory does not exist: {run_dir}")
    config, history, parameter_history, recovered, source = load_inverse_plot_data(run_dir)
    print(f"Using {len(history)} saved iterations from {source}")
    if args.dry_run:
        return
    figure_dir = run_dir / "figures"
    if figure_dir.is_symlink():
        parser.error(f"figure directory must not be a symlink: {figure_dir}")
    reference = {
        "friction_angle": float(config["simulation"]["material"]["friction_angle_deg"]),
        "cohesion": float(config["simulation"]["material"]["cohesion"]),
        "base_friction": float(config["simulation"]["base_friction"]),
    }
    params = SimParams(**config["simulation"])
    if not args.field_comparison:
        configure_plotting()
        loss_path = plot_loss_history(history, output_dir=figure_dir)
        print(f"saved loss figure: {loss_path}", flush=True)
        parameter_path = plot_parameter_history(
            parameter_history, reference_parameters=reference, output_dir=figure_dir
        )
        print(f"saved parameter figure: {parameter_path}", flush=True)
        return
    print(
        "Running reference and inferred simulations for field comparison "
        f"({config['inverse']['forward_steps']} steps each)...",
        flush=True,
    )
    create_inverse_plots(
        loss_history=history,
        parameter_history=parameter_history,
        reference_parameters=reference,
        identified_friction_angle=float(
            recovered.get("friction_angle", reference["friction_angle"])
        ),
        identified_cohesion=float(recovered.get("cohesion", reference["cohesion"])),
        identified_base_friction=float(recovered.get("base_friction", reference["base_friction"])),
        reference_friction_angle=reference["friction_angle"],
        reference_cohesion=reference["cohesion"],
        reference_base_friction=reference["base_friction"],
        measure_keys=config["resolved"]["measures"],
        num_steps=int(config["inverse"]["forward_steps"]),
        output_dir=figure_dir,
        params=params,
    )


if __name__ == "__main__":
    main()
