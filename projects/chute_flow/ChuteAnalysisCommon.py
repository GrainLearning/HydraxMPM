"""Shared configuration and I/O for granular chute-flow analyses."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams

from dataclasses import dataclass
from SimParams import SimParams

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
AVERAGING_START = 8.0
AVERAGING_END = 10.0
HISTORY_END = 12.0
MODEL_COLORS = {
    "drucker_prager": "#0072B2",
    "mu_LC": "#009E73",
    "mu_phi": "#D55E00",
    "newtonfluid": "#CC79A7",
    "elasto_plastic_inertial_curved": "#E69F00",
}
MODEL_LABELS = {
    "drucker_prager": "DP (num.)",
    "mu_LC": r"$\mu(I)$ reg.",
    "mu_phi": r"$\mu(I)$ reg.",
    "newtonfluid": "Newtonian (num.)",
    "elasto_plastic_inertial_curved": "EPI (num.)",
}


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


def annotate_axes(ax: plt.Axes, label: str) -> None:
    """Add annotation to the top-left corner of an axis."""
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


def annotate_figure_side(fig: plt.Figure, label: str | None) -> None:
    """Place an optional panel label beside the upper-left edge of a figure."""
    if not label:
        return
    if len(label) == 1 and label.isalpha():
        label = f"({label})"
    fig.text(
        -0.035, 0.96, label,
        fontsize=13, fontfamily="serif", verticalalignment="top",
        bbox=dict(facecolor="0.8", alpha=0.5, edgecolor="none", pad=3.0),
    )


def discover_runs(study_dir: Path) -> list[Path]:
    """Return complete runs in stable order and report partial runs."""
    if not study_dir.is_dir():
        raise FileNotFoundError(f"study directory does not exist: {study_dir}")
    complete = []
    for run_dir in sorted(path for path in study_dir.iterdir() if path.is_dir()):
        if not (run_dir / "config.json").is_file():
            continue
        manifest_path = run_dir / "manifest.json"
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.is_file()
            else {}
        )
        if manifest.get("status") == "complete":
            complete.append(run_dir)
        else:
            print(f"Skipping incomplete run: {run_dir.name}")
    return complete


def load_config(run_dir: Path) -> SimParams:
    """Read one run's saved input parameters, including incomplete runs."""
    return SimParams(
        **json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    )


def load_study_cases(study_dir: Path) -> tuple[list[dict], dict[str, SimParams]]:
    """Describe complete runs for the saved-state analysis scripts."""
    run_dirs = discover_runs(study_dir)
    if not run_dirs:
        raise ValueError(f"no complete runs in {study_dir}")
    parameters = {run_dir.name: load_config(run_dir) for run_dir in run_dirs}
    layout_run = next(
        (path for path in run_dirs if parameters[path.name].model == "mu_LC"),
        run_dirs[0],
    )
    cases = []
    for run_dir in run_dirs:
        name = run_dir.name
        params = parameters[name]
        cases.append(
            {
                "name": name,
                "model": params.model,
                "legend": name,
                "directory": run_dir,
                "plot_bagnold": params.model == "mu_LC",
                "layout_source": run_dir == layout_run,
            }
        )
    return cases, parameters


def load_csv(path: Path) -> np.ndarray:
    """Load a named-column CSV and always return a one-dimensional array."""
    if not path.exists():
        raise FileNotFoundError(f"missing postprocessing input: {path}")
    data = np.genfromtxt(path, delimiter=",", names=True)
    if data.dtype.names is None:
        raise ValueError(f"CSV has no named columns: {path}")
    return np.atleast_1d(data)


def load_velocity_history(output_dir: Path) -> np.ndarray:
    """Load the velocity history written with a run."""
    history = load_csv(output_dir / "mean_velocity.csv")
    required = {"time", "mean_speed", "mean_vx"}
    if not required.issubset(history.dtype.names or ()):
        raise ValueError(f"invalid velocity history in {output_dir}")
    return history


def load_steady_measurements(run_dir: Path) -> dict:
    """Read depth and packing measured from saved grid snapshots."""
    path = run_dir / "steady_measurements.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 3:
        raise ValueError(f"rerun analysis-time-average to refresh {path}")
    for name in (
        "flow_depth",
        "solid_fraction",
        "volume_equivalent_depth",
        "geometric_solid_fraction",
    ):
        value = data[name]
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"invalid {name} in {path}")
    if data["solid_fraction"] > 1.0:
        raise ValueError(f"invalid solid_fraction in {path}")
    return data


def make_bagnold_parameters(parameters: SimParams, run_dir: Path) -> BagnoldParameters:
    """Use measured steady geometry and packing for one run's reference."""
    material = parameters.material
    measured = load_steady_measurements(run_dir)
    return BagnoldParameters(
        height=measured["flow_depth"],
        grain_diameter=material.grain_diameter,
        grain_density=material.grain_density,
        solid_fraction=measured["solid_fraction"],
        chute_angle_deg=parameters.chute_angle_deg,
        static_friction_angle_deg=material.static_friction_angle_deg,
        dynamic_friction_angle_deg=material.dynamic_friction_angle_deg,
        inertial_number_scale=material.I_0,
        gravity=float(np.linalg.norm(np.asarray(parameters.gravity))),
    )


def grid_depth_profile(
    fields: np.ndarray,
    field_name: str,
    parameters: SimParams,
    flow_depth: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Average one projected nodal field across periodic x nodes at each depth."""
    surface_y = parameters.base_y + flow_depth
    supported = (
        np.asarray(fields["physical_node"], dtype=bool)
        & (fields["support_fraction"] > 0.0)
        & (fields["y"] >= parameters.base_y - 1.0e-9)
        & (fields["y"] <= surface_y + 1.0e-9)
        & np.isfinite(fields[field_name])
    )
    if not np.any(supported):
        raise ValueError(f"no supported values available for {field_name}")
    supported_y = np.asarray(fields["y"], dtype=float)[supported]
    supported_values = np.asarray(fields[field_name], dtype=float)[supported]
    y = np.unique(supported_y)
    values = np.asarray(
        [np.mean(supported_values[np.isclose(supported_y, level)]) for level in y]
    )
    return y, values


@dataclass
class BagnoldParameters:
    """Bagnold inputs: lengths [m], density [kg/m³], angles [deg], g [m/s²]."""

    # Geometry
    height: float

    # Material and μ(I) rheology
    grain_diameter: float
    grain_density: float
    solid_fraction: float
    static_friction_angle_deg: float
    dynamic_friction_angle_deg: float
    inertial_number_scale: float

    # Forcing
    gravity: float
    chute_angle_deg: float

    @property
    def bulk_density(self) -> float:
        return self.grain_density * self.solid_fraction

    @property
    def slope_friction(self) -> float:
        return float(np.tan(np.deg2rad(self.chute_angle_deg)))

    @property
    def static_friction_coefficient(self) -> float:
        return float(np.tan(np.deg2rad(self.static_friction_angle_deg)))

    @property
    def dynamic_friction_coefficient(self) -> float:
        return float(np.tan(np.deg2rad(self.dynamic_friction_angle_deg)))

    @property
    def inertial_number(self) -> float:
        if (
            not self.static_friction_coefficient
            < self.slope_friction
            < self.dynamic_friction_coefficient
        ):
            raise ValueError(
                "A steady local-mu(I) Bagnold solution requires "
                "mu_s < tan(theta) < mu_d"
            )
        return self.inertial_number_scale * (
            (self.slope_friction - self.static_friction_coefficient)
            / (self.dynamic_friction_coefficient - self.slope_friction)
        )

    @property
    def velocity_prefactor(self) -> float:
        theta = np.deg2rad(self.chute_angle_deg)
        return (
            2.0
            * self.inertial_number
            / (3.0 * self.grain_diameter)
            * np.sqrt(self.solid_fraction * self.gravity * np.cos(theta))
        )

    @property
    def mean_velocity(self) -> float:
        theta = np.deg2rad(self.chute_angle_deg)
        return (
            2.0
            / 5.0
            * self.inertial_number
            / self.grain_diameter
            * np.sqrt(self.solid_fraction * self.gravity * np.cos(theta))
            * self.height**1.5
        )

    @property
    def surface_velocity(self) -> float:
        return self.velocity_prefactor * self.height**1.5


def evaluate_bagnold(y: np.ndarray, params: BagnoldParameters) -> dict[str, np.ndarray]:
    """Evaluate velocity, shear rate, and lithostatic pressure at heights ``y``."""
    y = np.asarray(y, dtype=float)
    y_clipped = np.clip(y, 0.0, params.height)
    depth = params.height - y_clipped
    theta = np.deg2rad(params.chute_angle_deg)
    shear_rate = (
        params.inertial_number
        / params.grain_diameter
        * np.sqrt(params.solid_fraction * params.gravity * np.cos(theta) * depth)
    )
    velocity = params.velocity_prefactor * (params.height**1.5 - depth**1.5)
    pressure = params.bulk_density * params.gravity * np.cos(theta) * depth
    return {
        "y": y,
        "velocity": velocity,
        "shear_rate": shear_rate,
        "pressure": pressure,
        "inertial_number": np.full_like(y, params.inertial_number),
        "stress_ratio": np.full_like(y, params.slope_friction),
    }


def velocity_reference(
    parameters: SimParams, output_dir: Path, flow_depth: float
) -> tuple[np.ndarray, np.ndarray, float, str] | None:
    """Return a steady profile, mean speed, and label for supported laws."""
    if parameters.model in ("mu_LC", "mu_phi"):
        profile_path = output_dir / "bagnold_reference.csv"
        if not profile_path.is_file():
            return None
        profile = load_csv(profile_path)
        with (output_dir / "bagnold_summary.csv").open(newline="") as stream:
            summary = {row["metric"]: float(row["value"]) for row in csv.DictReader(stream)}
        return (
            np.asarray(profile["velocity"], dtype=float),
            parameters.base_y + np.asarray(profile["y"], dtype=float),
            summary["mean_velocity"],
            "Bagnold ref.",
        )
    if parameters.model == "newtonfluid":
        height = flow_depth
        depth = np.linspace(0.0, height, 401)
        acceleration = 9.81 * np.sin(np.deg2rad(parameters.chute_angle_deg))
        coefficient = (
            parameters.bulk_density * acceleration
            / (2.0 * parameters.material.newton_viscosity)
        )
        return (
            coefficient * (2.0 * height * depth - depth**2),
            parameters.base_y + depth,
            2.0 * coefficient * height**2 / 3.0,
            "Newtonian reference",
        )
    return None


def structured_field(
    data: np.ndarray,
    name: str,
    periodic_x_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reshape a supported nodal column and close the periodic x boundary."""
    physical = np.asarray(data["physical_node"], dtype=bool)
    x = np.unique(np.asarray(data["x"])[physical])
    y = np.unique(np.asarray(data["y"])[physical])
    field = np.full((y.size, x.size), np.nan)
    for row in np.atleast_1d(data):
        if not bool(row["physical_node"]) or row["support_fraction"] <= 0.0:
            continue
        ix = int(np.argmin(abs(x - row["x"])))
        iy = int(np.argmin(abs(y - row["y"])))
        field[iy, ix] = row[name]
    x = np.append(x, periodic_x_max)
    field = np.column_stack([field, field[:, 0]])
    return x, y, field

