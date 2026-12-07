"""Read one saved oedometric run."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from SimParams import SimParams

A4_FIGSIZE = (11.69 * 2 / 3, 8.27 / 3)
PANEL_FIGSIZE = (A4_FIGSIZE[0] / 2, A4_FIGSIZE[1])
MODEL_COLORS = {
    "drucker_prager": "#0072B2",
    "modified_cam_clay": "#D55E00",
    "mu_LC": "#009E73",
    "elasto_plastic_inertial_curved": "#CC79A7",
}
MODEL_LABELS = {
    "drucker_prager": "DP",
    "modified_cam_clay": "MCC",
    "mu_LC": r"$\mu(I)$",
    "elasto_plastic_inertial_curved": "EPI",
}
MODEL_MARKERS = {
    "drucker_prager": "o",
    "modified_cam_clay": "s",
    "mu_LC": "^",
    "elasto_plastic_inertial_curved": "D",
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


def annotate_axes(ax, label: str) -> None:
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


def discover_runs(study_dir: Path):
    study_dir = Path(study_dir)
    complete = []
    for run_dir in sorted(path for path in study_dir.iterdir() if path.is_dir()):
        if not (run_dir / "config.json").exists():
            continue
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.exists():
            print(f"Skipping {run_dir.name}: no manifest")
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "complete":
            print(f"Skipping {run_dir.name}: {manifest.get('status', 'unknown')}")
            continue
        complete.append(run_dir)
    return complete


def load_run(run_dir: Path):
    run_dir = Path(run_dir)
    saved_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    config = SimParams.from_saved(saved_config)
    history = np.genfromtxt(run_dir / "history.csv", delimiter=",", names=True)
    snapshots = sorted((run_dir / "particle_states").glob("step_*.npz"))
    if not snapshots:
        raise FileNotFoundError(f"no particle snapshots in {run_dir}")
    return config, np.atleast_1d(history), snapshots


def stress_quantities(mean_stress: np.ndarray) -> tuple[float, float, float, float]:
    """Return vertical, horizontal, p and invariant q of mean Kirchhoff stress."""
    mean_stress = 0.5 * (mean_stress + mean_stress.T)
    vertical = float(mean_stress[2, 2])
    horizontal = float(0.5 * (mean_stress[0, 0] + mean_stress[1, 1]))
    pressure = float(np.trace(mean_stress) / 3.0)
    deviator = mean_stress - pressure * np.eye(3)
    q = float(np.sqrt(1.5 * np.sum(deviator * deviator)))
    return vertical, horizontal, pressure, q


def read_response(run_dir: Path, snapshot_stride: int) -> dict:
    params, history, paths = load_run(run_dir)
    by_step = {int(row["step"]): row for row in history}
    sampled = paths[::snapshot_stride]
    if sampled[-1] != paths[-1]:
        sampled.append(paths[-1])

    with np.load(paths[0]) as initial:
        if int(initial["step"]) != 0:
            raise ValueError(f"{run_dir}: step-zero snapshot is required")
        volume0 = np.asarray(initial["volume"], dtype=float)
        mass0 = np.asarray(initial["mass"], dtype=float)
    if volume0.ndim != 1 or np.any(volume0 <= 0) or not np.all(np.isfinite(volume0)):
        raise ValueError(f"{run_dir}: invalid initial particle volumes")
    initial_total_volume = float(np.sum(volume0))

    rows = []
    for path in sampled:
        with np.load(path) as snapshot:
            step = int(snapshot["step"])
            volume = np.asarray(snapshot["volume"], dtype=float)
            stress = np.asarray(snapshot["stress"], dtype=float)
        if volume.shape != volume0.shape or stress.shape != (volume0.size, 3, 3):
            raise ValueError(f"{path}: particle count or stress shape changed")
        if np.any(volume <= 0) or not np.all(np.isfinite(volume)) or not np.all(np.isfinite(stress)):
            raise ValueError(f"{path}: invalid particle volume or stress")
        if step not in by_step:
            raise ValueError(f"{path}: no matching history row")

        total_volume = float(np.sum(volume))
        # tau_p = J_p sigma_p, so weight by each particle's reference volume.
        mean_kirchhoff = np.einsum("n,nij->ij", volume0, stress) / initial_total_volume
        vertical, horizontal, pressure, q = stress_quantities(mean_kirchhoff)
        strain = float(by_step[step]["engineering_axial_strain"])
        rows.append((strain, np.log(initial_total_volume / total_volume),
                     vertical, horizontal, pressure, q))

    response = np.asarray(rows, dtype=float)
    if np.any(np.diff(response[:, 0]) < 0) or np.any(response[:, 0] >= 1):
        raise ValueError(f"{run_dir}: invalid or nonmonotone axial strain")
    if np.any(response[:, 2] <= 0):
        raise ValueError(f"{run_dir}: nonpositive vertical stress prevents K0")
    return {
        "params": params,
        "strain": response[:, 0],
        "eps_v": response[:, 1],
        "p": response[:, 4],
        "q": response[:, 5],
        "k0": response[:, 3] / response[:, 2],
        "initial_density": float(np.sum(mass0) / initial_total_volume),
    }


def reference_from_cauchy(strain: np.ndarray, p: np.ndarray, q: np.ndarray) -> dict:
    """Convert homogeneous 1D Cauchy stresses to the paper's Kirchhoff measure."""
    J = 1.0 - strain
    p_k = J * p
    q_k = J * q
    sigma_v = p_k + 2.0 * q_k / 3.0
    sigma_h = p_k - q_k / 3.0
    return {
        "strain": strain,
        "p": p_k,
        "q": q_k,
        "k0": sigma_h / sigma_v,
    }


def dp_reference(strain: np.ndarray, params: SimParams) -> dict:
    mat = params.material
    K = float(mat.bulk_modulus)
    nu = float(mat.poisson_ratio)
    G = 3.0 * K * (1.0 - 2.0 * nu) / (2.0 * (1.0 + nu))
    M_dp = float(np.sqrt(3.0) * mat.static_friction_coefficient)
    eps = -np.log1p(-strain)
    p = float(params.initial_confining_pressure) + K * eps
    q = np.minimum(2.0 * G * eps, M_dp * p)
    result = reference_from_cauchy(strain, p, q)
    result["cone_k0"] = (3.0 - M_dp) / (3.0 + 2.0 * M_dp)
    return result


def mcc_reference(strain: np.ndarray, params: SimParams) -> dict:
    """Integrate the associated MCC 1D continuum ODE from isotropic OCR=1."""
    mat = params.material
    M = float(mat.mcc_M)
    lam = float(mat.mcc_lambda)
    kap = float(mat.mcc_kappa)
    nu = float(mat.poisson_ratio)
    p0 = float(params.initial_confining_pressure)
    eps = -np.log1p(-strain)

    def rhs(_eps: float, state: np.ndarray) -> tuple[float, float, float]:
        p, q, pc = state
        if p <= 0 or pc <= 0:
            raise ValueError("MCC reference lost positive pressure")
        G = 3.0 * (1.0 - 2.0 * nu) * p / (2.0 * (1.0 + nu) * kap)
        A = 2.0 * p - pc
        B = 2.0 * q / M**2
        # Associated flow, elastic increments and df=0 for 1D compression.
        multiplier = ((A * p / kap) + 2.0 * G * B) / (
            A * A * p / kap + 3.0 * G * B * B + p * pc * A / (lam - kap)
        )
        dp = p / kap * (1.0 - A * multiplier)
        dq = 2.0 * G - 3.0 * G * B * multiplier
        dpc = pc * A * multiplier / (lam - kap)
        return dp, dq, dpc

    solution = solve_ivp(
        rhs, (0.0, float(eps[-1])), (p0, 0.0, p0), t_eval=eps,
        method="DOP853", rtol=1e-10, atol=1e-9,
    )
    if not solution.success:
        raise ValueError(f"MCC 1D integration failed: {solution.message}")
    p, q, pc = solution.y
    yield_residual = p * p + q * q / M**2 - pc * p
    if np.max(np.abs(yield_residual)) > 1e-5 * np.max(p * pc):
        raise ValueError("MCC 1D integration drifted from its yield surface")

    def nc_equation(eta: float) -> float:
        return (
            (1.0 + nu) * kap * eta / (3.0 * (1.0 - 2.0 * nu) * lam)
            + 3.0 * eta * (1.0 - kap / lam) / (M * M - eta * eta)
            - 1.0
        )

    eta_limit = brentq(nc_equation, 0.0, M * (1.0 - 1e-12))
    result = reference_from_cauchy(strain, p, q)
    result["eta_limit"] = eta_limit
    result["nc_k0"] = (3.0 - eta_limit) / (3.0 + 2.0 * eta_limit)
    return result


def mui_reference(strain: np.ndarray, case: dict) -> dict:
    """Evaluate the full regularized mu(I) law for homogeneous 1D compression."""
    params = case["params"]
    mat = params.material
    K = float(mat.bulk_modulus)
    p0 = float(params.initial_confining_pressure)
    x0 = brentq(lambda x: x * np.exp(-x) - p0 / K, 0.0, 1.0)
    active_strain = strain[strain > 0.0]
    J = 1.0 - active_strain
    eps = -np.log(J)
    rho = case["initial_density"] / J
    axial_rate = float(params.platen_speed / params.height) / J
    shear_rate = 2.0 * axial_rate / np.sqrt(3.0)
    p_cauchy = np.maximum(K * (x0 + eps), float(mat.p_min_calc))
    eta_cap = float(mat.mu_i_viscosity_cfl) * rho * float(params.cell_size)**2 / float(params.dt)
    mu_s = float(mat.static_friction_coefficient)
    if mat.mu_i_static_regularization == "sr":
        eta_static = mu_s * p_cauchy / np.sqrt(shear_rate**2 + float(mat.mu_i_alpha)**2)
    else:
        eta_static = mu_s * p_cauchy * (-np.expm1(-shear_rate / float(mat.regularization_rate))) / shear_rate
    delta_mu = float(mat.dynamic_friction_coefficient - mat.static_friction_coefficient)
    pconf = float(mat.I_0) * np.sqrt(p_cauchy / float(mat.grain_density))
    eta_dynamic = (float(mat.grain_diameter) * p_cauchy * delta_mu) / (
        pconf + float(mat.grain_diameter) * shear_rate + 1e-12
    )
    eta = np.minimum(eta_static + eta_dynamic, eta_cap)
    # OedSetup sets volume_ref = initial volume * exp(x0), so J_ref starts at exp(-x0).
    J_ref = np.exp(-x0) * J
    p_k = np.concatenate(([p0], J_ref * p_cauchy))
    q_k = np.concatenate(([0.0], J_ref * 2.0 * eta * axial_rate))
    sigma_v = p_k + 2.0 * q_k / 3.0
    sigma_h = p_k - q_k / 3.0
    return {"strain": np.concatenate(([0.0], active_strain)),
            "p": p_k, "q": q_k, "k0": sigma_h / sigma_v}
