"""Validated simulation inputs for the periodic granular chute."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, get_args

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import tyro

from ConstitutiveParams import ConstitutiveParams

ModelName = Literal[
    "mu_LC", "mu_phi", "newtonfluid", "drucker_prager",
    "elasto_plastic_inertial_curved",
]
MODEL_NAMES = get_args(ModelName)
SolverScheme = Literal["usl", "usl_aflip"]
SOLVER_SCHEMES = get_args(SolverScheme)
ShapeFunctionName = Literal["quadratic", "cubic"]
SHAPE_FUNCTIONS = get_args(ShapeFunctionName)


@dataclass(frozen=True)
class SimParams:
    """Chute inputs: geometry [m], angle [deg], time [s], and dimensionless settings.

    cell_size and geometry lengths are in m; dt, total_time and output_time
    are in s. ppc, lateral_stress_ratio and solver_alpha are dimensionless.
    material holds ConstitutiveParams.
    """

    # Domain and initial bed geometry
    periodic_x_min: float = 0.0
    periodic_x_max: float = 0.10
    base_y: float = 0.0
    domain_height: float = 0.15
    fill_depth: float = 0.10
    chute_angle_deg: float = 24.0
    lateral_stress_ratio: float = 1.0

    # Grid and particles
    cell_size: float = 0.0025
    ppc: int = 9
    shapefunction: ShapeFunctionName = "cubic"

    # Time and output
    dt: float = 1.5e-5
    total_time: float = 12.0
    output_time: float = 0.05

    # Material, constitutive model and solver
    material: ConstitutiveParams = field(default_factory=ConstitutiveParams)
    model: ModelName = "drucker_prager"
    solver_scheme: SolverScheme = "usl_aflip"
    solver_alpha: float = 0.0
    max_acoustic_cfl: float = 0.15

    # Derived domain bounds
    @property
    def origin(self) -> tuple[float, float]:
        return (self.periodic_x_min, self.base_y)

    @property
    def end(self) -> tuple[float, float]:
        return (self.periodic_x_max, self.base_y + self.domain_height)

    # Derived bulk density
    @property
    def bulk_density(self) -> float:
        return self.material.grain_density * self.material.initial_solid_fraction

    # Derived particle resolution
    @property
    def particles_per_axis(self) -> int:
        value = int(round(np.sqrt(self.ppc)))
        if value * value != self.ppc:
            raise ValueError("ppc must be a perfect square in this 2D benchmark")
        return value

    @property
    def particle_spacing(self) -> float:
        return self.cell_size / self.particles_per_axis

    @property
    def acoustic_cfl(self) -> float | None:
        """Initial-state acoustic Courant number for laws with a known tangent."""
        rho = self.bulk_density
        if self.model == "mu_LC":
            c = np.sqrt(self.material.bulk_modulus / rho)
        elif self.model == "newtonfluid":
            c = np.sqrt(self.material.newton_beta * self.material.bulk_modulus / rho)
        elif self.model == "mu_phi":
            c = np.sqrt(self.material.p_phi / (self.material.grain_density * self.material.phi_c))
        elif self.model == "drucker_prager":
            nu = self.material.poisson_ratio
            shear_modulus = 3.0 * self.material.bulk_modulus * (1.0 - 2.0 * nu) / (2.0 * (1.0 + nu))
            c = np.sqrt((self.material.bulk_modulus + 4.0 * shear_modulus / 3.0) / rho)
        else:
            return None
        return c * self.dt / self.cell_size

    # Derived output schedule
    @property
    def total_steps(self) -> int:
        return round(self.total_time / self.dt)

    @property
    def output_steps(self) -> int:
        return max(1, round(self.output_time / self.dt))

    # Derived forcing vector
    @property
    def gravity(self) -> jax.Array:
        theta = jnp.deg2rad(self.chute_angle_deg)
        return jnp.array(
            [9.81 * jnp.sin(theta), -9.81 * jnp.cos(theta)],
            dtype=jnp.float64,
        )

    def __post_init__(self):
        if isinstance(self.material, dict):
            object.__setattr__(
                self,
                "material",
                ConstitutiveParams(**self.material),
            )
        if self.model not in MODEL_NAMES:
            raise ValueError(f"Unknown constitutive model {self.model!r}; choose {MODEL_NAMES}")
        material = self.material
        material.validate_inputs()
        if self.model == "elasto_plastic_inertial_curved":
            for name in (
                "epi_M_csl",
                "epi_lambda",
                "epi_kappa",
                "epi_gamma",
                "epi_M_inf",
                "epi_I_M",
                "epi_I_v",
                "epi_p_v",
                "epi_u",
                "epi_R_ref",
            ):
                value = getattr(material, name)
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f"{name} must be finite and positive")
            if not np.isfinite(material.epi_nu) or not 0 <= material.epi_nu < 0.5:
                raise ValueError("epi_nu must lie in [0, 0.5)")
            if material.epi_lambda <= material.epi_kappa:
                raise ValueError("epi_lambda must exceed epi_kappa")
        for value, name in (
            (self.dt, "dt"),
            (self.total_time, "total_time"),
            (self.output_time, "output_time"),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0.0 <= self.solver_alpha <= 1.0:
            raise ValueError("solver_alpha must be within [0, 1]")
        if self.solver_scheme not in SOLVER_SCHEMES:
            raise ValueError(
                f"Unknown solver scheme {self.solver_scheme!r}; choose {SOLVER_SCHEMES}"
            )
        if self.shapefunction not in SHAPE_FUNCTIONS:
            raise ValueError(
                f"Unknown shapefunction {self.shapefunction!r}; choose {SHAPE_FUNCTIONS}"
            )
        if not np.isfinite(self.max_acoustic_cfl) or self.max_acoustic_cfl <= 0:
            raise ValueError("max_acoustic_cfl must be finite and positive")
        if not np.isfinite(self.lateral_stress_ratio) or self.lateral_stress_ratio < 0:
            raise ValueError("lateral_stress_ratio must be finite and nonnegative")
        if self.output_time < self.dt:
            raise ValueError("output_time must contain at least one timestep")
        if round(self.total_time / self.dt) < 1:
            raise ValueError("total_time must contain at least one timestep")
        if self.ppc < 1:
            raise ValueError("ppc must be a positive perfect square")
        _ = self.particles_per_axis
        if self.periodic_x_max <= self.periodic_x_min:
            raise ValueError("periodic_x_max must exceed periodic_x_min")
        if self.domain_height <= 0 or not 0 < self.fill_depth <= self.domain_height:
            raise ValueError("fill_depth must be positive and within the domain")
        if not np.isfinite(self.cell_size) or self.cell_size <= 0:
            raise ValueError("cell_size must be finite and positive")

