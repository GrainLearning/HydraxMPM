"""Physical inputs and derived material properties for chute-flow laws."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import tyro
from typing import Annotated

import hydraxmpm as hdx


class ConstitutiveParams(hdx.MaterialParams):
    # Shared material inputs
    grain_density: float = 2650.0
    initial_solid_fraction: float = 0.60
    bulk_modulus: float = 3.0e5
    poisson_ratio: float = 0.3
    grain_diameter: float = 0.005
    static_friction_angle_deg: float = 20.0
    dynamic_friction_angle_deg: float = 35.0

    # Drucker–Prager
    separation_density_ratio: float = 0.90
    mu_2: float = 0.0
    c0: float = 0.0
    mu_1_hat: float = 0.0
    H: float = 0.0

    # mu(I) rheology
    I_0: Annotated[float, tyro.conf.arg(name="i-0")] = (
        0.35  # Characteristic inertial number
    )
    mu_i_alpha: float = 0.1  # Square-root regularization rate
    regularization_rate: float = 28.0  # Exponential regularization rate
    mu_i_static_regularization: str = eqx.field(static=True, default="sr")
    mu_i_viscosity_cfl: float = 0.05
    p_min_calc: float = 0.0
    phi_c: float = 0.60
    I_phi: float = 2.25
    p_phi: float = 3.0e6

    # NewtonFluid comparison model
    newton_viscosity: float = 25.0
    newton_beta: float = 1.0

    # Curved elasto-plastic inertial model
    epi_nu: float = 0.30
    epi_lambda: float = 1.0
    epi_kappa: float = 0.5
    epi_gamma: float = 1.666666666666666
    epi_I_v: Annotated[float, tyro.conf.arg(name="epi-i-v")] = 6.5
    epi_p_v: float = 3.0e6
    epi_u: float = 25.0
    epi_R_ref: Annotated[float, tyro.conf.arg(name="epi-r-ref")] = 1.0

    # Derived friction coefficients
    @property
    def static_friction_coefficient(self):
        return jnp.tan(jnp.deg2rad(self.static_friction_angle_deg))

    @property
    def dynamic_friction_coefficient(self):
        return jnp.tan(jnp.deg2rad(self.dynamic_friction_angle_deg))

    # Derived Drucker–Prager density threshold
    @property
    def density_cutoff(self):
        return (
            self.separation_density_ratio
            * self.grain_density
            * self.initial_solid_fraction
        )

    # Derived curved EPI coefficients
    @property
    def epi_M_csl(self):
        return np.sqrt(3.0) * np.tan(np.deg2rad(self.static_friction_angle_deg))

    @property
    def epi_M_inf(self):
        return np.sqrt(3.0) * np.tan(np.deg2rad(self.dynamic_friction_angle_deg))

    @property
    def epi_I_M(self):
        return self.I_0 / np.sqrt(3.0)

    def validate_inputs(self) -> None:
        """Validate ordinary, non-traced physical inputs before setup."""
        for name in (
            "grain_density",
            "bulk_modulus",
            "grain_diameter",
            "mu_i_alpha",
            "regularization_rate",
            "mu_i_viscosity_cfl",
            "phi_c",
            "I_phi",
            "p_phi",
            "newton_viscosity",
            "newton_beta",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 < self.initial_solid_fraction <= 1:
            raise ValueError("initial_solid_fraction must be within (0, 1]")
        if not np.isfinite(self.poisson_ratio) or not 0 <= self.poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must lie in [0, 0.5)")
        if self.mu_i_static_regularization not in ("exp", "sr"):
            raise ValueError("mu_i_static_regularization must be one of {'exp', 'sr'}")
