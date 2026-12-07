"""Physical input parameters for CPT soil laws."""

from __future__ import annotations

from typing import Annotated

import jax.numpy as jnp
import numpy as np
import tyro

import hydraxmpm as hdx


class ConstitutiveParams(hdx.MaterialParams):
    # Shared material inputs
    grain_density: float = 2650.0
    initial_solid_fraction: float = 0.60
    young_modulus: float = 8.4e5
    poisson_ratio: float = 0.30

    # Drucker-Prager
    friction_angle_deg: float = 20.0
    cohesion: float = 150.0
    density_cutoff_ratio: float = 0.90

    # Modified Cam Clay
    mcc_initial_pressure: float = 10.0
    mcc_M: Annotated[float, tyro.conf.arg(name="mcc-m")] = 0.9
    mcc_lambda: float = 0.2
    mcc_kappa: float = 0.05
    mcc_N: Annotated[float, tyro.conf.arg(name="mcc-n")] = 2.25
    mcc_reference_pressure: float = 1000.0

    @property
    def bulk_density(self):
        return self.grain_density * self.initial_solid_fraction

    @property
    def bulk_modulus(self):
        return self.young_modulus / (3 * (1 - 2 * self.poisson_ratio))

    @property
    def shear_modulus(self):
        return self.young_modulus / (2 * (1 + self.poisson_ratio))

    def validate_inputs(self) -> None:
        for name in self.__dataclass_fields__:
            if name in ("poisson_ratio", "friction_angle_deg", "cohesion"):
                continue
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 < self.initial_solid_fraction <= 1:
            raise ValueError("initial_solid_fraction must lie in (0, 1]")
        if not 0 < self.density_cutoff_ratio <= 1:
            raise ValueError("density_cutoff_ratio must lie in (0, 1]")
        if not 0 <= self.poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must lie in [0, 0.5)")
        if not np.isfinite(self.friction_angle_deg) or not 0 <= self.friction_angle_deg < 90:
            raise ValueError("friction_angle_deg must lie in [0, 90)")
        if not np.isfinite(self.cohesion) or self.cohesion < 0:
            raise ValueError("cohesion must be finite and nonnegative")
        if self.mcc_lambda <= self.mcc_kappa:
            raise ValueError("mcc_lambda must exceed mcc_kappa")

    @staticmethod
    def compute_dp_friction_coefficient(friction_angle_deg):
        """Map Mohr-Coulomb friction to the DP slope on the extension meridian."""
        angle = jnp.deg2rad(friction_angle_deg)
        denominator = jnp.sqrt(3.0) * (3.0 + jnp.sin(angle))
        return 6.0 * jnp.sin(angle) / denominator
