"""Physical inputs and derived material properties for oedometric laws."""

from __future__ import annotations

from math import isfinite
from typing import Annotated, Literal

import equinox as eqx
import numpy as np
import tyro

import hydraxmpm as hdx

StaticRegularizationType = Literal["exp", "sr"]


class ConstitutiveParams(hdx.MaterialParams):
    # Shared material inputs
    grain_density: float = 2650.0
    initial_solid_fraction: float = 0.60
    bulk_modulus: float = 3.0e5
    poisson_ratio: float = 0.3
    grain_diameter: float = 0.005
    static_friction_angle_deg: float = 20.0
    dynamic_friction_angle_deg: float = 35.0

    # Drucker-Prager
    separation_density_ratio: float = 0.90
    mu_2: float = 0.0
    c0: float = 0.0
    mu_1_hat: float = 0.0
    H: Annotated[float, tyro.conf.arg(name="h")] = 0.0

    # Regularized mu(I) rheology
    I_0: Annotated[float, tyro.conf.arg(name="i-0")] = 0.35
    mu_i_alpha: float = 0.1
    regularization_rate: float = 28.0
    mu_i_static_regularization: StaticRegularizationType = eqx.field(
        static=True, default="sr"
    )
    mu_i_viscosity_cfl: float = 0.05
    p_min_calc: float = 0.0

    # Modified Cam Clay
    mcc_M: Annotated[float, tyro.conf.arg(name="mcc-m")] = float(
        np.sqrt(3.0) * np.tan(np.deg2rad(20.0))
    )
    mcc_lambda: float = 0.02
    mcc_kappa: float = 0.0067
    mcc_N: Annotated[float, tyro.conf.arg(name="mcc-n")] = 2.0
    mcc_reference_pressure: float = 1000.0

    # Elasto-plastic inertial curved model
    epi_nu: float = 0.25
    epi_lambda: float = 1.0
    epi_kappa: float = 0.5
    epi_gamma: float = 1.686
    epi_I_v: Annotated[float, tyro.conf.arg(name="epi-i-v")] = 6.5
    epi_p_v: float = 1.5e5
    epi_u: float = 25.0
    epi_R_ref: Annotated[float, tyro.conf.arg(name="epi-r-ref")] = 1.0

    @property
    def static_friction_coefficient(self) -> float:
        return float(np.tan(np.deg2rad(self.static_friction_angle_deg)))

    @property
    def dynamic_friction_coefficient(self) -> float:
        return float(np.tan(np.deg2rad(self.dynamic_friction_angle_deg)))

    @property
    def density_cutoff(self) -> float:
        return (
            self.separation_density_ratio
            * self.grain_density
            * self.initial_solid_fraction
        )

    @property
    def epi_M_csl(self) -> float:
        return float(np.sqrt(3.0) * np.tan(np.deg2rad(self.static_friction_angle_deg)))

    @property
    def epi_M_inf(self) -> float:
        return float(np.sqrt(3.0) * np.tan(np.deg2rad(self.dynamic_friction_angle_deg)))

    @property
    def epi_I_M(self) -> float:
        return float(self.I_0 / np.sqrt(3.0))

    def validate_inputs(self) -> None:
        for name in (
            "grain_density",
            "bulk_modulus",
            "grain_diameter",
            "I_0",
            "mu_i_alpha",
            "mu_i_viscosity_cfl",
            "regularization_rate",
            "mcc_M",
            "mcc_lambda",
            "mcc_kappa",
            "mcc_N",
            "mcc_reference_pressure",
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
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 < self.initial_solid_fraction <= 1:
            raise ValueError("initial_solid_fraction must lie in (0, 1]")
        if not isfinite(self.poisson_ratio) or not 0 <= self.poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must lie in [0, 0.5)")
        if not isfinite(self.epi_nu) or not 0 <= self.epi_nu < 0.5:
            raise ValueError("epi_nu must lie in [0, 0.5)")
        if self.mcc_lambda <= self.mcc_kappa:
            raise ValueError("mcc_lambda must exceed mcc_kappa")
        if self.epi_lambda <= self.epi_kappa:
            raise ValueError("epi_lambda must exceed epi_kappa")
        if self.mu_i_static_regularization not in ("exp", "sr"):
            raise ValueError("mu_i_static_regularization must be 'exp' or 'sr'")
