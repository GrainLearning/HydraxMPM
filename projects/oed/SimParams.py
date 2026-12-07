"""Validated simulation inputs for 3D oedometric compression."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import e, isfinite
from typing import Literal, get_args

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np

from ConstitutiveParams import ConstitutiveParams

ModelName = Literal[
    "drucker_prager",
    "mu_LC",
    "modified_cam_clay",
    "elasto_plastic_inertial_curved",
]
MODEL_NAMES = get_args(ModelName)
CrossSection = Literal["cylinder", "periodic_block"]
CROSS_SECTIONS = get_args(CrossSection)


@dataclass(frozen=True)
class SimParams:
    # Geometry and loading
    cross_section: CrossSection = "periodic_block"
    width: float = 0.08
    height: float = 0.08
    initial_confining_pressure: float = 2_000.0
    platen_speed: float = 0.02

    # Grid and particles
    cell_size: float = 0.008
    ppc: int = 8

    # Time and output
    dt: float = 5.0e-6
    total_time: float = 0.08
    output_time: float = 0.002

    # Material, constitutive model, and solver
    material: ConstitutiveParams = field(default_factory=ConstitutiveParams)
    model: ModelName = "drucker_prager"
    solver_alpha: float = 0.2
    max_acoustic_cfl: float = 0.2

    @property
    def bulk_density(self) -> float:
        return self.material.grain_density * self.material.initial_solid_fraction

    @property
    def particles_per_axis(self) -> int:
        n = round(self.ppc ** (1 / 3))
        if n < 1 or n**3 != self.ppc:
            raise ValueError("ppc must be a positive perfect cube")
        return n

    @property
    def particle_spacing(self) -> float:
        return self.cell_size / self.particles_per_axis

    @property
    def total_steps(self) -> int:
        return round(self.total_time / self.dt)

    @property
    def output_steps(self) -> int:
        return max(1, round(self.output_time / self.dt))

    @property
    def acoustic_cfl(self) -> float:
        if self.model == "elasto_plastic_inertial_curved":
            bulk_modulus = (
                self.initial_confining_pressure + self.material.epi_p_v
            ) / self.material.epi_kappa
            poisson_ratio = self.material.epi_nu
        else:
            bulk_modulus = self.material.bulk_modulus
            poisson_ratio = self.material.poisson_ratio
        shear_modulus = (
            3.0 * bulk_modulus * (1.0 - 2.0 * poisson_ratio)
            / (2.0 * (1.0 + poisson_ratio))
        )
        wave_speed = np.sqrt(
            (bulk_modulus + (4.0 / 3.0) * shear_modulus) / self.bulk_density
        )
        return float(self.dt * wave_speed / self.cell_size)

    @classmethod
    def from_saved(cls, saved: dict) -> SimParams:
        """Read saved config.json from either the current or earlier layouts."""
        payload = dict(saved)
        payload.pop("build", None)
        payload.setdefault("cross_section", "periodic_block")
        material = dict(payload.get("material", {}))
        material.pop("cell_size", None)
        for name in tuple(payload):
            if name.startswith("mcc_"):
                material[name] = payload.pop(name)
        for old, new in (
            ("inertial_number_scale", "I_0"),
            ("mu_i_regularization_rate", "regularization_rate"),
        ):
            if old in material:
                material[new] = material.pop(old)
        for name in tuple(payload):
            if name.startswith("epi_") and name not in (
                "epi_M_csl",
                "epi_M_inf",
                "epi_I_M",
            ):
                material[name] = payload.pop(name)
        for name, material_name in (
            ("epi_M_csl", "static_friction_angle_deg"),
            ("epi_M_inf", "dynamic_friction_angle_deg"),
        ):
            value = payload.pop(name, None)
            if (
                value is not None
                and payload.get("model") == "elasto_plastic_inertial_curved"
            ):
                material[material_name] = float(
                    np.rad2deg(np.arctan(value / np.sqrt(3.0)))
                )
        old_i_m = payload.pop("epi_I_M", None)
        if (
            old_i_m is not None
            and payload.get("model") == "elasto_plastic_inertial_curved"
        ):
            material["I_0"] = float(old_i_m * np.sqrt(3.0))
        payload["material"] = material
        return cls(**payload)

    def __post_init__(self) -> None:
        if isinstance(self.material, dict):
            object.__setattr__(self, "material", ConstitutiveParams(**self.material))
        self.material.validate_inputs()
        if self.cross_section not in CROSS_SECTIONS:
            raise ValueError(f"cross_section must be one of {CROSS_SECTIONS}")
        if self.model not in MODEL_NAMES:
            raise ValueError(f"unknown constitutive model {self.model!r}; choose {MODEL_NAMES}")
        if (
            not isfinite(self.initial_confining_pressure)
            or self.initial_confining_pressure < 0
        ):
            raise ValueError(
                "initial_confining_pressure must be finite and nonnegative"
            )
        if (
            self.model == "mu_LC"
            and self.initial_confining_pressure >= self.material.bulk_modulus / e
        ):
            raise ValueError(
                "mu_LC initial_confining_pressure must be below bulk_modulus / e"
            )
        if (
            self.model in ("modified_cam_clay", "elasto_plastic_inertial_curved")
            and self.initial_confining_pressure <= 0
        ):
            raise ValueError(f"{self.model} requires positive initial_confining_pressure")
        for name in (
            "width",
            "height",
            "cell_size",
            "dt",
            "total_time",
            "output_time",
            "platen_speed",
            "max_acoustic_cfl",
        ):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 <= self.solver_alpha <= 1:
            raise ValueError("solver_alpha must be within [0, 1]")
        _ = self.particles_per_axis
        for name in ("width", "height"):
            cells = getattr(self, name) / self.cell_size
            if not np.isclose(cells, round(cells)):
                raise ValueError(f"{name} must contain an integer number of cells")
        if self.platen_speed * self.total_time >= self.height - self.cell_size:
            raise ValueError(
                "platen displacement must stay below height minus one cell"
            )
        if self.total_time / self.dt < 1 or self.output_time / self.dt < 1:
            raise ValueError("time intervals must each contain at least one step")
