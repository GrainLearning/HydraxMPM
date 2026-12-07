"""Validated loading and numerical inputs for the MCC triaxial benchmark."""

from dataclasses import dataclass, field
from math import isfinite
from typing import Literal

from ConstitutiveParams import ConstitutiveParams


@dataclass(frozen=True)
class SimParams:
    # Initial state and loading
    mode: Literal["drained", "undrained"] = "drained"
    confine: float = 10_000.0
    ocr: float = 1.0
    axial_rate: float = 0.02

    # Time and output
    num_steps: int = 10_000
    dt: float = 0.01
    sensitivity_probe_scale: float = 1.0e-3
    sensitivity_axial_strains: tuple[float, ...] = (0.01, 0.05, 0.10, 0.20)

    # Material
    material: ConstitutiveParams = field(default_factory=ConstitutiveParams)

    def __post_init__(self) -> None:
        if self.mode not in ("drained", "undrained"):
            raise ValueError("mode must be drained or undrained")
        if isinstance(self.material, dict):
            object.__setattr__(self, "material", ConstitutiveParams(**self.material))
        for name in ("confine", "ocr", "axial_rate", "dt", "sensitivity_probe_scale"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.num_steps < 2:
            raise ValueError("num_steps must be at least 2")
        if not self.sensitivity_axial_strains:
            raise ValueError("at least one sensitivity axial strain is required")
        for strain in self.sensitivity_axial_strains:
            if not isfinite(strain) or not 0 < strain <= self.axial_rate * self.dt * self.num_steps:
                raise ValueError("sensitivity strains must lie in the simulated axial-strain range")

    @property
    def total_time(self) -> float:
        return self.num_steps * self.dt
