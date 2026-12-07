"""Material inputs for the granular-column collapse benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ConstitutiveParams:
    grain_density: float = 2650.0
    initial_solid_fraction: float = 0.60
    bulk_modulus: float = 7.0e5
    poisson_ratio: float = 0.30
    friction_angle_deg: float = 20.0
    cohesion: float = 150.0
    separation_density_ratio: float = 0.90
    lateral_stress_ratio: float = 0.50

    def __post_init__(self) -> None:
        self.validate_inputs()

    @property
    def bulk_density(self) -> float:
        return self.grain_density * self.initial_solid_fraction

    def validate_inputs(self) -> None:
        for name in ("grain_density", "bulk_modulus"):
            if not isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 < self.initial_solid_fraction <= 1:
            raise ValueError("initial_solid_fraction must lie in (0, 1]")
        if not 0 <= self.poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must lie in [0, 0.5)")
        if not 0 <= self.separation_density_ratio <= 1:
            raise ValueError("separation_density_ratio must lie in [0, 1]")
        if not isfinite(self.friction_angle_deg) or not 0 <= self.friction_angle_deg < 90:
            raise ValueError("friction_angle_deg must lie in [0, 90)")
        if not isfinite(self.cohesion) or self.cohesion < 0:
            raise ValueError("cohesion must be finite and nonnegative")
        if not isfinite(self.lateral_stress_ratio) or self.lateral_stress_ratio < 0:
            raise ValueError("lateral_stress_ratio must be finite and nonnegative")
