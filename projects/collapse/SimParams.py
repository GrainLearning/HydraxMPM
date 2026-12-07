"""Validated geometry, grid, time, and contact inputs for collapse runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite, isclose, sqrt

from ConstitutiveParams import ConstitutiveParams


@dataclass(frozen=True)
class SimParams:
    material: ConstitutiveParams = field(default_factory=ConstitutiveParams)
    origin: tuple[float, float] = (0.0, 0.0)
    end: tuple[float, float] = (2.0, 0.4)
    column_width: float = 0.5
    column_height: float = 0.25
    cell_size: float = 0.005
    ppc: int = 4
    dt: float = 5.0e-5
    total_time: float = 0.5
    output_time: float = 0.05
    gravity_magnitude: float = 9.81
    base_friction: float = 0.90
    solver_alpha: float = 0.90
    shapefunction: str = "quadratic"

    def __post_init__(self) -> None:
        if isinstance(self.material, dict):
            object.__setattr__(self, "material", ConstitutiveParams(**self.material))
        for name in ("column_width", "column_height", "cell_size", "dt", "total_time", "output_time", "gravity_magnitude"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 <= self.base_friction <= 2 or not isfinite(self.base_friction):
            raise ValueError("base_friction must lie in [0, 2]")
        if not 0 <= self.solver_alpha <= 1:
            raise ValueError("solver_alpha must lie in [0, 1]")
        if self.shapefunction not in ("quadratic", "cubic"):
            raise ValueError("shapefunction must be quadratic or cubic")
        if self.ppc < 1 or round(sqrt(self.ppc)) ** 2 != self.ppc:
            raise ValueError("ppc must be a positive perfect square")
        if self.end[0] <= self.origin[0] or self.end[1] <= self.origin[1]:
            raise ValueError("domain end must exceed origin")
        if self.column_width >= self.end[0] - self.origin[0] or self.column_height >= self.end[1] - self.origin[1]:
            raise ValueError("initial column must fit inside the domain")
        spacing = self.particle_spacing
        if self.column_width + 2.0 * spacing > self.end[0] - self.origin[0] or \
           self.column_height + 2.0 * spacing > self.end[1] - self.origin[1]:
            raise ValueError("initial particle lattice must fit inside the domain")
        if self.output_time < self.dt:
            raise ValueError("output_time must contain at least one timestep")
        if not isclose(self.total_steps * self.dt, self.total_time, rel_tol=0, abs_tol=self.dt * 1e-6):
            raise ValueError("total_time must contain an integer number of timesteps")

    @property
    def particle_spacing(self) -> float:
        return self.cell_size / round(sqrt(self.ppc))

    @property
    def total_steps(self) -> int:
        return round(self.total_time / self.dt)

    @property
    def output_steps(self) -> int:
        return max(1, round(self.output_time / self.dt))
