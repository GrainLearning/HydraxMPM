"""Geometry, resolution, timing, and model inputs for CPT."""

from dataclasses import asdict, dataclass, field, fields, replace
from typing import Literal, get_args

import numpy as np

from ConstitutiveParams import ConstitutiveParams

ModelName = Literal["drucker_prager", "modified_cam_clay"]
MODEL_NAMES = get_args(ModelName)


@dataclass(frozen=True)
class SimParams:
    """Cone, chamber, contact, and time-stepping parameters."""

    # Geometry and loading
    chamber_width: float = 0.080
    soil_height: float = 0.060
    domain_height: float = 0.120
    cone_radius: float = 0.012
    shaft_length: float = 0.030
    initial_tip_gap: float = 0.002
    penetration_depth: float = 0.045
    penetration_speed: float = 0.10
    gravity: float = 9.81
    probe_friction: float = 0.3

    # Grid and particles
    cell_size: float = 0.0025
    ppc: int = 8

    # Time and output
    dt: float = 3.0e-6
    settle_time: float = 0.005
    settle_damping: float = 0.50
    output_time: float = 0.005

    # Material, constitutive model, and solver
    material: ConstitutiveParams = field(default_factory=ConstitutiveParams)
    model: ModelName = "drucker_prager"
    solver_alpha: float = 0.10

    # Symmetry: simulate the x >= W/2, z >= W/2 quarter with mirror planes
    # through the cone axis; reported reactions are scaled to the full domain.
    quarter_symmetry: bool = False

    @property
    def lateral_origin(self):
        """Lower x/z bound of the simulated chamber (cone axis when quarter)."""
        return 0.5 * self.chamber_width if self.quarter_symmetry else 0.0

    @property
    def reaction_scale(self):
        return 4.0 if self.quarter_symmetry else 1.0

    @property
    def spacing(self):
        return self.cell_size / round(self.ppc ** (1 / 3))

    @property
    def cone_height(self):
        return self.cone_radius / np.tan(np.pi / 6)

    @property
    def penetration_time(self):
        return self.penetration_depth / self.penetration_speed

    @property
    def settle_steps(self):
        return round(self.settle_time / self.dt)

    @property
    def penetration_steps(self):
        return round(self.penetration_time / self.dt)

    @property
    def output_steps(self):
        return max(1, round(self.output_time / self.dt))


    def __post_init__(self):
        if isinstance(self.material, dict):
            object.__setattr__(self, "material", ConstitutiveParams(**self.material))
        self.material.validate_inputs()
        if self.model not in MODEL_NAMES:
            raise ValueError(f"model must be one of {MODEL_NAMES}")
        positive = (
            "chamber_width",
            "soil_height",
            "domain_height",
            "cone_radius",
            "shaft_length",
            "initial_tip_gap",
            "penetration_depth",
            "penetration_speed",
            "gravity",
            "cell_size",
            "dt",
            "settle_time",
            "output_time",
        )
        for name in positive:
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.model == "modified_cam_clay":
            p_base = max(
                self.material.mcc_initial_pressure,
                self.material.bulk_density * self.gravity * self.soil_height,
            )
            v = 1.0 / self.material.initial_solid_fraction
            pc = (
                self.material.mcc_N
                * self.material.mcc_reference_pressure**self.material.mcc_lambda
                / (v * p_base**self.material.mcc_kappa)
            ) ** (1.0 / (self.material.mcc_lambda - self.material.mcc_kappa))
            if pc < p_base:
                raise ValueError(
                    "MCC initial base state lies outside the yield surface"
                )
        if not np.isfinite(self.probe_friction) or self.probe_friction < 0:
            raise ValueError("probe_friction must be finite and nonnegative")
        if not 0 <= self.settle_damping < 1 or not 0 <= self.solver_alpha <= 1:
            raise ValueError("settle_damping and solver_alpha must lie in [0, 1]")
        if self.ppc < 1 or round(self.ppc ** (1 / 3)) ** 3 != self.ppc:
            raise ValueError("ppc must be a positive perfect cube")
        for name in ("chamber_width", "soil_height", "domain_height"):
            cells = getattr(self, name) / self.cell_size
            if not np.isclose(cells, round(cells)):
                raise ValueError(f"{name} must contain an integer number of cells")
        if self.quarter_symmetry:
            half_cells = 0.5 * self.chamber_width / self.cell_size
            if not np.isclose(half_cells, round(half_cells)):
                raise ValueError(
                    "quarter_symmetry requires chamber_width/2 to contain an "
                    "integer number of cells"
                )
        if self.chamber_width <= 4 * self.cone_radius:
            raise ValueError("chamber_width must exceed four cone radii")
        if self.penetration_depth >= self.soil_height - self.cell_size:
            raise ValueError("penetration_depth leaves too little soil below the tip")
        if (
            self.soil_height
            + self.initial_tip_gap
            + self.cone_height
            + self.shaft_length
            > self.domain_height
        ):
            raise ValueError("initial probe must fit within domain_height")
        if min(self.settle_time, self.output_time, self.penetration_time) < self.dt:
            raise ValueError("time intervals must contain at least one step")
        speed = np.sqrt(
            (self.material.bulk_modulus + 4 * self.material.shear_modulus / 3)
            / self.material.bulk_density
        )
        if self.dt * speed / self.cell_size >= 0.2:
            raise ValueError("elastic CFL number must remain below 0.2")


def config_fields(sim_config: SimParams):
    """Expose CLI fields while storing material values in material."""
    return tuple(item for item in fields(sim_config) if item.name != "material") + fields(ConstitutiveParams)


def config_value(sim_config: SimParams, name: str):
    return getattr(sim_config.material if name in ConstitutiveParams.__dataclass_fields__ else sim_config, name)


def replace_config(sim_config: SimParams, **values):
    material_names = ConstitutiveParams.__dataclass_fields__
    material_values = {name: values.pop(name) for name in tuple(values) if name in material_names}
    material = replace(sim_config.material, **material_values)
    return replace(sim_config, material=material, **values)


def flat_config_dict(sim_config: SimParams):
    data = asdict(sim_config)
    material = {
        name: getattr(sim_config.material, name)
        for name in sim_config.material.__dataclass_fields__
    }
    return {**{name: value for name, value in data.items() if name != "material"},
            **material}

