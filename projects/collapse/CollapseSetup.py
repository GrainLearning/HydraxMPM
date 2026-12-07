"""Build the granular-column collapse simulation."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

import hydraxmpm as hdx
from SimParams import SimParams


@dataclass(frozen=True)
class BuiltSimulation:
    solver: object
    state: object
    particle_count: int


def initialize_lithostatic_stress(
    position: jnp.ndarray,
    density: jnp.ndarray,
    *,
    surface_elevation: float,
    lateral_stress_ratio: float,
    gravity_magnitude: float,
) -> jnp.ndarray:
    """Set compression-positive initial stress for the level column."""
    depth = jnp.maximum(surface_elevation - position[:, 1], 0.0)
    vertical = density * gravity_magnitude * depth
    lateral = lateral_stress_ratio * vertical
    stress = jnp.zeros((position.shape[0], 3, 3), dtype=position.dtype)
    stress = stress.at[:, 0, 0].set(lateral)
    stress = stress.at[:, 1, 1].set(vertical)
    stress = stress.at[:, 2, 2].set(lateral)
    return stress


def compute_dp_coefficients(friction_angle_deg) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Match the Mohr-Coulomb triaxial-extension meridian."""
    angle = jnp.deg2rad(friction_angle_deg)
    sin_angle = jnp.sin(angle)
    denominator = jnp.sqrt(3.0) * (3.0 + sin_angle)
    return 6.0 * sin_angle / denominator, 6.0 * jnp.cos(angle) / denominator


class CollapseSetup:
    def __init__(self, params: SimParams):
        self.params = params

    def build(
        self,
        *,
        friction_angle_deg=None,
        cohesion=None,
        base_friction=None,
    ) -> BuiltSimulation:
        """Assemble material points, constitutive law, gravity, contact, and solver."""
        params = self.params
        material = params.material
        friction_angle_deg = material.friction_angle_deg if friction_angle_deg is None else friction_angle_deg
        cohesion = material.cohesion if cohesion is None else cohesion
        base_friction = params.base_friction if base_friction is None else base_friction
        spacing = params.particle_spacing
        x = jnp.arange(0.0, params.column_width, spacing) + params.origin[0] + 2.0 * spacing
        y = jnp.arange(0.0, params.column_height, spacing) + params.origin[1] + 2.0 * spacing
        xx, yy = jnp.meshgrid(x, y)
        position = jnp.column_stack((xx.ravel(), yy.ravel()))
        count = position.shape[0]
        density = jnp.full((count,), material.bulk_density)
        volume = jnp.full((count,), spacing**2)
        stress = initialize_lithostatic_stress(
            position,
            density,
            surface_elevation=params.origin[1] + 2.0 * spacing + params.column_height,
            lateral_stress_ratio=material.lateral_stress_ratio,
            gravity_magnitude=params.gravity_magnitude,
        )
        mu_1, mu_2 = compute_dp_coefficients(friction_angle_deg)
        law = hdx.DruckerPragerHE(
            params=hdx.DruckerPragerHEParams(
                bulk_modulus=material.bulk_modulus,
                poisson_ratio=material.poisson_ratio,
                M_csl=jnp.sqrt(3.0) * mu_1,
                c0=cohesion,
                cohesion_factor=jnp.sqrt(3.0) * mu_2,
                grain_density=material.grain_density,
            )
        )
        builder = hdx.SimBuilder()
        builder.add_material_points(
            position_stack=position,
            mass_stack=density * volume,
            volume_stack=volume,
            volume_ref_stack=volume,
            stress_stack=stress,
        )
        builder.add_grid(origin=params.origin, end=params.end, cell_size=params.cell_size)
        builder.add_constitutive_law(law=law, law_state=law.create_state_from_stress(stress))
        builder.couple(shapefunction=params.shapefunction)
        builder.add_gravity(
            gravity=jnp.array([0.0, -params.gravity_magnitude]),
            is_apply_on_grid=True,
        )
        builder.add_sdf_object(
            sdf_logic=hdx.DomainSDF(
                origin=params.origin,
                end=params.end,
                frictions=[0.0, base_friction, 0.0, 0.0],
                wall_offset=0.75 * params.cell_size,
            )
        )
        builder.add_sdf_collider(gap=spacing, friction=1.0)
        builder.set_solver(scheme="usl_aflip", alpha=params.solver_alpha)
        solver, state = builder.build(dt=params.dt)
        return BuiltSimulation(solver=solver, state=state, particle_count=count)
