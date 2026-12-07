"""Assemble one CPT solver and its initial state."""

from dataclasses import dataclass

import jax.numpy as jnp

import hydraxmpm as hdx
from CPTCone import ConeCollider, ConeSDF
from SimParams import SimParams


@dataclass(frozen=True)
class BuiltSimulation:
    solver: object
    state: object
    probe_sdf_index: int
    probe_force_index: int
    damping_force_index: int
    initial_particle_count: int


class CPTSetup:
    def __init__(self, params: SimParams):
        self.params = params
        self.material = params.material

    def _initial_material_points(self):
        """Create the particle lattice and approximate initial pressure state."""
        # Quarter symmetry keeps the full-domain lattice points in x, z >= W/2.
        lateral = self.params.lateral_origin
        n_lateral = round((self.params.chamber_width - lateral) / self.params.spacing)
        axes = [
            lateral + (jnp.arange(n_lateral) + 0.5) * self.params.spacing,
            (jnp.arange(round(self.params.soil_height / self.params.spacing)) + 0.5)
            * self.params.spacing,
            lateral + (jnp.arange(n_lateral) + 0.5) * self.params.spacing,
        ]
        xx, yy, zz = jnp.meshgrid(*axes, indexing="ij")
        position = jnp.stack((xx.ravel(), yy.ravel(), zz.ravel()), axis=1).astype(jnp.float32)
        num_particles = position.shape[0]
        volume = jnp.full(num_particles, self.params.spacing**3, dtype=jnp.float32)
        mass = jnp.full(num_particles, self.material.bulk_density * self.params.spacing**3,
                        dtype=jnp.float32)
        pressure = (self.material.bulk_density * self.params.gravity
                    * (self.params.soil_height - position[:, 1]))
        stress = pressure[:, None, None] * jnp.eye(3, dtype=jnp.float32)
        return position, mass, volume, pressure, stress

    def _constitutive_law(self, mass, volume, pressure, stress):
        """Create the selected soil law and its initial state."""
        if self.params.model == "drucker_prager":
            mu_1 = self.material.compute_dp_friction_coefficient(
                self.material.friction_angle_deg
            )
            law = hdx.DruckerPrager(params=hdx.DruckerPragerParams(
                bulk_modulus=self.material.bulk_modulus, poisson_ratio=self.material.poisson_ratio,
                mu_1=mu_1, mu_2=1.0, c0=self.material.cohesion,
                mu_1_hat=0.0, grain_density=self.material.grain_density,
                density_cutoff=self.material.bulk_density * self.material.density_cutoff_ratio,
            ))
            law_state = law.create_state_from_stress(stress)
        else:
            law = hdx.ModifiedCamClay(params=hdx.ModifiedCamClayParams(
                poisson_ratio=self.material.poisson_ratio, M=self.material.mcc_M,
                lam=self.material.mcc_lambda, kap=self.material.mcc_kappa,
                N=self.material.mcc_N,
                p_ref_model=self.material.mcc_reference_pressure,
                grain_density=self.material.grain_density,
            ))
            pressure = jnp.maximum(pressure, self.material.mcc_initial_pressure)
            law_state, _ = law.create_state_from_density(pressure, mass / volume)
            stress = pressure[:, None, None] * jnp.eye(3, dtype=jnp.float32)
        return law, law_state, stress

    def _build_chamber_and_cone(self, builder):
        """Add the rigid chamber walls and moving cone contact surfaces."""
        walls = [
            ((0.0, 1.0, 0.0), (0.0, 0.0, 0.0)),
            ((-1.0, 0.0, 0.0), (self.params.chamber_width, 0.0, 0.0)),
            ((0.0, 0.0, -1.0), (0.0, 0.0, self.params.chamber_width)),
        ]
        if not self.params.quarter_symmetry:
            # With quarter symmetry these faces are mirror planes, not walls.
            walls += [
                ((1.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
                ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0)),
            ]
        for normal, center in walls:
            sdf_idx = builder.add_sdf_object(
                sdf_logic=hdx.PlaneSDF(normal=normal),
                center_of_mass=jnp.array(center, dtype=jnp.float32),
            )
            builder.add_sdf_collider(sdf_idx=sdf_idx, friction=0.0,
                                     gap=0.25 * self.params.spacing)

        probe_sdf_index = builder.add_sdf_object(
            sdf_logic=ConeSDF(self.params.cone_radius, self.params.shaft_length),
            center_of_mass=jnp.array(
                (
                    0.5 * self.params.chamber_width,
                    self.params.soil_height + self.params.initial_tip_gap,
                    0.5 * self.params.chamber_width,
                ),
                dtype=jnp.float32,
            ),
        )
        probe = ConeCollider(
            sdf_idx=probe_sdf_index,
            gap=0.25 * self.params.spacing,
            friction=self.params.probe_friction,
            force_index=len(builder.force_logics),
            reaction_scale=self.params.reaction_scale,
        )
        probe_force_index = builder.add_sdf_collider(
            custom_collider=probe,
            custom_collider_state=probe.create_state(),
        )
        return probe_sdf_index, probe_force_index

    def build(self) -> BuiltSimulation:
        position, mass, volume, pressure, stress = self._initial_material_points()
        law, law_state, stress = self._constitutive_law(mass, volume, pressure, stress)
        builder = hdx.SimBuilder()
        builder.add_material_points(
            position_stack=position, velocity_stack=jnp.zeros_like(position),
            mass_stack=mass, volume_stack=volume, volume_ref_stack=volume,
            stress_stack=stress,
        )
        lateral = self.params.lateral_origin
        builder.add_grid(
            origin=(lateral, 0.0, lateral),
            end=(self.params.chamber_width, self.params.domain_height,
                 self.params.chamber_width),
            cell_size=self.params.cell_size,
        )
        builder.add_constitutive_law(law=law, law_state=law_state)
        builder.couple(shapefunction="quadratic")
        if self.params.quarter_symmetry:
            # Fold must precede every other grid force.
            builder.add_mirror_symmetry(axes=(0, 2), locations=(lateral, lateral),
                                        stage="fold")
        builder.add_gravity(gravity=jnp.array((0.0, -self.params.gravity, 0.0)),
                            is_apply_on_grid=True)
        probe_sdf_index, probe_force_index = self._build_chamber_and_cone(builder)
        damping_force_index = builder.add_damping(alpha=self.params.settle_damping)
        if self.params.quarter_symmetry:
            # Fill must follow every other grid force (contact, damping).
            builder.add_mirror_symmetry(axes=(0, 2), locations=(lateral, lateral),
                                        stage="fill")
        builder.set_solver(scheme="usl_aflip", alpha=self.params.solver_alpha,
                           exponential_F=True)
        solver, state = builder.build(dt=self.params.dt)
        return BuiltSimulation(
            solver=solver, state=state, probe_sdf_index=probe_sdf_index,
            probe_force_index=probe_force_index,
            damping_force_index=damping_force_index,
            initial_particle_count=position.shape[0],
        )


