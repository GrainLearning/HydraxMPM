"""Problem setup for 3D oedometric compression."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp

import equinox as eqx
import jax.numpy as jnp

import hydraxmpm as hdx
from OedPlaten import PlatenCollider
from OedTube import OedTubeCollider, OedTubeSDF
from SimParams import SimParams


@dataclass(frozen=True)
class BuiltSimulation:
    solver: object
    state: object
    platen_sdf_index: int
    platen_force_index: int
    wall_sdf_index: int | None


class OedSetup:
    def __init__(self, params: SimParams | None = None):
        self.params = params or SimParams()

    def _create_particles(self):
        params = self.params
        spacing = params.particle_spacing
        coords = [
            (jnp.arange(round(length / spacing)) + 0.5) * spacing
            for length in (params.width, params.width, params.height)
        ]
        xx, yy, zz = jnp.meshgrid(*coords, indexing="ij")
        position = jnp.stack((xx.ravel(), yy.ravel(), zz.ravel()), axis=1).astype(
            jnp.float64
        )
        if params.cross_section == "cylinder":
            radius = params.width / 2.0
            radial_distance_sq = (position[:, 0] - radius) ** 2 + (
                position[:, 1] - radius
            ) ** 2
            position = position[radial_distance_sq < radius**2]
        count = position.shape[0]
        volume = jnp.full(count, spacing**3, dtype=jnp.float64)
        density = jnp.full(count, params.bulk_density, dtype=jnp.float64)
        stress = jnp.broadcast_to(
            params.initial_confining_pressure * jnp.eye(3, dtype=jnp.float64),
            (count, 3, 3),
        )
        return position, volume, density, stress

    def _create_constitutive_law(self, stress, volume, density):
        params = self.params
        material = params.material
        count = volume.shape[0]
        volume_ref = volume

        if params.model == "drucker_prager":
            law = hdx.DruckerPrager(
                params=hdx.DruckerPragerParams(
                    bulk_modulus=material.bulk_modulus,
                    poisson_ratio=material.poisson_ratio,
                    mu_1=material.static_friction_coefficient,
                    mu_2=material.mu_2,
                    c0=material.c0,
                    mu_1_hat=material.mu_1_hat,
                    H=material.H,
                    density_cutoff=material.density_cutoff,
                    grain_density=material.grain_density,
                )
            )
            law_state = law.create_state_from_stress(stress)
        elif params.model == "mu_LC":
            # MuIExplicit computes p_EOS = K log(rho / rho_ref) and stores
            # J * p_EOS, where J = volume / volume_ref. Solve
            # x exp(-x) = p_initial / K, with x = log(volume_ref / volume).
            target = params.initial_confining_pressure / material.bulk_modulus
            lower, upper = 0.0, 1.0
            for _ in range(60):
                middle = 0.5 * (lower + upper)
                if middle * exp(-middle) < target:
                    lower = middle
                else:
                    upper = middle
            volume_ref = volume * exp(0.5 * (lower + upper))
            law = hdx.MuIExplicit(
                params=hdx.MuIExplicitParams(
                    mu_s=material.static_friction_coefficient,
                    mu_d=material.dynamic_friction_coefficient,
                    I_0=material.I_0,
                    grain_diameter=material.grain_diameter,
                    cell_size=params.cell_size,
                    bulk_modulus=material.bulk_modulus,
                    grain_density=material.grain_density,
                    alpha=material.mu_i_alpha,
                    regularization_rate=material.regularization_rate,
                    static_regularization=material.mu_i_static_regularization,
                    p_min_calc=material.p_min_calc,
                    viscosity_cfl=material.mu_i_viscosity_cfl,
                )
            )
            law_state = law.create_state()
        elif params.model == "elasto_plastic_inertial_curved":
            law = hdx.ElastoPlasticInertialCurved(
                params=hdx.ElastoPlasticInertialCurvedParams(
                    poisson_ratio=material.epi_nu,
                    M_csl=material.epi_M_csl,
                    lam=material.epi_lambda,
                    kap=material.epi_kappa,
                    gamma=material.epi_gamma,
                    M_inf=material.epi_M_inf,
                    I_M=material.epi_I_M,
                    I_v=material.epi_I_v,
                    p_v=material.epi_p_v,
                    u=material.epi_u,
                    R_ref=material.epi_R_ref,
                    grain_density=material.grain_density,
                    d=material.grain_diameter,
                )
            )
            p = params.initial_confining_pressure
            p_s_stack = jnp.full(count, 0.5 * p, dtype=jnp.float64)
            R_stack = jnp.ones(count, dtype=jnp.float64)
            density = law.give_density_stack(
                p_stack=jnp.full(count, p, dtype=jnp.float64),
                p_s_stack=p_s_stack,
                R_stack=R_stack,
            )
            law_state = law.create_state(
                stress_stack=stress, p_s_stack=p_s_stack, R_stack=R_stack
            )
        else:
            law = hdx.ModifiedCamClay(
                params=hdx.ModifiedCamClayParams(
                    poisson_ratio=material.poisson_ratio,
                    M=material.mcc_M,
                    lam=material.mcc_lambda,
                    kap=material.mcc_kappa,
                    N=material.mcc_N,
                    p_ref_model=material.mcc_reference_pressure,
                    grain_density=material.grain_density,
                )
            )
            law_state, stress, density = law.create_state_from_ocr(
                p_stack=jnp.full(
                    count, params.initial_confining_pressure, dtype=jnp.float64
                ),
                ocr_stack=1.0,
            )
        return law, law_state, stress, density, volume_ref

    def _add_boundaries(self, builder: hdx.SimBuilder):
        params = self.params
        builder.add_dirichlet_nodes(
            axis=2, location=0.0, components=(False, False, True), selector="less_equal"
        )
        wall_sdf_index = None
        if params.cross_section == "cylinder":
            wall_sdf_index = builder.add_sdf_object(
                sdf_logic=OedTubeSDF(radius=params.width / 2.0),
                center_of_mass=jnp.array([params.width / 2.0, params.width / 2.0, 0.0]),
            )
            builder.add_sdf_collider(
                custom_collider=OedTubeCollider(
                    sdf_idx=wall_sdf_index,
                    grid_contact_band=0.5 * params.cell_size,
                ),
            )
        platen_sdf_index = builder.add_sdf_object(
            sdf_logic=hdx.PlaneSDF(normal=(0.0, 0.0, -1.0)),
            center_of_mass=jnp.array([0.0, 0.0, params.height]),
            velocity=jnp.array([0.0, 0.0, -params.platen_speed]),
        )
        platen_collider = PlatenCollider(
            sdf_idx=platen_sdf_index,
            gap=0.0,
            force_index=len(builder.force_logics),
        )
        platen_force_index = builder.add_sdf_collider(
            custom_collider=platen_collider,
            custom_collider_state=platen_collider.create_state(),
        )
        return platen_sdf_index, platen_force_index, wall_sdf_index

    def build(self) -> BuiltSimulation:
        params = self.params
        if params.acoustic_cfl >= params.max_acoustic_cfl:
            raise ValueError(
                f"elastic CFL estimate {params.acoustic_cfl:.3g} exceeds "
                f"{params.max_acoustic_cfl:.3g}"
            )
        position, volume, density, stress = self._create_particles()
        law, law_state, stress, density, volume_ref = self._create_constitutive_law(
            stress, volume, density
        )
        builder = hdx.SimBuilder()
        builder.add_material_points(
            position_stack=position,
            velocity_stack=jnp.zeros_like(position),
            mass_stack=density * volume,
            volume_stack=volume,
            volume_ref_stack=volume_ref,
            stress_stack=stress,
        )
        if params.cross_section == "cylinder":
            builder.add_grid(
                origin=(-params.cell_size, -params.cell_size, 0.0),
                end=(params.width + params.cell_size, params.width + params.cell_size, params.height),
                cell_size=params.cell_size,
            )
        else:
            builder.add_grid(
                origin=(0.0, 0.0, 0.0),
                end=(params.width, params.width, params.height),
                cell_size=params.cell_size,
                periodic_axes=(True, True, False),
            )
        builder.add_constitutive_law(law=law, law_state=law_state)
        builder.couple(shapefunction="quadratic")
        platen_sdf_index, platen_force_index, wall_sdf_index = self._add_boundaries(
            builder
        )
        builder.set_solver(
            scheme="usl_aflip", alpha=params.solver_alpha, exponential_F=True
        )
        solver, state = builder.build(dt=params.dt)
        return BuiltSimulation(
            solver=solver,
            state=state,
            platen_sdf_index=platen_sdf_index,
            platen_force_index=platen_force_index,
            wall_sdf_index=wall_sdf_index,
        )

    def wrap_periodic(self, state):
        if self.params.cross_section != "periodic_block":
            return state
        mp = state.world.material_points[0]
        position = mp.position_stack.at[:, :2].set(
            jnp.mod(mp.position_stack[:, :2], self.params.width)
        )
        updated = eqx.tree_at(lambda item: item.position_stack, mp, position)
        world = eqx.tree_at(lambda item: item.material_points, state.world, (updated,))
        return eqx.tree_at(lambda item: item.world, state, world)
