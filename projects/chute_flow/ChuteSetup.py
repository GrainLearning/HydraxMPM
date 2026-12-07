"""Problem setup for the periodic granular chute-flow benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import equinox as eqx
import jax.numpy as jnp
import numpy as np

import hydraxmpm as hdx
from SimParams import SimParams


@dataclass(frozen=True)
class BuiltSimulation:
    solver: object
    state: object


class ChuteSetup:
    def __init__(self, params: SimParams | None = None):
        self.params = params or SimParams()

    def _create_particles(self):
        params = self.params
        length = params.periodic_x_max - params.periodic_x_min
        n_cells_x = int(round(length / params.cell_size))
        n_cells_y = int(round(params.fill_depth / params.cell_size))
        if not np.isclose(n_cells_x * params.cell_size, length):
            raise ValueError("periodic length must be an integer number of cells")
        if not np.isclose(n_cells_y * params.cell_size, params.fill_depth):
            raise ValueError("fill depth must be an integer number of cells")

        spacing = params.particle_spacing
        stream = (
            params.periodic_x_min
            + (jnp.arange(n_cells_x * params.particles_per_axis) + 0.5) * spacing
        )
        normal = (
            params.base_y
            + (jnp.arange(n_cells_y * params.particles_per_axis) + 0.5) * spacing
        )
        xx, yy = jnp.meshgrid(stream, normal, indexing="xy")
        position = jnp.stack([xx.ravel(), yy.ravel()], axis=-1).astype(jnp.float64)
        velocity = jnp.zeros_like(position)
        density = jnp.full(position.shape[0], params.bulk_density, dtype=jnp.float64)
        volume = jnp.full(
            position.shape[0],
            params.cell_size**2 / params.ppc,
            dtype=jnp.float64,
        )
        mass = density * volume
        return position, velocity, density, mass, volume

    def _initialize_lithostatic_stress(self, position, density):
        """Return a compression-positive stress field in chute coordinates."""
        params = self.params
        depth_below_surface = jnp.maximum(
            params.base_y + params.fill_depth - position[:, 1], 0.0
        )
        theta = jnp.deg2rad(params.chute_angle_deg)
        sigma_yy = density * 9.81 * jnp.cos(theta) * depth_below_surface
        sigma_xy = -density * 9.81 * jnp.sin(theta) * depth_below_surface
        sigma_xx = params.lateral_stress_ratio * sigma_yy
        sigma_zz = params.lateral_stress_ratio * sigma_yy

        stress = jnp.zeros((position.shape[0], 3, 3), dtype=jnp.float64)
        stress = stress.at[:, 0, 0].set(sigma_xx)
        stress = stress.at[:, 1, 1].set(sigma_yy)
        stress = stress.at[:, 2, 2].set(sigma_zz)
        stress = stress.at[:, 0, 1].set(sigma_xy)
        stress = stress.at[:, 1, 0].set(sigma_xy)
        return stress

    def build(self) -> BuiltSimulation:
        params = self.params
        if params.acoustic_cfl is not None and params.acoustic_cfl > params.max_acoustic_cfl + 1e-12:
            raise ValueError(
                f"initial acoustic CFL {params.acoustic_cfl:.3g} exceeds "
                f"{params.max_acoustic_cfl:.3g}; reduce dt or increase cell_size"
            )
        material = params.material
        position, velocity, density, mass, volume = self._create_particles()
        stress = self._initialize_lithostatic_stress(position, density)
        pressure = jnp.trace(stress, axis1=1, axis2=2) / 3.0
        volume_ref = volume

        model_name = params.model
        if model_name == "mu_LC":
            # Invert p = K log(rho / rho_ref) so the EOS represents the
            # prescribed lithostatic pressure in the initial configuration.
            volume_ref = volume * jnp.exp(pressure / material.bulk_modulus)
            J_initial = volume / volume_ref
            stress = J_initial[:, None, None] * stress

            law_params = hdx.MuIExplicitParams(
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
            law = hdx.MuIExplicit(params=law_params)
            law_state = law.create_state()

        elif model_name == "newtonfluid":
            # A fluid initially at rest has no supported shear stress. Its
            # hydrostatic normal pressure is represented by the Tait EOS.
            stress = stress.at[:, 0, 1].set(0.0)
            stress = stress.at[:, 1, 0].set(0.0)
            volume_ref = volume * jnp.power(
                1.0 + pressure / material.bulk_modulus,
                1.0 / material.newton_beta,
            )
            J_initial = volume / volume_ref
            stress = J_initial[:, None, None] * stress
            law = hdx.NewtonFluid(
                params=hdx.NewtonFluidParams(
                    bulk_modulus=material.bulk_modulus,
                    viscosity=material.newton_viscosity,
                    beta=material.newton_beta,
                )
            )
            law_state = law.create_state()

        elif model_name == "mu_phi":
            law_params = hdx.MuIPhiIExplicitParams(
                mu_s=material.static_friction_coefficient,
                mu_d=material.dynamic_friction_coefficient,
                I_0=material.I_0,
                grain_diameter=material.grain_diameter,
                cell_size=params.cell_size,
                grain_density=material.grain_density,
                alpha=material.mu_i_alpha,
                regularization_rate=material.regularization_rate,
                static_regularization=material.mu_i_static_regularization,
                p_min_calc=material.p_min_calc,
                viscosity_cfl=material.mu_i_viscosity_cfl,
                phi_c=material.phi_c,
                I_phi=material.I_phi,
                p_phi=material.p_phi,
            )
            law = hdx.MuIPhiIExplicit(params=law_params)
            # Match the prescribed initial lithostatic pressure at zero shear.
            density = law.density_from_pressure(pressure)
            mass = density * volume
            law_state = law.create_state()

        elif model_name == "drucker_prager":
            law_params = hdx.DruckerPragerParams(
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
            law = hdx.DruckerPrager(params=law_params)
            law_state = law.create_state_from_stress(stress)
        elif model_name == "elasto_plastic_inertial_curved":
            law = hdx.EEPI(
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
            p_s = 0.5 * pressure
            R = jnp.ones_like(pressure)
            density = law.give_density_stack(pressure, p_s, R)
            mass = density * volume
            law_state = law.create_state(stress_stack=stress, p_s_stack=p_s, R_stack=R)
        else:
            raise ValueError(f"Unsupported canonical model {model_name!r}")

        builder = hdx.SimBuilder()
        builder.add_material_points(
            position_stack=position,
            velocity_stack=velocity,
            mass_stack=mass,
            volume_stack=volume,
            volume_ref_stack=volume_ref,
            stress_stack=stress,
        )
        builder.add_grid(
            origin=params.origin,
            end=params.end,
            cell_size=params.cell_size,
            periodic_axes=(True, False),
        )
        builder.add_constitutive_law(law=law, law_state=law_state)
        builder.couple(shapefunction=params.shapefunction)
        builder.add_gravity(gravity=params.gravity, is_apply_on_grid=True)

        # Fix tangential velocity at the wall while leaving ghost-row
        # tangential velocities free to represent the basal shear slope.
        builder.add_dirichlet_nodes(
            axis=1,
            location=params.base_y,
            components=(True, False),
            selector="equal",
        )
        # Constrain normal velocity at and below the base to support the bed.
        builder.add_dirichlet_nodes(
            axis=1,
            location=params.base_y,
            components=(False, True),
            selector="less_equal",
        )
        solver_kwargs = dict(
            scheme=params.solver_scheme,
            alpha=params.solver_alpha,
        )
        if params.solver_scheme == "usl_aflip":
            solver_kwargs["exponential_F"] = True
        builder.set_solver(**solver_kwargs)

        solver, state = builder.build(dt=params.dt)
        self._validate_initial_state(solver, state)
        return BuiltSimulation(solver=solver, state=state)

    def _validate_initial_state(self, solver, state):
        params = self.params
        mp = state.world.material_points[0]
        expected_volume = params.cell_size**2 / params.ppc
        expected_mass = (
            jnp.sum(mp.density_stack * mp.volume_stack)
            if params.model in ("elasto_plastic_inertial_curved", "mu_phi")
            else params.bulk_density
            * (params.periodic_x_max - params.periodic_x_min)
            * params.fill_depth
        )
        actual_mass = float(jnp.sum(mp.mass_stack))

        if not np.isclose(float(mp.volume_stack[0]), expected_volume):
            raise ValueError("particle volume is inconsistent with cell_size and ppc")
        if not np.isclose(actual_mass, expected_mass, rtol=1.0e-6):
            raise ValueError(
                f"particle mass {actual_mass} does not match bed mass {expected_mass}"
            )
        if solver.grid_domains[0].periodic_axes != (True, False):
            raise ValueError("streamwise grid axis is not periodic")
        if not bool(jnp.all(jnp.isfinite(mp.stress_stack))):
            raise ValueError("initial stress contains non-finite values")

    def wrap_periodic_streamwise(self, state):
        mp_states = list(state.world.material_points)
        mp = mp_states[0]
        params = self.params
        period = params.periodic_x_max - params.periodic_x_min
        wrapped_x = (
            jnp.mod(mp.position_stack[:, 0] - params.periodic_x_min, period)
            + params.periodic_x_min
        )
        updated_mp = eqx.tree_at(
            lambda item: item.position_stack,
            mp,
            mp.position_stack.at[:, 0].set(wrapped_x),
        )
        mp_states[0] = updated_mp
        world = eqx.tree_at(
            lambda item: item.material_points, state.world, tuple(mp_states)
        )
        return eqx.tree_at(lambda item: item.world, state, world)
