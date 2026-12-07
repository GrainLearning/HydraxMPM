# Copyright (c) 2024, Retiefasuarus
# SPDX-License-Identifier: BSD-3-Clause
#
# Part of HydraxMPM: https://github.com/GrainLearning/HydraxMPM
# -*- coding: utf-8 -*-
"""
Explanation:

    This module contains a standard Update Stress Last (USL) Solver.

    Note that this solver should only be used for reference.

    We recommend the `USLAFLIP` solver for practical simulations as it is
    more stable and less dissipative.

    References:
         - De Vaucorbeil, Alban, et al. "Material point method after 25 years: Theory, implementation, and applications."
         - Hu, Yuanming, et al. "A moving least squares material point method with displacement discontinuity and two-way rigid body coupling."
"""

import equinox as eqx

from typing import Tuple, List, Optional, Dict

import jax.numpy as jnp
import jax

from jaxtyping import Array, Float, Int

from ..material_points.material_points import MaterialPointState

from .solver import BaseSolver, BaseSolverState

from ..common.simstate import SimState, SimCache, NodeGeometry, ParticleGeometry

from ..forces.force import Force

from .coupling import BodyCoupling

from ..constitutive_laws.constitutive_law import ConstitutiveLaw

from ..shapefunctions.mapping import InteractionCache

from ..sdf.sdfobject import SDFObjectBase, SDFObjectState

from ..grid.grid import GridDomain, GridArrays

from ..utils.math_helpers import get_pressure


def apply_fbar_correction_Bp(
    Bp,
    intr_cache,
    intr_p_mass_stack,
    num_grid_nodes,
    num_points,
    dt,
    dim,
    fbar_fraction=0.9,
    exponential_F=False,
    small_mass_cutoff=1e-7,
):
    """Smooth incremental volume change while preserving the deviatoric Bp.

    ``Bp`` is the compression-positive negative velocity gradient. For the
    exponential update, its trace determines the exact incremental Jacobian.
    For the linear update, a scalar trace shift is solved against det(I-Bp dt).
    The correction is applied to the particle deformation update, not P2G.
    """
    if dim not in (2, 3):
        raise ValueError("F-bar supports only 2D and 3D")
    if not 0.0 <= fbar_fraction <= 1.0:
        raise ValueError("fbar_fraction must be between 0 and 1")

    I_dim = jnp.diag(jnp.array([1.0, 1.0, float(dim == 3)], dtype=Bp.dtype))
    if exponential_F:
        delta_local = jnp.expm1(-jnp.trace(Bp * I_dim, axis1=1, axis2=2) * dt)
        J_local = 1.0 + delta_local
    else:
        A = jnp.eye(3, dtype=Bp.dtype) - Bp * dt
        if dim == 2:
            A = A.at[:, 2, 2].set(1.0)
        J_local = jnp.linalg.det(A)
        delta_local = J_local - 1.0

    node_weight = intr_cache.shape_vals * intr_p_mass_stack
    node_mass = (
        jnp.zeros((num_grid_nodes,), dtype=Bp.dtype)
        .at[intr_cache.node_hashes]
        .add(node_weight)
    )
    node_delta = (
        jnp.zeros((num_grid_nodes,), dtype=Bp.dtype)
        .at[intr_cache.node_hashes]
        .add(node_weight * delta_local.at[intr_cache.point_ids].get())
    )
    supported = node_mass > small_mass_cutoff
    node_delta_avg = jnp.where(
        supported, node_delta / jnp.maximum(node_mass, 1e-30), 0.0
    )
    gathered_delta = (
        jnp.zeros((num_points,), dtype=Bp.dtype)
        .at[intr_cache.point_ids]
        .add(intr_cache.shape_vals * node_delta_avg.at[intr_cache.node_hashes].get())
    )
    support = (
        jnp.zeros((num_points,), dtype=Bp.dtype)
        .at[intr_cache.point_ids]
        .add(
            intr_cache.shape_vals
            * supported.astype(Bp.dtype).at[intr_cache.node_hashes].get()
        )
    )
    delta_bar = jnp.where(
        support > 0.0,
        gathered_delta / jnp.maximum(support, 1e-30),
        delta_local,
    )
    delta_change = fbar_fraction * (delta_bar - delta_local)
    J_target = J_local + delta_change
    valid = (J_local > 0.0) & (J_target > 0.0)

    if exponential_F:
        safe_relative_change = jnp.where(
            valid, delta_change / jnp.maximum(J_local, 1e-30), 0.0
        )
        trace_shift = jnp.log1p(safe_relative_change) / (dim * dt)
    else:
        # Solve det(A + q I_dim) = J_target, where q = trace_shift * dt.
        # Newton starts at q=0; ordinary explicit steps have A near identity.
        q = jnp.zeros_like(J_local)
        for _ in range(6):
            M = A + q[:, None, None] * I_dim
            det_M = jnp.linalg.det(M)
            tr_M = jnp.trace(M * I_dim, axis1=1, axis2=2)
            if dim == 2:
                derivative = tr_M
            else:
                tr_M2 = jnp.trace((M @ M) * I_dim, axis1=1, axis2=2)
                derivative = 0.5 * (tr_M**2 - tr_M2)
            safe_derivative = jnp.where(jnp.abs(derivative) > 1e-12, derivative, 1.0)
            q = q + jnp.where(valid, (J_target - det_M) / safe_derivative, 0.0)
        trace_shift = q / dt

    corrected = Bp - trace_shift[:, None, None] * I_dim
    corrected = jnp.where(valid[:, None, None], corrected, Bp)
    if dim == 2:
        corrected = corrected.at[:, 2, 2].set(0.0)
    return corrected


def apply_delta_correction(
    mp_state: MaterialPointState,
    intr_cache: InteractionCache,
    domain: GridDomain,
) -> Tuple[Float[Array, "num_points dim"], Float[Array, ""]]:
    """
    Computes and applies the 1-step delta-correction (particle shifting) to reduce
    spatial clumping errors (Baumgarten & Kamrin, 2023).

    Returns:
        new_positions: Shifted particle coordinates.
        error_norm: The total L2-norm squared of the overshoot error ||[E]||_2^2.
    """
    dim = domain.dim
    #
    # Analytical background cell volume V_i = h^dim (Eq. 58)
    V_i = domain.cell_size**dim

    # -------------------------------------------------------------------------
    # 1. Gather particle volumes to interaction space and map to nodes (Eq. 58)
    # -------------------------------------------------------------------------
    intr_vol = mp_state.volume_stack.at[intr_cache.point_ids].get()
    weighted_vol = intr_cache.shape_vals * intr_vol

    # Scatter particle volume to grid nodes: \sum_p v_p * S_ip
    node_vol = (
        jnp.zeros((domain.num_cells,)).at[intr_cache.node_hashes].add(weighted_vol)
    )

    # Nodal Overshoot Error: E_i = max(0, node_vol_i - V_i) (Eq. 58)
    node_E = jnp.maximum(0.0, node_vol - V_i)

    # Global squared error norm: ||[E]||_2^2 = \sum_i E_i^2 (Eq. 59)
    total_error_norm_sq = jnp.sum(node_E**2)

    # -------------------------------------------------------------------------
    # 2. Compute error gradient w.r.t particle positions: 2 * v_p * \sum_i E_i * G_ip (Eq. 60/61)
    # -------------------------------------------------------------------------
    intr_E = node_E.at[intr_cache.node_hashes].get()
    shape_grads = intr_cache.shape_grads[:, :dim]

    # grad_interaction = 2 * v_p * E_i * \nabla N_i
    grad_term = 2.0 * intr_vol[:, None] * (intr_E[:, None] * shape_grads)

    # Scatter-add to particles to get \nabla_{x_p} ||[E]||_2^2
    p_grad_E = (
        jnp.zeros((mp_state.num_points, dim)).at[intr_cache.point_ids].add(grad_term)
    )

    # -------------------------------------------------------------------------
    # 3. Compute optimal step size b0 and shift vector \delta x_p (Eq. 63 & 64)
    # -------------------------------------------------------------------------
    sum_grad_sq = jnp.sum(p_grad_E * p_grad_E)

    # b_0 = ||[E]||_2^2 / \sum_p ||\nabla_{x_p} E||_2^2
    safe_denom = jnp.where(sum_grad_sq > 1e-12, sum_grad_sq, 1.0)
    b0 = jnp.where(sum_grad_sq > 1e-12, total_error_norm_sq / safe_denom, 0.0)

    # Shift vector: \delta x_p = -b0 * \nabla_{x_p} ||[E]||_2^2
    delta_x = -b0 * p_grad_E

    # 4. Apply shift, wrapping periodic axes and limiting non-periodic axes
    new_positions = mp_state.position_stack + delta_x

    origin = jnp.asarray(domain.origin, dtype=new_positions.dtype)
    end = jnp.asarray(domain.end, dtype=new_positions.dtype)
    grid_size = jnp.asarray(domain.grid_size, dtype=new_positions.dtype)
    periodic_axes = jnp.asarray(domain.periodic_axes, dtype=bool)

    min_bound = origin + 0.5 * domain.cell_size
    max_bound = origin + (grid_size - 0.5) * domain.cell_size
    clipped_positions = jnp.clip(new_positions, min_bound, max_bound)
    wrapped_positions = jnp.mod(new_positions - origin, end - origin) + origin
    new_positions = jnp.where(
        periodic_axes[None, :],
        wrapped_positions,
        clipped_positions,
    )

    return new_positions, total_error_norm_sq


def apply_nodal_pressure_smoothing(
    stress_stack: Float[Array, "num_points 3 3"],
    mp_state: MaterialPointState,
    intr_cache: InteractionCache,
    grid_mass_stack: Float[Array, "num_grid_nodes"],
    num_grid_nodes: int,
    dim: int,
) -> Float[Array, "num_points 3 3"]:
    """
    Smooths the pressure field using mass-weighted nodal averaging.
    sigma_new = sigma_old - (P_noisy - P_smoothed) * I  (for compression-positive)
    """
    # 1. Compute current "noisy" pressure (compression-positive: p = tr(sigma)/3)
    p_noisy = jnp.trace(stress_stack, axis1=1, axis2=2) / 3.0

    # 2. Gather to interaction level
    intr_p = p_noisy.at[intr_cache.point_ids].get()
    intr_mass = mp_state.mass_stack.at[intr_cache.point_ids].get()

    # 3. P2G: Scatter mass-weighted pressure to grid nodes
    weighted_p = intr_cache.shape_vals * intr_mass * intr_p
    node_p_num = jnp.zeros((num_grid_nodes,)).at[intr_cache.node_hashes].add(weighted_p)

    # Compute nodal average pressure (with small mass cutoff to protect empty air nodes)
    safe_grid_mass = jnp.where(grid_mass_stack > 1e-6, grid_mass_stack, 1.0)
    grid_p_avg = jnp.where(grid_mass_stack > 1e-6, node_p_num / safe_grid_mass, 0.0)

    # 4. G2P: Gather smoothed pressure back to particles
    p_smoothed = (
        jnp.zeros((stress_stack.shape[0],))
        .at[intr_cache.point_ids]
        .add(intr_cache.shape_vals * grid_p_avg.at[intr_cache.node_hashes].get())
    )

    # 5. Correct the Stress Tensor (Remove noisy p, add smoothed p)
    # sigma_new = s + p_smoothed * I = (sigma - p_noisy * I) + p_smoothed * I
    p_diff = p_noisy - p_smoothed
    correction = -p_diff[:, None, None] * jnp.eye(3)

    return stress_stack + correction


class USLSolverState(BaseSolverState):
    """State class for USL Solver. Currently empty for type consistency."""

    pass


class USLSolver(BaseSolver):
    """Update Stress Last (USL) Solver for MPM simulations.


    Attributes:
        alpha: Blending factor between FLIP and PIC updates (0.0 = PIC, 1.0 = FLIP).
        grid_domains: Spatial-computational spaces for grids.
        couplings: Defines how material connect to the spaces.
        constitutive_laws: Tuple of ConstitutiveLaw instances for material behavior.
        forces: Tuple of Force instances applied during simulation.
        fbar_fraction: Fraction of nodally averaged incremental Jacobian used
            for the deformation update (0 disables F-bar; default 0).
    """

    alpha: float = eqx.field(static=True)
    use_delta_correction: bool = eqx.field(static=False)
    fbar_fraction: float = eqx.field(static=True)

    grid_domains: Tuple[GridDomain, ...] = eqx.field(static=True)

    couplings: Tuple[BodyCoupling, ...]

    constitutive_laws: Tuple[ConstitutiveLaw, ...]

    forces: Tuple[Force, ...]

    sdf_logics: Tuple[SDFObjectBase, ...]

    active_p_ids: Tuple[int, ...] = eqx.field(static=True)
    active_g_ids: Tuple[int, ...] = eqx.field(static=True)

    def __init__(
        self,
        *,
        grid_domains: Tuple[GridDomain, ...],
        constitutive_laws: Tuple[ConstitutiveLaw, ...],
        couplings: Tuple[BodyCoupling, ...] = (),
        forces: Optional[Tuple[Force, ...]] = (),
        sdf_logics: Optional[Tuple[SDFObjectBase, ...]] = (),
        alpha=0.99,
        use_delta_correction: bool = False,
        fbar_fraction: float = 0.0,
    ):
        if not 0.0 <= fbar_fraction <= 1.0:
            raise ValueError("fbar_fraction must be between 0 and 1")
        self.constitutive_laws = constitutive_laws
        self.couplings = couplings
        self.forces = forces
        self.sdf_logics = sdf_logics
        self.grid_domains = grid_domains
        self.alpha = alpha
        self.use_delta_correction = use_delta_correction
        self.fbar_fraction = fbar_fraction

        p_set = sorted(list(set(c.p_idx for c in couplings)))
        g_set = sorted(list(set(c.g_idx for c in couplings)))

        self.active_p_ids = tuple(p_set)
        self.active_g_ids = tuple(g_set)

    def create_state(self, mp_state) -> USLSolverState:
        """Creates a default USLSolverState instance."""
        return USLSolverState()

    def __call__(
        self,
        state: SimState,
    ) -> SimState:
        """
        Advances the simulation by one timestep dt.
        Usage: new_state = solver(old_state)
        """
        # unpack  mutable from previous global state
        dt = state.dt
        time = state.time

        world = state.world
        mechanics = state.mechanics

        # kinematics (Move SDFs) & Reset
        world, mechanics = self._kinematic_update(world, mechanics, dt, time)

        world, mechanics = self._reset_material_points(world, mechanics, dt, time)

        # create fresh zeroed grids in cache
        grids = [GridArrays.new(domain) for domain in self.grid_domains]

        sim_cache = SimCache(grids=grids, interactions={}, node_geoms={}, mp_geoms={})

        # node-particle connectivity (shape Functions + correction)
        world, mechanics, sim_cache = self._compute_connectivity(
            world, mechanics, sim_cache, dt, time
        )

        # Particle to Grid Transfer
        world, mechanics, sim_cache = self._p2g(world, mechanics, sim_cache, dt, time)

        sim_cache, grid_union_masks = self._get_nodes_sdfs(world, sim_cache, dt, time)

        # Integrate grid forces
        world, mechanics, sim_cache = self._integrate_grid(
            world, mechanics, sim_cache, dt, time
        )

        # Grid to Particle Transfer
        world, mechanics, sim_cache = self._g2p(world, mechanics, sim_cache, dt, time)

        # # Constitutive update
        world, mechanics, sim_cache = self._constitutive_update(
            world, mechanics, sim_cache, dt, time
        )

        if self.use_delta_correction:
            world, mechanics, sim_cache = self._delta_correction(
                world, mechanics, sim_cache, dt, time
            )
        sim_cache, mp_union_masks = self._get_particle_sdfs(world, sim_cache, dt, time)

        for force in self.forces:
            world, mechanics, sim_cache = force.apply_particle_constraints(
                world,
                mechanics,
                sim_cache,
                self.sdf_logics,
                self.couplings,
                self.grid_domains,
                dt,
                time,
            )

        time = time + dt

        step = state.step + 1
        state = eqx.tree_at(
            lambda s: (s.world, s.mechanics, s.step, s.time),
            state,
            (world, mechanics, step, time),
        )

        return state

    def _kinematic_update(self, world, mechanics, dt, time):

        # Apply forces hook 1 (e.g., move rigid body) over all couplings (not just active pairs)
        for force in self.forces:
            world, mechanics = force.apply_kinematics(
                world, mechanics, self.sdf_logics, self.couplings, dt, time
            )

        new_sdf_states = []
        for i, sdf_logic in enumerate(self.sdf_logics):
            sdf_state = sdf_logic.update_kinematics(world.sdfs[i], dt)
            new_sdf_states.append(sdf_state)

        # Repack
        world = eqx.tree_at(lambda w: w.sdfs, world, tuple(new_sdf_states))
        return world, mechanics

    def _reset_material_points(self, world, mechanics, dt, time):

        mp_states = list(world.material_points)

        active_particles_ids = set(c.p_idx for c in self.couplings)

        for p_id in active_particles_ids:
            mp = mp_states[p_id]
            if isinstance(mp, MaterialPointState):
                mp_states[p_id] = eqx.tree_at(
                    lambda s: (s.F_inc_stack, s.force_stack),
                    mp,
                    (mp.F_inc_stack.at[:].set(0.0), mp.force_stack.at[:].set(0.0)),
                )

        # Repack
        world = eqx.tree_at(
            lambda w: w.material_points,
            world,
            tuple(mp_states),
        )
        return world, mechanics

    def _compute_connectivity(self, world, mechanics, sim_cache, dt, time):
        # Compute connectivity of material points to grid nodes, node hashes, shape functions etc.

        for c in self.couplings:
            sim_cache.interactions[(c.p_idx, c.g_idx)] = c.shape_map.compute(
                world.material_points[c.p_idx].position_stack,
                origin=self.grid_domains[c.g_idx].origin,
                grid_size=self.grid_domains[c.g_idx].grid_size,
                inv_cell_size=self.grid_domains[c.g_idx]._inv_cell_size,
            )
        return world, mechanics, sim_cache

    def _get_nodes_sdfs(self, world, sim_cache, dt, time):

        # returns union of blockage masks over all SDFs for each grid
        grid_union_masks = {}
        for g_idx, domain in enumerate(self.grid_domains):
            node_pos = domain.position_stack

            # Accumulator: 0.0 = Out, 1.0 = In
            union_mask = jnp.zeros((domain.num_cells,))

            for s_idx, sdf_logic in enumerate(self.sdf_logics):
                sdf_state = world.sdfs[s_idx]

                dists = sdf_logic.get_signed_distance_stack(sdf_state, node_pos)
                normals = sdf_logic.get_normal_stack(sdf_state, node_pos)
                wall_vels = sdf_logic.get_velocity_stack(sdf_state, node_pos, dt)
                friction = sdf_logic.get_surface_friction_stack(sdf_state, node_pos)

                # dists = dists - domain.cell_size
                sim_cache.node_geoms[(g_idx, s_idx)] = NodeGeometry(
                    dists=dists, normals=normals, wall_vels=wall_vels, friction=friction
                )

                is_in = (dists <= 0.0).astype(jnp.float32)
                union_mask = jnp.maximum(union_mask, is_in)

            grid_union_masks[g_idx] = union_mask

        return sim_cache, grid_union_masks

    def _get_particle_sdfs(self, world, sim_cache, dt, time):

        mp_union_masks = {}
        for c in self.couplings:
            p_idx, g_idx = c.p_idx, c.g_idx
            mp_state = world.material_points[p_idx]
            domain = self.grid_domains[g_idx]

            union_mask = jnp.zeros(mp_state.num_points)

            for p_idx, mp_state in enumerate(world.material_points):
                for s_idx, sdf_logic in enumerate(self.sdf_logics):
                    sdf_state = world.sdfs[s_idx]

                    dists = sdf_logic.get_signed_distance_stack(
                        sdf_state, mp_state.position_stack
                    )

                    normals = sdf_logic.get_normal_stack(
                        sdf_state, mp_state.position_stack
                    )
                    wall_vels = sdf_logic.get_velocity_stack(
                        sdf_state, mp_state.position_stack, dt
                    )
                    frictions = sdf_logic.get_surface_friction_stack(
                        sdf_state, mp_state.position_stack
                    )

                    sim_cache.mp_geoms[(p_idx, s_idx)] = ParticleGeometry(
                        dists=dists,
                        normals=normals,
                        wall_vels=wall_vels,
                        friction=frictions,
                    )

                    is_in = (dists <= 0.0).astype(jnp.float32)
                    union_mask = jnp.maximum(union_mask, is_in)

                mp_union_masks[p_idx] = union_mask

        return sim_cache, mp_union_masks

    def _p2g(self, world, mechanics, sim_cache, dt, time):

        # Apply forces hook 2 to modify material point forces (e.g., apply external forces on points)
        for force in self.forces:
            world, mechanics, sim_cache = force.apply_pre_p2g(
                world,
                mechanics,
                sim_cache,
                self.sdf_logics,
                self.couplings,
                self.grid_domains,
                dt,
                time,
            )

        grids = list(sim_cache.grids)
        mp_states = list(world.material_points)

        for c in self.couplings:
            # Ignore non-MPM couplings
            if c.skip_mpm_logic:
                continue
            mp_state = mp_states[c.p_idx]
            grid_cache = grids[c.g_idx]
            intr_cache = sim_cache.interactions[(c.p_idx, c.g_idx)]

            """Particle to Grid Transfer."""
            # --- Operations in interaction space ---
            # Gather particle data
            intr_masses_stack = mp_state.mass_stack.at[intr_cache.point_ids].get()
            intr_velocities_stack = mp_state.velocity_stack.at[
                intr_cache.point_ids
            ].get()
            # intr_volume_stack = mp_state.volume_stack.at[intr_cache.point_ids].get()

            intr_volume_ref_stack = mp_state.volume_ref_stack.at[
                intr_cache.point_ids
            ].get()

            intr_ext_forces_stack = mp_state.force_stack.at[intr_cache.point_ids].get()
            intr_stress_stack = mp_state.stress_stack.at[intr_cache.point_ids].get()

            # TODO_CODE_CLEANUP can be used to sanitize the simulation
            # valid_mask = jnp.all(jnp.isfinite(intr_velocities_stack), axis=1) & jnp.all(
            #     jnp.isfinite(intr_stress_stack), axis=(1, 2)
            # )

            # Compute weighted momentum and mass contributions
            weighted_mass_stack = intr_cache.shape_vals * intr_masses_stack
            weighted_moment_stack = weighted_mass_stack[:, None] * intr_velocities_stack

            # Compute forces contributions
            # External forces
            weighted_ext_force_stack = (
                intr_cache.shape_vals[:, None] * intr_ext_forces_stack
            )
            # Internal forces
            intern_force_term_stack = (
                intr_stress_stack @ intr_cache.shape_grads[..., None]
            ).squeeze(-1)
            intern_force_term_stack = intern_force_term_stack[:, : grid_cache.dim]

            # compression positive for forces
            weighted_intern_force_stack = (
                1.0 * intr_volume_ref_stack[:, None] * intern_force_term_stack
            )

            # --- Scatter to grid ---
            grid_mass_stack = grid_cache.mass_stack.at[intr_cache.node_hashes].add(
                weighted_mass_stack
            )
            grid_moment_stack = grid_cache.moment_stack.at[intr_cache.node_hashes].add(
                weighted_moment_stack
            )

            grid_force_stack = grid_cache.force_stack.at[intr_cache.node_hashes].add(
                weighted_intern_force_stack + weighted_ext_force_stack
            )

            grids[c.g_idx] = eqx.tree_at(
                lambda s: (s.mass_stack, s.moment_stack, s.force_stack),
                grid_cache,
                (
                    grid_mass_stack,
                    grid_moment_stack,
                    grid_force_stack,
                ),
            )

        sim_cache = eqx.tree_at(
            lambda s: s.grids,
            sim_cache,
            tuple(grids),
        )
        return world, mechanics, sim_cache

    def _integrate_grid(self, world, mechanics, sim_cache, dt, time):
        """Integrate grid forces to update momenta. Explicit Euler integration m_new =m_old + f * dt."""

        for force in self.forces:
            world, mechanics, sim_cache = force.apply_grid_forces(
                world,
                mechanics,
                sim_cache,
                self.sdf_logics,
                self.couplings,
                self.grid_domains,
                dt,
                time,
            )

        # Integrate grid forces to moments
        grids = list(sim_cache.grids)

        for c in self.couplings:
            if c.skip_mpm_logic:
                continue

            grid_cache = grids[c.g_idx]

            grid_moment_nt_stack = grid_cache.moment_stack + grid_cache.force_stack * dt
            grid_cache = eqx.tree_at(
                lambda s: s.moment_nt_stack, grid_cache, grid_moment_nt_stack
            )

            grids[c.g_idx] = grid_cache

        sim_cache = eqx.tree_at(lambda s: s.grids, sim_cache, tuple(grids))

        for force in self.forces:
            world, mechanics, sim_cache = force.apply_grid_moments(
                world,
                mechanics,
                sim_cache,
                self.sdf_logics,
                self.couplings,
                self.grid_domains,
                dt,
                time,
            )

        return world, mechanics, sim_cache

    def _g2p(
        self,
        world,
        mechanics,
        sim_cache,
        dt,
        time,
    ):
        """Grid to Particle Transfer."""

        grids = list(sim_cache.grids)

        mp_states = list(world.material_points)

        for c in self.couplings:
            if c.skip_mpm_logic:
                continue

            grid_cache = grids[c.g_idx]
            intr_cache = sim_cache.interactions[(c.p_idx, c.g_idx)]
            mp_state = mp_states[c.p_idx]

            # --- Operations in interaction space ---
            # Gather grid data
            intr_mass_stack = grid_cache.mass_stack.at[intr_cache.node_hashes].get()
            intr_momement_stack = grid_cache.moment_stack.at[
                intr_cache.node_hashes
            ].get()
            intr_momement_nt_stack = grid_cache.moment_nt_stack.at[
                intr_cache.node_hashes
            ].get()

            # apply operations in interaction space
            # We do not add small mass correction for USL?
            # but keep it simple for reference?
            safe_masses = jnp.where(intr_mass_stack > 1e-12, intr_mass_stack, 1.0)[
                :, None
            ]
            mask = (intr_mass_stack > 1e-12)[:, None]

            # Get old velocity from grid
            intr_vels = jnp.where(mask, intr_momement_stack / safe_masses, 0.0)

            # Get new velocity from grid
            intr_vels_nt = jnp.where(mask, intr_momement_nt_stack / safe_masses, 0.0)

            # Get weighted velocity, and velocity difference from grid
            intr_delta_vels = intr_vels_nt - intr_vels
            weighted_delta_vels = intr_cache.shape_vals[:, None] * intr_delta_vels
            weighted_vels_nt = intr_cache.shape_vals[:, None] * intr_vels_nt

            # Apply padding to velocities to compute shape function gradients in 3D
            # considering plane strain case
            padding = (0, 3 - grid_cache.dim)
            intr_vels_nt_3d = jnp.pad(intr_vels_nt, ((0, 0), padding))

            # Compression-positive velocity gradient:
            # L_ij = -sum_I v_Ii * dN_I/dx_j
            weighted_L = -jnp.einsum(
                "ni,nj->nij", intr_vels_nt_3d, intr_cache.shape_grads
            )

            # Particle velocity differences on grid
            p_delta_vel = (
                jnp.zeros((mp_state.num_points, grid_cache.dim))
                .at[intr_cache.point_ids]
                .add(weighted_delta_vels)
            )

            # Particle new velocity
            p_vel_nt = (
                jnp.zeros((mp_state.num_points, grid_cache.dim))
                .at[intr_cache.point_ids]
                .add(weighted_vels_nt)
            )

            # Particle velocity gradient
            p_L = (
                jnp.zeros((mp_state.num_points, 3, 3))
                .at[intr_cache.point_ids]
                .add(weighted_L)
            )

            # Full FLIP
            v_flip = mp_state.velocity_stack + p_delta_vel

            # FLIP/PIC blending
            p_velocity_next = self.alpha * v_flip + (1.0 - self.alpha) * p_vel_nt

            p_position_next = mp_state.position_stack + p_vel_nt * dt
            # Update deformation Gradient and volume
            I = jnp.eye(3)
            if grid_cache.dim == 2:
                p_L = p_L.at[:, 2, 2].set(0.0)

            if self.fbar_fraction > 0.0:
                p_L = apply_fbar_correction_Bp(
                    p_L,
                    intr_cache,
                    mp_state.mass_stack.at[intr_cache.point_ids].get(),
                    grid_cache.mass_stack.shape[0],
                    mp_state.num_points,
                    dt,
                    dim=grid_cache.dim,
                    fbar_fraction=self.fbar_fraction,
                    exponential_F=False,
                )

            # compression positive
            F_inc = I - p_L * dt

            if grid_cache.dim == 2:
                F_inc = F_inc.at[:, 2, 2].set(1.0)

            # optionally store deformation gradient if tracked
            if mp_state.F_stack is not None:
                F_stack = jnp.einsum("ijk,ikl->ijl", F_inc, mp_state.F_stack)
            else:
                F_stack = None

            J_inc = jnp.linalg.det(F_inc)
            p_volume_next = mp_state.volume_stack * J_inc
            mp_state = eqx.tree_at(
                lambda s: (
                    s.velocity_stack,
                    s.position_stack,
                    s.volume_stack,
                    s.F_inc_stack,
                    s.F_stack,
                ),
                mp_state,
                (p_velocity_next, p_position_next, p_volume_next, F_inc, F_stack),
            )
            mp_states[c.p_idx] = mp_state
            world = eqx.tree_at(
                lambda w: (w.material_points,),
                world,
                (tuple(mp_states),),
            )

        return world, mechanics, sim_cache

    def _constitutive_update(self, world, mechanics, sim_cache, dt, time):

        mp_states = list(world.material_points)
        constitutive_law_states = list(mechanics.constitutive_laws)
        for i, c in enumerate(self.couplings):
            if c.skip_mpm_logic:
                continue

            mp_state = mp_states[c.p_idx]
            constitutive_law_state = constitutive_law_states[c.c_idx]

            # Update material point, and internal variables via constitutive law
            mp_state, constitutive_law_state = self.constitutive_laws[c.c_idx].update(
                mp_state,
                constitutive_law_state,
                dt,
            )

            # grid_cache = sim_cache.grids[c.g_idx]
            # intr_cache = sim_cache.interactions[(c.p_idx, c.g_idx)]
            #
            # smoothed_stress = apply_nodal_pressure_smoothing(
            #     stress_stack=mp_state.stress_stack,
            #     mp_state=mp_state,
            #     intr_cache=intr_cache,
            #     grid_mass_stack=grid_cache.mass_stack,
            #     num_grid_nodes=grid_cache.mass_stack.shape[0],
            #     dim=grid_cache.dim,
            # )
            #
            # mp_state = eqx.tree_at(lambda s: s.stress_stack, mp_state, smoothed_stress)

            mp_states[c.p_idx] = mp_state
            constitutive_law_states[c.c_idx] = constitutive_law_state

        world = eqx.tree_at(lambda w: (w.material_points,), world, (tuple(mp_states),))
        mechanics = eqx.tree_at(
            lambda m: (m.constitutive_laws,),
            mechanics,
            (tuple(constitutive_law_states),),
        )
        return world, mechanics, sim_cache

    def _delta_correction(self, world, mechanics, sim_cache, dt, time):
        """Applies delta-correction particle shifting and updates connectivity."""
        mp_states = list(world.material_points)

        for c in self.couplings:
            if c.skip_mpm_logic:
                continue

            mp_state = mp_states[c.p_idx]
            domain = self.grid_domains[c.g_idx]

            intr_cache = c.shape_map.compute(
                mp_state.position_stack,
                origin=domain.origin,
                grid_size=domain.grid_size,
                inv_cell_size=domain._inv_cell_size,
            )

            # 1. Compute shifted particle positions from the post-G2P mapping
            new_positions, _ = apply_delta_correction(mp_state, intr_cache, domain)

            # 2. Update particle positions in state
            mp_state = eqx.tree_at(
                lambda s: s.position_stack,
                mp_state,
                new_positions,
            )
            mp_states[c.p_idx] = mp_state

            # 3. Recompute shape function connectivity for the shifted positions
            sim_cache.interactions[(c.p_idx, c.g_idx)] = c.shape_map.compute(
                new_positions,
                origin=domain.origin,
                grid_size=domain.grid_size,
                inv_cell_size=domain._inv_cell_size,
            )

        world = eqx.tree_at(
            lambda w: w.material_points,
            world,
            tuple(mp_states),
        )
        return world, mechanics, sim_cache
