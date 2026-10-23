# # Copyright (c) 2024, Retiefasuarus
# # SPDX-License-Identifier: BSD-3-Clause
# #
# # Part of HydraxMPM: https://github.com/GrainLearning/HydraxMPM

# # -*- coding: utf-8 -*-
"""
Explanation:

    This module implements the USL-AFLIP solver for the Material Point Method (MPM).

    The USL-AFLIP has a state `USLAFLIPState` and solver logic `USLAFLIP`.

    Additional features:
        - **AFLIP/APIC**: Preserves angular momentum and reduces dissipation compared to PIC.
        - **CFL Limiting**: Clamps particle velocity to a fraction of cell_size/dt.
        - **Dynamic Alpha**: Blends FLIP/PIC based on particle support to prevent instability in empty cells.
        - **Position Correction**: Uses separate velocity fields for position update to avoid the "positional trap".


    References:
    - Fei, Yun, et al. "Revisiting integration in the material point method: a scheme for easier separation and less dissipation."
    - Jiang, Chenfanfu, et al. "The affine particle-in-cell method."

"""

import equinox as eqx

from typing import Self, Tuple

import jax.numpy as jnp

from ..grid.grid import GridDomain
from ..material_points.material_points import MaterialPointState

from .solver import BaseSolver, BaseSolverState

from ..common.simstate import SimState

from ..forces.force import Force

from .coupling import BodyCoupling

from ..constitutive_laws.constitutive_law import ConstitutiveLaw

from ..forces.sdf_collider import apply_frictional_contact

from ..shapefunctions.mapping import InteractionCache

from ..sdf.sdfobject import SDFObjectBase

from jaxtyping import Float, Array

from typing import Tuple, Optional

from .usl import USLSolver
import jax


def apply_fbar_correction_Bp(
    Bp: Float[Array, "num_points 3 3"],
    intr_cache: InteractionCache,
    intr_p_mass_stack: Float[Array, "num_intr"],
    num_grid_nodes: int,
    num_points: int,
    dt: Float[Array, ""] | float,
    dim: int = 2,
    fbar_fraction: Float[Array, ""] | float = 0.9,
) -> Float[Array, "num_points 3 3"]:
    I = jnp.eye(3)
    # 1. Local incremental Jacobian
    F_inc_local = I - Bp * dt
    if dim == 2:
        F_inc_local = F_inc_local.at[:, 2, 2].set(1.0)
    p_J_local = jnp.maximum(jnp.linalg.det(F_inc_local), 1e-6)

    # 2. P2G: Scatter mass-weighted J
    intr_J = p_J_local.at[intr_cache.point_ids].get()
    node_weight = intr_cache.shape_vals * intr_p_mass_stack
    weighted_J = node_weight * intr_J

    node_J_num = jnp.zeros((num_grid_nodes,)).at[intr_cache.node_hashes].add(weighted_J)
    node_mass = jnp.zeros((num_grid_nodes,)).at[intr_cache.node_hashes].add(node_weight)

    # 3. Grid average (prevent 1.0 boundary dilution by setting 0 on empty nodes)
    has_support = node_mass > 1e-6
    node_J_avg = jnp.where(has_support, node_J_num / (node_mass + 1e-12), 0.0)

    # 4. G2P: Gather smoothed J
    p_J_bar = (
        jnp.zeros((num_points,))
        .at[intr_cache.point_ids]
        .add(intr_cache.shape_vals * node_J_avg.at[intr_cache.node_hashes].get())
    )
    # For particles near boundaries where sum(N_I * node_J_avg) < local support, blend safely
    p_J_bar = jnp.where(p_J_bar > 1e-6, p_J_bar, p_J_local)

    # 5. Blend: target J
    p_J_target = fbar_fraction * p_J_bar + (1.0 - fbar_fraction) * p_J_local

    # 6. Compute Multiplier and Rescale Bp
    multiplier = jnp.power(p_J_target / p_J_local, 1.0 / float(dim))

    # Note: Bp = -L (compression positive convention)
    # L_new = multiplier * L + (multiplier - 1)/dt * I
    # => Bp_new = multiplier * Bp - (multiplier - 1)/dt * I
    Bp_rescaled = (
        multiplier[:, None, None] * Bp - ((multiplier - 1.0) / dt)[:, None, None] * I
    )
    if dim == 2:
        Bp_rescaled = Bp_rescaled.at[:, 2, 2].set(0.0)

    return Bp_rescaled


class USLAFLIPState(BaseSolverState):
    """
    State required for the AFLIP/APIC solver.

    Attributes:
        Bp_stack: Affine momentum matrices for each material point.
    """

    Bp_stack: Float[Array, "num_points 3 3"]


class USLAFLIP(USLSolver):
    """
    Update Stress Last (USL) Solver with Affine-FLIP (AFLIP/APIC) transfer.

    Position Correction (Separable S-FLIP) uses beta_p which mixes the FLIP and PIC velocities
    specifically for the position update.

    Dynamic Alpha reduces the FLIP component when particles have low grid support.

    CFL Limiting clamps particle velocities to a fraction of cell_size/dt to ensure stability.

    Attributes:
        alpha: Blending factor between PIC and FLIP updates
            (0.0 = pure PIC, 1.0 = pure FLIP; default 0.99).
        use_dynamic_alpha: Enables dynamic alpha scaling based on particle support (default True).
        cfl_limit: Max fraction of cell_size per step (default 0.5)
        beta_min: Mixes FLIP/PIC based on particle support (minimum), for position update (default 1.0).
        beta_max: Mixes FLIP/PIC based on particle support (maximum), for position update (default 0.5).
        small_mass_cutoff: Prevents updates from grid to particles if masses are too small (default 1e-7).
    """

    # FLIP/PIC blending ratio
    alpha: float = eqx.field(static=True)

    # Position Correction (Separable S-FLIP)
    beta_min: float = eqx.field(static=True, default=0.0)
    beta_max: float = eqx.field(static=True, default=1.0)

    # CFL Condition
    cfl_limit: float = eqx.field(static=True, default=0.5)
    small_mass_cutoff: float = eqx.field(static=True, default=1e-7)

    # Logic operations
    couplings: Tuple[BodyCoupling, ...]
    constitutive_laws: Tuple[ConstitutiveLaw, ...]
    forces: Tuple[Force, ...]
    sdf_logics: Tuple[SDFObjectBase, ...]
    grid_domains: Tuple[GridDomain, ...] = eqx.field(static=True)

    active_p_ids: Tuple[int, ...] = eqx.field(static=True)
    active_g_ids: Tuple[int, ...] = eqx.field(static=True)

    # Use exponential map for deformation gradient update instead of linearized update
    exponential_F: bool = eqx.field(static=True, default=False)

    def create_state(self, mp_state) -> Self:
        """Creates empty state with affine matrices"""
        return USLAFLIPState(Bp_stack=jnp.zeros((mp_state.num_points, 3, 3)))

    def __init__(
        self,
        *,
        grid_domains: Tuple[GridDomain, ...],
        constitutive_laws: Tuple[Optional[ConstitutiveLaw], ...],
        couplings: Tuple[BodyCoupling, ...] = (),
        forces: Tuple[Optional[Force], ...] = (),
        sdf_logics: Optional[Tuple[SDFObjectBase, ...]] = (),
        alpha=0.99,
        beta_min: float = 0.0,
        beta_max: float = 1.0,
        small_mass_cutoff: float = 1.0e-7,
        cfl_limit: float = 0.5,
        exponential_F: bool = False,
    ):
        # FLIP/ PIC
        self.alpha = alpha

        # Seperable prevent positional trap
        self.beta_min = beta_min
        self.beta_max = beta_max

        # Stability
        self.small_mass_cutoff = small_mass_cutoff
        self.cfl_limit = cfl_limit

        # Deformation gradient update
        self.exponential_F = exponential_F

        # logic operations
        self.constitutive_laws = constitutive_laws
        self.couplings = couplings
        self.forces = forces
        self.sdf_logics = sdf_logics

        p_set = sorted(list(set(c.p_idx for c in couplings)))
        g_set = sorted(list(set(c.g_idx for c in couplings)))

        self.active_p_ids = tuple(p_set)
        self.active_g_ids = tuple(g_set)

        self.grid_domains = grid_domains

    def _p2g(self, world, mechanics, sim_cache, dt, time):
        """Particle to Grid Transfer (AFLIP/APIC)."""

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
        grid_domains = self.grid_domains

        solver_states = list(mechanics.solvers)

        for c in self.couplings:
            # Ignore non-MPM couplings
            if c.skip_mpm_logic:
                continue
            mp_state = mp_states[c.p_idx]
            grid_cache = grids[c.g_idx]
            grid_domain = grid_domains[c.g_idx]
            intr_cache = sim_cache.interactions[(c.p_idx, c.g_idx)]
            solver_state = solver_states[c.s_idx]

            # ==============================
            # Gather to interaction space
            # =============================
            # Gather material point data to interaction space
            intr_masses_stack = mp_state.mass_stack.at[intr_cache.point_ids].get()
            intr_velocities_stack = mp_state.velocity_stack.at[
                intr_cache.point_ids
            ].get()
            intr_ext_forces_stack = mp_state.force_stack.at[intr_cache.point_ids].get()
            intr_stress_stack = mp_state.stress_stack.at[intr_cache.point_ids].get()

            intr_volume_ref_stack = mp_state.volume_ref_stack.at[
                intr_cache.point_ids
            ].get()

            # ==============================
            #  MLS shape functions gradients
            # =============================

            # Get kernel inertia tensor inverse
            # for quadratic B-spline kernels
            if c.shape_map.shapefunction == "quadratic":
                Dp_inv = 4.0 / (grid_domain.cell_size**2)
            elif c.shape_map.shapefunction == "cubic":
                Dp_inv = 3.0 / (grid_domain.cell_size**2)

            # Relative distance from particle to nodes in world coordinates
            #
            # We multiply by cell_size
            # intr_cache.rel_dist = (x_p- x_i) / cell size
            # we need (x_i - x_p)
            x_i_m_x_p = -1.0 * intr_cache.rel_dist * grid_domain.cell_size

            grad_shape_vals = intr_cache.shape_vals[:, None] * Dp_inv * x_i_m_x_p
            # grad_shape_vals = intr_cache.shape_grads

            # ==============================
            # APIC velocity split
            # =============================

            # Get Bp affine matrix
            intr_Bp = solver_state.Bp_stack.at[intr_cache.point_ids].get()

            # compression positive sign
            v_affine = jnp.einsum("nij,nj->ni", intr_Bp, x_i_m_x_p)

            total_intr_velocities_stack = (
                intr_velocities_stack - v_affine[:, : grid_domain.dim]
            )

            # ==============================
            #  MPM internal and external forces
            # =============================
            #  Mass contribution
            # m_i = Σ_p m_p N_ip
            weighted_mass_stack = intr_cache.shape_vals * intr_masses_stack

            # Momentum contribution
            # (m v)_i = Σ_p m_p v_p N_ip
            #  affine term is included already
            weighted_moment_stack = weighted_mass_stack[:, None] * (
                total_intr_velocities_stack
            )

            # External forces contributions
            # f_i,ext = Σ_p f_p N_ip
            weighted_ext_force_stack = (
                intr_cache.shape_vals[:, None] * intr_ext_forces_stack
            )
            # Internal forces contribution
            # f_i,int = Σ_p V_p P_p ∇N_ip
            # Kirchhoff stress is used
            # Sign is for compression positive +
            weighted_intern_force_stack = (
                intr_volume_ref_stack[:, None]
                * (intr_stress_stack @ grad_shape_vals[..., None]).squeeze(-1)[
                    :, : grid_cache.dim
                ]
            )

            # Total force contribution
            # f_i = f_i,ext + f_i,int
            total_intr_force = weighted_intern_force_stack + weighted_ext_force_stack

            # ==============================
            #  Scatter to grid
            # =============================
            grid_mass_stack = grid_cache.mass_stack.at[intr_cache.node_hashes].add(
                weighted_mass_stack
            )
            grid_moment_stack = grid_cache.moment_stack.at[intr_cache.node_hashes].add(
                weighted_moment_stack
            )
            grid_force_stack = grid_cache.force_stack.at[intr_cache.node_hashes].add(
                total_intr_force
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

    def _g2p(
        self,
        world,
        mechanics,
        sim_cache,
        dt,
        time,
    ):
        """Grid to Particle Transfer (AFLIP/APIC with Position Correction and Dynamic Alpha)."""

        grids = list(sim_cache.grids)
        mp_states = list(world.material_points)
        solver_states = list(mechanics.solvers)

        for c in self.couplings:
            if c.skip_mpm_logic:
                continue
            grid_cache = grids[c.g_idx]
            grid_domain = self.grid_domains[c.g_idx]
            mp_state = mp_states[c.p_idx]
            intr_cache = sim_cache.interactions[(c.p_idx, c.g_idx)]
            solver_state = solver_states[c.s_idx]

            # ==============================
            # Gather to interaction space
            # =============================

            intr_mass_stack = grid_cache.mass_stack.at[intr_cache.node_hashes].get()
            intr_momement_stack = grid_cache.moment_stack.at[
                intr_cache.node_hashes
            ].get()
            intr_momement_nt_stack = grid_cache.moment_nt_stack.at[
                intr_cache.node_hashes
            ].get()

            # ==============================
            # MLS shape functions gradients
            # =============================

            # Get kernel inertia tensor inverse
            # for quadratic B-spline kernels
            if c.shape_map.shapefunction == "quadratic":
                Dp_inv = 4.0 / (grid_domain.cell_size**2)
            elif c.shape_map.shapefunction == "cubic":
                Dp_inv = 3.0 / (grid_domain.cell_size**2)

            # Relative distance from particle to nodes in world coordinates
            #  (x_i - x_p)
            # We multiply by cell_size
            x_i_m_x_p = -1.0 * intr_cache.rel_dist * grid_domain.cell_size

            # grad_shape_vals = intr_cache.shape_grads
            grad_shape_vals = intr_cache.shape_vals[:, None] * Dp_inv * x_i_m_x_p

            # ==============================
            # MPM get node (safe) velocities
            # =============================
            # Small mass cutoff to prevent instabilities
            safe_masses = jnp.where(
                intr_mass_stack > self.small_mass_cutoff, intr_mass_stack, 1.0
            )[:, None]
            mask = (intr_mass_stack > self.small_mass_cutoff)[:, None]

            # immediately after the P2G transfer
            # particle velocities projected on grid
            intr_vels = jnp.where(mask, intr_momement_stack / safe_masses, 0.0)

            # velocities on grid after integration of forces
            # This is the velocity we want to use for the FLIP update to preserve momentum changes from forces
            intr_vels_nt = jnp.where(mask, intr_momement_nt_stack / safe_masses, 0.0)

            # ==============================
            # MLS affine velocity field
            # =============================
            intr_vels_nt_B_p = intr_vels_nt

            weighted_vels = intr_cache.shape_vals[:, None] * intr_vels
            weighted_vels_nt = intr_cache.shape_vals[:, None] * intr_vels_nt

            # ==============================
            # MLS affine matrix
            # =============================
            padding = (0, 3 - grid_cache.dim)
            intr_vels_nt_B_p_3d = jnp.pad(intr_vels_nt_B_p, ((0, 0), padding))

            # MLS compatible Bp term
            # compression positive
            # L=−∇v
            weighted_Bp_term = -1.0 * jnp.einsum(
                "ij,ik->ijk", intr_vels_nt_B_p_3d, grad_shape_vals
            )

            # ==============================
            # Scatter to particles
            # =============================
            p_vel = (
                jnp.zeros((mp_state.num_points, grid_cache.dim))
                .at[intr_cache.point_ids]
                .add(weighted_vels)
            )

            p_vel_nt = (
                jnp.zeros((mp_state.num_points, grid_cache.dim))
                .at[intr_cache.point_ids]
                .add(weighted_vels_nt)
            )

            # Interpolated affine matrix
            p_Bp = (
                jnp.zeros((mp_state.num_points, 3, 3))
                .at[intr_cache.point_ids]
                .add(weighted_Bp_term)
            )

            if grid_cache.dim == 2:
                p_Bp = p_Bp.at[:, 2, 2].set(0.0)

            # ==============================
            # Material point velocity update with FLIP/PIC blending
            # ==============================

            # velocity fluctuation term for FLIP update
            vel_adj = mp_state.velocity_stack - p_vel

            p_velocity_next = p_vel_nt + self.alpha * vel_adj

            # ==============================
            # Material point velocity CFL clamping
            # ==============================

            # This is a regularization to prevent particles crossing >50% of a cell in one step
            max_speed = self.cfl_limit * grid_domain.cell_size / dt
            speed = jnp.linalg.norm(p_velocity_next, axis=1, keepdims=True)
            clamp_factor = jnp.minimum(1.0, max_speed / (speed + 1e-12))
            p_velocity_next = p_velocity_next * clamp_factor

            # ==============================
            # Material point deformation update
            # ==============================
            # in MLS MPM affine term is taken as velocity gradient () for MLS MPM
            # We use L=-p_Bp, compression positive sign

            # 1. Kinematic increment
            if self.exponential_F:
                F_inc = jax.scipy.linalg.expm(-p_Bp * dt)
            else:
                F_inc = jnp.eye(3) - p_Bp * dt

            if grid_cache.dim == 2:
                F_inc = F_inc.at[:, 2, 2].set(1.0)

            intr_mass_stack = grid_cache.mass_stack.at[intr_cache.node_hashes].get()

            # optionally store deformation gradient
            if mp_state.F_stack is not None:
                F_stack = jnp.einsum("ijk,ikl->ijl", F_inc, mp_state.F_stack)
            else:
                F_stack = None

            # ==============================
            # Material point volume update
            # ==============================

            J_inc = jnp.linalg.det(F_inc)

            p_volume_next = mp_state.volume_stack * J_inc

            p_position_next = mp_state.position_stack + dt * p_vel_nt

            mp_states[c.p_idx] = eqx.tree_at(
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

            solver_states[c.s_idx] = eqx.tree_at(
                lambda s: s.Bp_stack, solver_state, p_Bp
            )

        world = eqx.tree_at(
            lambda w: (w.material_points,),
            world,
            (tuple(mp_states),),
        )

        mechanics = eqx.tree_at(
            lambda w: (w.solvers,),
            mechanics,
            (tuple(solver_states),),
        )
        return world, mechanics, sim_cache
