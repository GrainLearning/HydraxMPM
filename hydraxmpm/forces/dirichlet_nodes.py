# Copyright (c) 2024, Retiefasuarus
# SPDX-License-Identifier: BSD-3-Clause
#
# Part of HydraxMPM: https://github.com/GrainLearning/HydraxMPM

"""Dirichlet velocity constraints on background-grid nodes."""

from __future__ import annotations

from typing import Literal, Optional

import equinox as eqx
import jax.numpy as jnp

from .force import BaseForceState, Force


class DirichletNodesState(BaseForceState):
    """Wall reaction and the P2G momentum and nodal mass used to impose it."""

    reaction_force: jnp.ndarray
    reaction_impulse: jnp.ndarray
    reaction_momentum_force: jnp.ndarray
    reaction_momentum_impulse: jnp.ndarray
    reaction_grid_force: jnp.ndarray
    reaction_grid_force_impulse: jnp.ndarray
    constrained_mass: jnp.ndarray
    constrained_mass_time_integral: jnp.ndarray


class DirichletNodes(Force):
    """Prescribe velocity components on selected grid nodes."""

    axis: int = eqx.field(static=True)
    location: float = eqx.field(static=True)
    components: tuple[bool, ...] = eqx.field(static=True)
    velocity: tuple[float, ...] = eqx.field(static=True)
    g_idx_list: tuple[int, ...] = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    selector: str = eqx.field(static=True)
    f_idx: int | None = eqx.field(static=True)

    def __init__(
        self,
        *,
        axis: int,
        location: float,
        components: tuple[bool, ...],
        velocity: Optional[tuple[float, ...]] = None,
        g_idx_list: Optional[list[int]] = None,
        tolerance: float = 1.0e-7,
        selector: Literal["equal", "less_equal", "greater_equal"] = "equal",
        f_idx: int | None = None,
    ):
        if not components or not any(components):
            raise ValueError(
                "components must constrain at least one velocity component"
            )
        if axis < 0 or axis >= len(components):
            raise ValueError("axis must identify a valid spatial dimension")
        if velocity is None:
            velocity = (0.0,) * len(components)
        if len(velocity) != len(components):
            raise ValueError("velocity and components must have the same dimension")
        if tolerance < 0.0:
            raise ValueError("tolerance must be non-negative")
        if selector not in ("equal", "less_equal", "greater_equal"):
            raise ValueError(
                "selector must be 'equal', 'less_equal', or 'greater_equal'"
            )

        self.axis = int(axis)
        self.location = float(location)
        self.components = tuple(bool(component) for component in components)
        self.velocity = tuple(float(value) for value in velocity)
        self.g_idx_list = tuple([0] if g_idx_list is None else g_idx_list)
        self.tolerance = float(tolerance)
        self.selector = selector
        self.f_idx = f_idx

    def create_state(self) -> DirichletNodesState:
        zeros = jnp.zeros_like(jnp.asarray(self.velocity))
        return DirichletNodesState(
            reaction_force=zeros,
            reaction_impulse=zeros,
            reaction_momentum_force=zeros,
            reaction_momentum_impulse=zeros,
            reaction_grid_force=zeros,
            reaction_grid_force_impulse=zeros,
            constrained_mass=zeros,
            constrained_mass_time_integral=zeros,
        )

    def _constraint_mask(self, grid_domain):
        coordinates = grid_domain.position_stack[:, self.axis]
        if self.selector == "less_equal":
            return coordinates <= self.location + self.tolerance
        if self.selector == "greater_equal":
            return coordinates >= self.location - self.tolerance
        return jnp.abs(coordinates - self.location) <= self.tolerance

    def _prescribe_momentum(self, momentum, mass, node_mask):
        component_mask = jnp.asarray(self.components, dtype=bool)
        constrained = node_mask[:, None] & component_mask[None, :]
        prescribed = (
            mass[:, None] * jnp.asarray(self.velocity, dtype=momentum.dtype)[None, :]
        )
        return jnp.where(constrained, prescribed, momentum)

    def apply_grid_forces(
        self, world, mechanics, sim_cache, sdf_logics, couplings, grid_domains, dt, time
    ):
        grids = list(sim_cache.grids)
        total_reaction = jnp.zeros_like(grids[self.g_idx_list[0]].moment_stack[0])
        momentum_reaction = jnp.zeros_like(total_reaction)
        grid_force_reaction = jnp.zeros_like(total_reaction)
        constrained_mass = jnp.zeros_like(total_reaction)

        for g_idx in self.g_idx_list:
            grid = grids[g_idx]
            node_mask = self._constraint_mask(grid_domains[g_idx])
            component_mask = jnp.asarray(self.components, dtype=bool)
            constrained = node_mask[:, None] & component_mask[None, :]
            prescribed = (
                grid.mass_stack[:, None]
                * jnp.asarray(
                    self.velocity,
                    dtype=grid.moment_stack.dtype,
                )[None, :]
            )
            unconstrained_next = grid.moment_stack + grid.force_stack * dt
            node_reaction = jnp.where(
                constrained,
                (prescribed - unconstrained_next) / dt,
                0.0,
            )
            total_reaction = total_reaction + jnp.sum(node_reaction, axis=0)
            momentum_reaction = momentum_reaction + jnp.sum(
                jnp.where(constrained, (prescribed - grid.moment_stack) / dt, 0.0),
                axis=0,
            )
            grid_force_reaction = grid_force_reaction - jnp.sum(
                jnp.where(constrained, grid.force_stack, 0.0), axis=0
            )
            constrained_mass = constrained_mass + jnp.sum(
                jnp.where(constrained, grid.mass_stack[:, None], 0.0),
                axis=0,
            )
            force = jnp.where(constrained, 0.0, grid.force_stack)
            grids[g_idx] = eqx.tree_at(
                lambda item: item.force_stack,
                grid,
                force,
            )

        if self.f_idx is not None:
            force_states = list(mechanics.forces)
            force_state = force_states[self.f_idx]
            force_states[self.f_idx] = eqx.tree_at(
                lambda item: (
                    item.reaction_force,
                    item.reaction_impulse,
                    item.reaction_momentum_force,
                    item.reaction_momentum_impulse,
                    item.reaction_grid_force,
                    item.reaction_grid_force_impulse,
                    item.constrained_mass,
                    item.constrained_mass_time_integral,
                ),
                force_state,
                (
                    total_reaction,
                    force_state.reaction_impulse + total_reaction * dt,
                    momentum_reaction,
                    force_state.reaction_momentum_impulse + momentum_reaction * dt,
                    grid_force_reaction,
                    force_state.reaction_grid_force_impulse + grid_force_reaction * dt,
                    constrained_mass,
                    force_state.constrained_mass_time_integral + constrained_mass * dt,
                ),
            )
            mechanics = eqx.tree_at(
                lambda item: item.forces,
                mechanics,
                tuple(force_states),
            )

        sim_cache = eqx.tree_at(
            lambda item: item.grids,
            sim_cache,
            tuple(grids),
        )
        return world, mechanics, sim_cache

    def apply_grid_moments(
        self, world, mechanics, sim_cache, sdf_logics, couplings, grid_domains, dt, time
    ):
        grids = list(sim_cache.grids)

        for g_idx in self.g_idx_list:
            grid = grids[g_idx]
            node_mask = self._constraint_mask(grid_domains[g_idx])
            momentum = self._prescribe_momentum(
                grid.moment_nt_stack, grid.mass_stack, node_mask
            )
            grids[g_idx] = eqx.tree_at(
                lambda item: item.moment_nt_stack,
                grid,
                momentum,
            )

        sim_cache = eqx.tree_at(
            lambda item: item.grids,
            sim_cache,
            tuple(grids),
        )
        return world, mechanics, sim_cache
