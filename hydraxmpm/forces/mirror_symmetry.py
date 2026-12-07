# Copyright (c) 2024, Retiefasuarus
# SPDX-License-Identifier: BSD-3-Clause
#
# Part of HydraxMPM: https://github.com/GrainLearning/HydraxMPM

from __future__ import annotations

from typing import Literal, Optional

import equinox as eqx
import jax.numpy as jnp

from .force import Force


class MirrorSymmetry(Force):
    """Reflective symmetry planes ``x[axis] = location`` (domain on the + side)."""

    axes: tuple[int, ...] = eqx.field(static=True)
    locations: tuple[float, ...] = eqx.field(static=True)
    stage: str = eqx.field(static=True)
    g_idx_list: tuple[int, ...] = eqx.field(static=True)
    p_idx_list: tuple[int, ...] = eqx.field(static=True)
    ghost_rows: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        axes: tuple[int, ...],
        locations: tuple[float, ...],
        stage: Literal["fold", "fill"],
        g_idx_list: Optional[list[int]] = None,
        p_idx_list: Optional[list[int]] = None,
        ghost_rows: int = 2,
    ):
        if len(axes) != len(locations) or not axes:
            raise ValueError("axes and locations must be non-empty and equal length")
        if len(set(axes)) != len(axes):
            raise ValueError("each axis may carry at most one symmetry plane")
        if stage not in ("fold", "fill"):
            raise ValueError("stage must be 'fold' or 'fill'")
        if ghost_rows < 1:
            raise ValueError("ghost_rows must be positive")
        self.axes = tuple(int(a) for a in axes)
        self.locations = tuple(float(x) for x in locations)
        self.stage = stage
        self.g_idx_list = tuple([0] if g_idx_list is None else g_idx_list)
        self.p_idx_list = tuple([0] if p_idx_list is None else p_idx_list)
        self.ghost_rows = int(ghost_rows)

    def create_state(self):
        return None

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _plane_index(self, grid_domain, axis, location):
        if grid_domain.periodic_axes[axis]:
            raise ValueError("mirror symmetry cannot be used on a periodic axis")
        offset = (location - grid_domain.origin[axis]) / grid_domain.cell_size
        i0 = int(round(offset))
        if abs(offset - i0) > 1.0e-6:
            raise ValueError("symmetry plane must coincide with a grid node row")
        if i0 < self.ghost_rows or i0 + self.ghost_rows >= grid_domain.grid_size[axis]:
            raise ValueError("grid padding is too small for the symmetry ghost rows")
        return i0

    @staticmethod
    def _rows(array, grid_domain, axis):
        """Reshape a flat nodal stack so that ``axis`` is the leading axis."""
        shaped = array.reshape(tuple(grid_domain.grid_size) + array.shape[1:])
        return jnp.moveaxis(shaped, axis, 0)

    @staticmethod
    def _flat(rows, grid_domain, axis, trailing):
        shaped = jnp.moveaxis(rows, 0, axis)
        return shaped.reshape((grid_domain.num_cells,) + trailing)

    @staticmethod
    def _reflect(rows_vec, axis):
        return rows_vec.at[..., axis].multiply(-1.0)

    def _fold_axis(self, grid, grid_domain, axis, location):
        i0 = self._plane_index(grid_domain, axis, location)
        mass = self._rows(grid.mass_stack, grid_domain, axis)
        moment = self._rows(grid.moment_stack, grid_domain, axis)
        force = self._rows(grid.force_stack, grid_domain, axis)
        for k in range(1, self.ghost_rows + 1):
            mass = mass.at[i0 + k].add(mass[i0 - k])
            moment = moment.at[i0 + k].add(self._reflect(moment[i0 - k], axis))
            force = force.at[i0 + k].add(self._reflect(force[i0 - k], axis))
        ghosts = slice(i0 - self.ghost_rows, i0)
        mass = mass.at[ghosts].set(0.0)
        moment = moment.at[ghosts].set(0.0)
        force = force.at[ghosts].set(0.0)
        moment = moment.at[i0, ..., axis].set(0.0)
        force = force.at[i0, ..., axis].set(0.0)
        dim = grid.moment_stack.shape[1:]
        return eqx.tree_at(
            lambda g: (g.mass_stack, g.moment_stack, g.force_stack),
            grid,
            (
                self._flat(mass, grid_domain, axis, ()),
                self._flat(moment, grid_domain, axis, dim),
                self._flat(force, grid_domain, axis, dim),
            ),
        )

    def _fill_axis(self, grid, grid_domain, axis, location):
        i0 = self._plane_index(grid_domain, axis, location)
        mass = self._rows(grid.mass_stack, grid_domain, axis)
        moment = self._rows(grid.moment_stack, grid_domain, axis)
        moment_nt = self._rows(grid.moment_nt_stack, grid_domain, axis)
        moment = moment.at[i0, ..., axis].set(0.0)
        moment_nt = moment_nt.at[i0, ..., axis].set(0.0)
        for k in range(1, self.ghost_rows + 1):
            mass = mass.at[i0 - k].set(mass[i0 + k])
            moment = moment.at[i0 - k].set(self._reflect(moment[i0 + k], axis))
            moment_nt = moment_nt.at[i0 - k].set(self._reflect(moment_nt[i0 + k], axis))
        dim = grid.moment_stack.shape[1:]
        return eqx.tree_at(
            lambda g: (g.mass_stack, g.moment_stack, g.moment_nt_stack),
            grid,
            (
                self._flat(mass, grid_domain, axis, ()),
                self._flat(moment, grid_domain, axis, dim),
                self._flat(moment_nt, grid_domain, axis, dim),
            ),
        )

    def _map_grids(self, sim_cache, grid_domains, function):
        grids = list(sim_cache.grids)
        for g_idx in self.g_idx_list:
            grid = grids[g_idx]
            # Sequential axes handle edge/corner ghosts: the second fold moves
            # corner contributions already folded by the first, and the second
            # fill copies rows whose first-axis ghosts are already filled.
            for axis, location in zip(self.axes, self.locations):
                grid = function(grid, grid_domains[g_idx], axis, location)
            grids[g_idx] = grid
        return eqx.tree_at(lambda s: s.grids, sim_cache, tuple(grids))

    def apply_grid_forces(
        self, world, mechanics, sim_cache, sdf_logics, couplings, grid_domains, dt, time
    ):
        if self.stage == "fold":
            sim_cache = self._map_grids(sim_cache, grid_domains, self._fold_axis)
        return world, mechanics, sim_cache

    def apply_grid_moments(
        self, world, mechanics, sim_cache, sdf_logics, couplings, grid_domains, dt, time
    ):
        if self.stage == "fill":
            sim_cache = self._map_grids(sim_cache, grid_domains, self._fill_axis)
        return world, mechanics, sim_cache

    def apply_particle_constraints(
        self, world, mechanics, sim_cache, sdf_logics, couplings, grid_domains, dt, time
    ):
        if self.stage != "fill":
            return world, mechanics, sim_cache
        mp_states = list(world.material_points)
        for p_idx in self.p_idx_list:
            mp = mp_states[p_idx]
            position = mp.position_stack
            velocity = mp.velocity_stack
            for axis, location in zip(self.axes, self.locations):
                crossed = position[:, axis] < location
                position = position.at[:, axis].set(
                    jnp.where(
                        crossed, 2.0 * location - position[:, axis], position[:, axis]
                    )
                )
                velocity = velocity.at[:, axis].set(
                    jnp.where(crossed, -velocity[:, axis], velocity[:, axis])
                )
            mp_states[p_idx] = eqx.tree_at(
                lambda s: (s.position_stack, s.velocity_stack), mp, (position, velocity)
            )
        world = eqx.tree_at(lambda w: w.material_points, world, tuple(mp_states))
        return world, mechanics, sim_cache
