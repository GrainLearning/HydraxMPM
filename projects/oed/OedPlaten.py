"""Planar SDF contact with a recorded grid momentum reaction."""

import equinox as eqx
import jax.numpy as jnp

import hydraxmpm as hdx
from hydraxmpm.forces.force import BaseForceState


class PlatenContactState(BaseForceState):
    reaction_force: jnp.ndarray
    reaction_impulse: jnp.ndarray


class PlatenCollider(hdx.SDFCollider):
    force_index: int = eqx.field(static=True)

    def __init__(self, *, sdf_idx: int, gap: float, force_index: int):
        super().__init__(sdf_idx=sdf_idx, gap=gap, friction=0.)
        self.force_index = force_index

    def create_state(self):
        zero = jnp.zeros(3, dtype=jnp.float64)
        return PlatenContactState(reaction_force=zero, reaction_impulse=zero)

    def apply_grid_moments(self, world, mechanics, sim_cache, sdf_logics,
                           couplings, grid_domains, dt, time):
        before = tuple(sim_cache.grids[index].moment_nt_stack for index in self.g_idx_list)
        world, mechanics, sim_cache = super().apply_grid_moments(
            world, mechanics, sim_cache, sdf_logics, couplings, grid_domains, dt, time
        )
        # Momentum added to the grid by contact has the opposite sign to the
        # reaction on the SDF platen.
        grid_impulse = sum(
            (jnp.sum(sim_cache.grids[index].moment_nt_stack - previous, axis=0)
             for index, previous in zip(self.g_idx_list, before)),
            jnp.zeros(3, dtype=jnp.float64),
        )
        force_states = list(mechanics.forces)
        old = force_states[self.force_index]
        force_states[self.force_index] = eqx.tree_at(
            lambda item: (item.reaction_force, item.reaction_impulse),
            old, (-grid_impulse / dt, old.reaction_impulse - grid_impulse),
        )
        mechanics = eqx.tree_at(lambda item: item.forces, mechanics, tuple(force_states))
        return world, mechanics, sim_cache
