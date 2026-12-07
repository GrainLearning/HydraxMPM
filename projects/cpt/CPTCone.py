"""Signed-distance tip and sleeve, with separate contact reactions."""

import equinox as eqx
import jax
import jax.numpy as jnp

import hydraxmpm as hdx
from hydraxmpm.forces.force import BaseForceState
from hydraxmpm.utils.math_helpers import safe_norm


class ConeSDF(hdx.SDFObjectBase):
    """Axis-aligned, finite 60-degree tip and cylindrical sleeve; state centre is the tip."""

    radius: float
    cone_height: float
    shaft_length: float

    def __init__(self, radius: float, shaft_length: float):
        self.radius = radius
        self.cone_height = radius / jnp.tan(jnp.pi / 6.0)
        self.shaft_length = shaft_length

    def signed_distance_local(self, state, pos_local):
        del state
        r = safe_norm(pos_local[jnp.array([0, 2])])
        # Positive axial coordinate runs upward from the cone tip.
        y = pos_local[1]
        shoulder = self.cone_height
        top = shoulder + self.shaft_length

        def segment_distance(r0, y0, r1, y1):
            dr, dy = r1 - r0, y1 - y0
            t = jnp.clip(((r - r0) * dr + (y - y0) * dy) /
                         (dr * dr + dy * dy), 0.0, 1.0)
            return safe_norm(jnp.array((r - (r0 + t * dr), y - (y0 + t * dy))))

        distance = jnp.minimum(
            segment_distance(0.0, 0.0, self.radius, shoulder),
            jnp.minimum(
                segment_distance(self.radius, shoulder, self.radius, top),
                segment_distance(0.0, top, self.radius, top),
            ),
        )
        inside = (y >= 0.0) & (y <= top) & (
            r <= jnp.minimum(self.radius, y * self.radius / shoulder)
        )
        return jnp.where(inside, -distance, distance)

    def tip_surface_is_nearest(self, state, positions):
        """Assign grid nodes to the conical tip or sleeve region (including its top)."""
        local = jax.vmap(self.transform_to_local, in_axes=(None, 0))(state, positions)
        r = jnp.sqrt(local[:, 0] ** 2 + local[:, 2] ** 2)
        y = local[:, 1]

        def distance_squared(r0, y0, r1, y1):
            dr, dy = r1 - r0, y1 - y0
            t = jnp.clip(((r - r0) * dr + (y - y0) * dy) /
                         (dr * dr + dy * dy), 0.0, 1.0)
            return (r - r0 - t * dr) ** 2 + (y - y0 - t * dy) ** 2

        tip = distance_squared(0.0, 0.0, self.radius, self.cone_height)
        sleeve = distance_squared(self.radius, self.cone_height,
                                 self.radius, self.cone_height + self.shaft_length)
        top = distance_squared(0.0, self.cone_height + self.shaft_length,
                               self.radius, self.cone_height + self.shaft_length)
        return tip <= jnp.minimum(sleeve, top)


class ConeContactState(BaseForceState):
    reaction_force: jnp.ndarray
    tip_reaction_force: jnp.ndarray
    sleeve_reaction_force: jnp.ndarray
    reaction_impulse: jnp.ndarray


class ConeCollider(hdx.SDFCollider):
    """Record the opposite of the grid impulse applied by probe contact."""

    force_index: int = eqx.field(static=True)
    reaction_scale: float = eqx.field(static=True)

    def __init__(self, *, sdf_idx: int, gap: float, friction: float,
                 force_index: int, reaction_scale: float = 1.0):
        super().__init__(sdf_idx=sdf_idx, gap=gap, friction=friction)
        self.force_index = force_index
        self.reaction_scale = float(reaction_scale)

    @property
    def _scale(self):
        """Full-domain scaling of reduced-domain impulses.

        With quarter symmetry (scale 4) only the axial component is recovered;
        lateral components vanish in the full domain by symmetry.
        """
        if self.reaction_scale == 1.0:
            return jnp.ones(3, dtype=jnp.float32)
        return jnp.array((0.0, self.reaction_scale, 0.0), dtype=jnp.float32)

    def create_state(self):
        zero = jnp.zeros(3, dtype=jnp.float32)
        return ConeContactState(reaction_force=zero, tip_reaction_force=zero,
                                sleeve_reaction_force=zero, reaction_impulse=zero)

    def apply_grid_moments(self, world, mechanics, sim_cache, sdf_logics,
                           couplings, grid_domains, dt, time):
        before = tuple(sim_cache.grids[i].moment_nt_stack for i in self.g_idx_list)
        world, mechanics, sim_cache = super().apply_grid_moments(
            world, mechanics, sim_cache, sdf_logics, couplings, grid_domains, dt, time
        )
        sdf_logic = sdf_logics[self.sdf_idx]
        sdf_state = world.sdfs[self.sdf_idx]
        impulse = jnp.zeros(3, dtype=jnp.float32)
        tip_impulse = jnp.zeros(3, dtype=jnp.float32)
        for i, old in zip(self.g_idx_list, before):
            change = sim_cache.grids[i].moment_nt_stack - old
            is_tip = sdf_logic.tip_surface_is_nearest(
                sdf_state, grid_domains[i].position_stack
            )
            impulse = impulse + jnp.sum(change, axis=0)
            tip_impulse = tip_impulse + jnp.sum(
                jnp.where(is_tip[:, None], change, 0.0), axis=0
            )
        impulse = impulse * self._scale
        tip_impulse = tip_impulse * self._scale
        total_force = -impulse / dt
        tip_force = -tip_impulse / dt
        forces = list(mechanics.forces)
        previous = forces[self.force_index]
        forces[self.force_index] = eqx.tree_at(lambda s: (
            s.reaction_force, s.tip_reaction_force, s.sleeve_reaction_force,
            s.reaction_impulse,
        ), previous, (
            total_force, tip_force, total_force - tip_force,
            previous.reaction_impulse - impulse,
        ))
        mechanics = eqx.tree_at(lambda m: m.forces, mechanics, tuple(forces))
        return world, mechanics, sim_cache
