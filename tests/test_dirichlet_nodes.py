import equinox as eqx
import jax.numpy as jnp
import numpy as np

from hydraxmpm.common.simstate import MechanicsState, SimCache, WorldState
from hydraxmpm.forces.dirichlet_nodes import DirichletNodes
from hydraxmpm.grid.grid import GridArrays, GridDomain


def _make_cache(domain, dt=0.1):
    grid = GridArrays.new(domain)
    mass = jnp.arange(1, domain.num_cells + 1, dtype=jnp.float32)
    momentum = jnp.ones((domain.num_cells, domain.dim), dtype=jnp.float32) * 3.0
    force = jnp.ones_like(momentum) * 5.0
    grid = eqx.tree_at(
        lambda item: (
            item.mass_stack,
            item.moment_stack,
            item.moment_nt_stack,
            item.force_stack,
        ),
        grid,
        (mass, momentum, momentum + force * dt, force),
    )
    return SimCache(grids=[grid], interactions={}, node_geoms={}, mp_geoms={})


def test_fixed_bottom_nodes_preserve_old_state_and_constrain_new_momentum():
    domain = GridDomain.create(
        origin=(0.0, 0.0),
        end=(1.0, 1.0),
        cell_size=0.5,
        padding=0,
    )
    constraint = DirichletNodes(
        axis=1,
        location=0.0,
        components=(True, True),
    )
    world = WorldState()
    mechanics = MechanicsState()
    cache = _make_cache(domain)

    _, _, cache = constraint.apply_grid_forces(
        world, mechanics, cache, (), (), (domain,), 0.1, 0.0
    )
    bottom = np.asarray(domain.position_stack[:, 1] == 0.0)
    np.testing.assert_allclose(np.asarray(cache.grids[0].force_stack)[bottom], 5.0)
    np.testing.assert_allclose(np.asarray(cache.grids[0].moment_stack)[bottom], 3.0)
    np.testing.assert_allclose(
        np.asarray(cache.grids[0].moment_nt_stack)[bottom], 3.5
    )

    _, _, cache = constraint.apply_grid_moments(
        world, mechanics, cache, (), (), (domain,), 0.1, 0.0
    )
    np.testing.assert_allclose(
        np.asarray(cache.grids[0].moment_nt_stack)[bottom], 0.0
    )
    np.testing.assert_allclose(np.asarray(cache.grids[0].moment_stack)[bottom], 3.0)


def test_component_mask_preserves_unconstrained_component():
    domain = GridDomain.create(
        origin=(0.0, 0.0),
        end=(1.0, 1.0),
        cell_size=0.5,
        padding=0,
    )
    constraint = DirichletNodes(
        axis=1,
        location=0.0,
        components=(False, True),
    )
    cache = _make_cache(domain)

    _, _, cache = constraint.apply_grid_moments(
        WorldState(), MechanicsState(), cache, (), (), (domain,), 0.1, 0.0
    )
    bottom = np.asarray(domain.position_stack[:, 1] == 0.0)
    result = np.asarray(cache.grids[0].moment_nt_stack)[bottom]
    np.testing.assert_allclose(result[:, 0], 3.5)
    np.testing.assert_allclose(result[:, 1], 0.0)


def test_fixed_nodes_accumulate_constraint_reaction_impulse():
    domain = GridDomain.create(
        origin=(0.0, 0.0),
        end=(1.0, 1.0),
        cell_size=0.5,
        padding=0,
    )
    constraint = DirichletNodes(
        axis=1,
        location=0.0,
        components=(True, True),
        f_idx=0,
    )
    mechanics = MechanicsState(forces=(constraint.create_state(),))

    cache = _make_cache(domain)
    old_momentum = np.asarray(cache.grids[0].moment_stack)
    force = np.asarray(cache.grids[0].force_stack)

    _, mechanics, cache = constraint.apply_grid_moments(
        WorldState(), mechanics, cache, (), (), (domain,), 0.1, 0.0
    )

    bottom_count = int(np.sum(np.asarray(domain.position_stack[:, 1] == 0.0)))
    expected_force = np.full(2, -35.0 * bottom_count)
    np.testing.assert_allclose(
        np.asarray(mechanics.forces[0].reaction_force),
        expected_force,
    )
    np.testing.assert_allclose(
        np.asarray(mechanics.forces[0].reaction_impulse),
        0.1 * expected_force,
    )

    # The constrained grid momentum change contains both the applied-force
    # impulse and the equal reaction impulse recorded by the boundary.
    new_momentum = np.asarray(cache.grids[0].moment_nt_stack)
    reaction_impulse = np.asarray(mechanics.forces[0].reaction_impulse)
    np.testing.assert_allclose(
        np.sum(new_momentum - old_momentum, axis=0),
        np.sum(force * 0.1, axis=0) + reaction_impulse,
    )
