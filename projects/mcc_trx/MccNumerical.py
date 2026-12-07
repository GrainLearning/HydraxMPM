"""Reusable setup for the Modified Cam Clay triaxial element test."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from MccSetup import MccSetup
from SimParams import SimParams


class TriaxialResult(NamedTuple):
    """Histories returned by :func:`run_triaxial_test`."""

    axial_strain: jax.Array
    radial_strain: jax.Array
    pressure: jax.Array
    q: jax.Array
    volumetric_strain: jax.Array
    specific_volume: jax.Array
    preconsolidation_pressure: jax.Array
    stress_strain_tangent: jax.Array
    mp_trajectory: Any
    law_trajectory: Any


def local_stress_response(
    law,
    increment,
    law_state_previous,
    stress_previous,
    density,
    density_ref,
    *,
    dt: float,
):
    """Return ``(p, q)`` after one local MCC update."""

    axial_increment, radial_increment = increment
    F_inc = jnp.diag(
        jnp.exp(-jnp.array([radial_increment, radial_increment, axial_increment]))
    )
    stress_next, _ = law._update_stress(
        F_inc,
        stress_previous,
        density,
        density_ref,
        law_state_previous,
        dt,
    )
    J_prev = density_ref / jnp.maximum(density, 1e-9)
    J_next = J_prev * jnp.linalg.det(F_inc)
    stress_next = stress_next / jnp.maximum(J_next, 1e-9)
    pressure = jnp.trace(stress_next) / 3.0
    deviatoric_stress = stress_next - pressure * jnp.eye(3)
    q = jnp.sqrt(1.5 * jnp.sum(deviatoric_stress * deviatoric_stress))
    return jnp.array([pressure, q])


def evaluate_ad_tangents(
    law,
    mp_trajectory,
    law_trajectory,
    axial_strain,
    radial_strain,
    *,
    dt: float,
    probe_scale: float,
) -> jax.Array:
    """Evaluate the AD stress--strain tangent at every saved state."""

    axial_increment = jnp.diff(axial_strain, prepend=axial_strain[0])
    radial_increment = jnp.diff(radial_strain, prepend=radial_strain[0])
    next_step = jnp.minimum(jnp.arange(axial_strain.size) + 1, axial_strain.size - 1)
    continuation_increment = (
        jnp.column_stack((axial_increment[next_step], radial_increment[next_step]))
        * probe_scale
    )

    tangent = jax.jacfwd(
        lambda increment, law_state, stress, density, density_ref: (
            local_stress_response(
                law,
                increment,
                law_state,
                stress,
                density,
                density_ref,
                dt=dt,
            )
        ),
        argnums=0,
    )
    return jax.jit(jax.vmap(tangent))(
        continuation_increment,
        law_trajectory,
        mp_trajectory.stress_stack,
        mp_trajectory.density_stack,
        mp_trajectory.density_ref_stack,
    )


def run_triaxial_test(params: SimParams) -> TriaxialResult:
    """Run one HydraxMPM MCC triaxial element test.

    The returned trajectories include the initial state at index zero. Stress is
    in Pa and strain is compression-positive.
    """

    built = MccSetup(params, params.mode).build()
    law, mp_state, law_state = built.law, built.mp_state, built.law_state
    mp_trajectory, law_trajectory = jax.jit(built.test.run)(
        mp_init=mp_state, law_init=law_state,
    )

    mp_trajectory = jax.tree.map(
        lambda initial, history: jnp.concatenate([initial, history], axis=0),
        mp_state,
        mp_trajectory,
    )
    law_trajectory = jax.tree.map(
        lambda initial, history: jnp.concatenate([initial, history], axis=0),
        law_state,
        law_trajectory,
    )

    strain = mp_trajectory.eps_stack
    axial_strain = strain[:, 2, 2]
    radial_strain = strain[:, 0, 0]
    J = mp_trajectory.volume_stack / mp_trajectory.volume_ref_stack
    stress = mp_trajectory.stress_stack / J[:, None, None]
    pressure = jnp.trace(stress, axis1=-2, axis2=-1) / 3.0
    deviatoric_stress = stress - pressure[:, None, None] * jnp.eye(3)
    q = jnp.sqrt(
        1.5 * jnp.sum(deviatoric_stress * deviatoric_stress, axis=(-2, -1))
    )
    stress_strain_tangent = evaluate_ad_tangents(
        law,
        mp_trajectory,
        law_trajectory,
        axial_strain,
        radial_strain,
        dt=params.dt,
        probe_scale=params.sensitivity_probe_scale,
    )
    return TriaxialResult(
        axial_strain=axial_strain,
        radial_strain=radial_strain,
        pressure=pressure,
        q=q,
        volumetric_strain=mp_trajectory.eps_v_stack,
        specific_volume=law.specific_volume_from_density(
            mp_trajectory.density_stack
        ),
        preconsolidation_pressure=law_trajectory.p_c_stack,
        stress_strain_tangent=stress_strain_tangent,
        mp_trajectory=mp_trajectory,
        law_trajectory=law_trajectory,
    )

