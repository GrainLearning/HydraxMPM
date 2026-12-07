"""Check a conditional CPT reaction sensitivity after soil settling.

The settled state is held fixed while the Drucker--Prager friction angle is
varied during probe motion. This does not include the parameter's effect on
the settling phase.
"""

from __future__ import annotations

import argparse
import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from CPTRun import validate_initial_state
from CPTSetup import BuiltSimulation, CPTSetup
from ConstitutiveParams import ConstitutiveParams
from SimParams import SimParams, config_fields, config_value, replace_config


def prepare_settled_probe(params: SimParams) -> tuple[BuiltSimulation, object]:
    """Build and settle the reference case, then start prescribed probe motion."""
    built = CPTSetup(params).build()
    validate_initial_state(params, built)

    @eqx.filter_jit
    def settle(solver, state):
        return jax.lax.fori_loop(
            0, params.settle_steps, lambda _, current: solver(current), state
        )

    state = settle(built.solver, built.state)
    state = eqx.tree_at(
        lambda item: (
            item.world.sdfs[built.probe_sdf_index].velocity,
            item.mechanics.forces[built.damping_force_index].alpha,
            item.time,
            item.step,
        ),
        state,
        (
            jnp.array((0.0, -params.penetration_speed, 0.0), dtype=jnp.float32),
            jnp.array(0.0, dtype=jnp.float32),
            jnp.array(0.0),
            jnp.array(0),
        ),
    )
    return built, state


def reaction_function(built: BuiltSimulation, steps: int, average_steps: int):
    """Return mean tip and sleeve axial reactions over the final steps."""
    @eqx.filter_jit
    def mean_reaction(friction_angle_deg, solver, initial_state):
        mu_1 = ConstitutiveParams.compute_dp_friction_coefficient(friction_angle_deg)
        varied_solver = eqx.tree_at(
            lambda item: item.constitutive_laws[0].params.mu_1,
            solver,
            mu_1,
        )

        def advance(state, index):
            next_state = varied_solver(state)
            force = next_state.mechanics.forces[built.probe_force_index]
            reaction = jnp.stack((force.tip_reaction_force[1],
                                  force.sleeve_reaction_force[1]))
            selected = jnp.where(index >= steps - average_steps, reaction, 0.0)
            return next_state, selected

        _, selected_reactions = jax.lax.scan(
            advance, initial_state, jnp.arange(steps)
        )
        return jnp.sum(selected_reactions, axis=0) / average_steps

    return mean_reaction


def run_sensitivity(params: SimParams, steps: int, average_steps: int,
                    fd_step_deg: float) -> dict:
    """Compare automatic and finite-difference sensitivities from one settled state."""
    if params.model != "drucker_prager":
        raise ValueError("sensitivity requires the drucker_prager model")
    if not 0 < average_steps <= steps <= params.penetration_steps:
        raise ValueError("require 0 < average_steps <= steps <= penetration_steps")
    if not np.isfinite(fd_step_deg) or fd_step_deg <= 0:
        raise ValueError("fd_step_deg must be finite and positive")
    if not 0 < params.material.friction_angle_deg - fd_step_deg:
        raise ValueError("the lower perturbed friction angle must be positive")

    built, state = prepare_settled_probe(params)
    measure = reaction_function(built, steps, average_steps)
    angle = jnp.asarray(params.material.friction_angle_deg, dtype=jnp.float32)
    observable = lambda value: measure(value, built.solver, state)
    reaction, ad_derivative = jax.jvp(observable, (angle,), (jnp.ones_like(angle),))
    step = jnp.asarray(fd_step_deg, dtype=angle.dtype)
    fd_derivative = (observable(angle + step) - observable(angle - step)) / (2 * step)

    values = np.asarray((reaction, ad_derivative, fd_derivative), dtype=float)
    if not np.all(np.isfinite(values)):
        raise FloatingPointError("reaction or sensitivity is non-finite")
    return {
        "model": params.model,
        "friction_angle_deg": params.material.friction_angle_deg,
        "particles": built.initial_particle_count,
        "settle_steps": params.settle_steps,
        "probe_steps": steps,
        "average_steps": average_steps,
        "probe_displacement_m": steps * params.dt * params.penetration_speed,
        "tip": {
            "mean_reaction_N": float(reaction[0]),
            "ad_dreaction_dangle_N_per_deg": float(ad_derivative[0]),
            "fd_dreaction_dangle_N_per_deg": float(fd_derivative[0]),
        },
        "sleeve": {
            "mean_reaction_N": float(reaction[1]),
            "ad_dreaction_dangle_N_per_deg": float(ad_derivative[1]),
            "fd_dreaction_dangle_N_per_deg": float(fd_derivative[1]),
        },
        "fd_step_deg": fd_step_deg,
        "gradient_scope": "probe motion from a fixed settled reference state",
    }


def main():
    defaults = SimParams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=6000,
                        help="probe-motion steps, including the initial approach")
    parser.add_argument("--average-steps", type=int, default=1000,
                        help="final steps used for mean reaction")
    parser.add_argument("--fd-step-deg", type=float, default=0.1,
                        help="central finite-difference perturbation in degrees")
    for item in config_fields(defaults):
        if item.name in ("model", "write_vtk"):
            continue
        option = "--" + item.name.replace("_", "-")
        value = config_value(defaults, item.name)
        parser.add_argument(option, type=type(value), default=value)
    args = parser.parse_args()
    params = replace_config(defaults, **{
        item.name: getattr(args, item.name)
        for item in config_fields(defaults)
        if item.name not in ("model", "write_vtk")
    })
    try:
        result = run_sensitivity(params, args.steps, args.average_steps, args.fd_step_deg)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
