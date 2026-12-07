"""Infer MCC kappa, lambda and M from synthetic CPT reactions.

Each trial initializes its own hardening state, settles, and penetrates to the
start depth. That state is detached for differentiation: the Jacobian covers
only the selected penetration window, while the forward value includes the
trial-specific history before it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from CPTRun import validate_initial_state
from CPTSetup import CPTSetup
from SimParams import SimParams, config_fields, config_value, replace_config


def physical(z, reference):
    """Use log ratios to ensure 0 < kappa < lambda and M > 0."""
    kappa = reference[0] * jnp.exp(z[0])
    delta = (reference[1] - reference[0]) * jnp.exp(z[1])
    m = reference[2] * jnp.exp(z[2])
    return kappa, kappa + delta, m


def observation_window(params, start_depth, end_depth, average_steps):
    """Return warmup length and four averaging windows in the AD interval."""
    if not np.isfinite(start_depth) or not np.isfinite(end_depth):
        raise ValueError("depth bounds must be finite")
    if not 0 <= start_depth < end_depth:
        raise ValueError("require 0 <= depth-start < depth-end")
    start_step = round((params.initial_tip_gap + start_depth)
                       / (params.penetration_speed * params.dt))
    end_step = round((params.initial_tip_gap + end_depth)
                     / (params.penetration_speed * params.dt))
    if end_step > params.penetration_steps:
        raise ValueError("depth-end exceeds the prescribed penetration travel")
    window_steps = end_step - start_step
    targets = np.rint(np.arange(1, 5) * window_steps / 4).astype(int)
    boundaries = np.concatenate(([0], targets))
    if average_steps < 1 or np.any(np.diff(boundaries) < average_steps):
        raise ValueError("average-steps exceeds the spacing of observation windows")
    return start_step, window_steps, targets


def make_observable(params, built, targets, warmup_steps, window_steps,
                    average_steps, reference, include_sleeve):
    target_steps = jnp.asarray(targets)
    initial_mp = built.state.world.material_points[0]
    pressure = jnp.maximum(
        params.material.bulk_density * params.gravity
        * (params.soil_height - initial_mp.position_stack[:, 1]),
        params.material.mcc_initial_pressure,
    )
    density = initial_mp.mass_stack / initial_mp.volume_stack
    velocity = jnp.array((0.0, -params.penetration_speed, 0.0), dtype=jnp.float32)
    n_channels = 2 if include_sleeve else 1

    @eqx.filter_jit
    def observe(z, solver, initial_state):
        kappa, lam, m = physical(z, reference)
        varied_solver = eqx.tree_at(
            lambda s: (s.constitutive_laws[0].params.kap,
                       s.constitutive_laws[0].params.lam,
                       s.constitutive_laws[0].params.M,
                       s.constitutive_laws[0]._cp),
            solver, (kappa, lam, m, lam - kappa),
        )
        law_state, _ = varied_solver.constitutive_laws[0].create_state_from_density(
            pressure, density
        )
        state = eqx.tree_at(
            lambda s: s.mechanics.constitutive_laws[0], initial_state, law_state
        )
        state = jax.lax.fori_loop(
            0, params.settle_steps, lambda _, s: varied_solver(s), state
        )
        state = eqx.tree_at(
            lambda s: (s.world.sdfs[built.probe_sdf_index].velocity,
                       s.mechanics.forces[built.damping_force_index].alpha,
                       s.time, s.step),
            state,
            (velocity, jnp.array(0.0, dtype=jnp.float32),
             jnp.array(0.0), jnp.array(0)),
        )
        state = jax.lax.fori_loop(
            0, warmup_steps, lambda _, s: varied_solver(s), state
        )
        # Recompute the pre-window state for every trial, but exclude its
        # parameter dependence from the Jacobian of the selected window.
        state = jax.tree.map(
            lambda x: jax.lax.stop_gradient(x) if eqx.is_array(x) else x, state
        )

        def advance(carry, index):
            state, sums = carry
            state = varied_solver(state)
            force = state.mechanics.forces[built.probe_force_index]
            reaction = jnp.stack((force.tip_reaction_force[1],
                                  force.sleeve_reaction_force[1]))[:n_channels]
            step = index + 1
            in_window = (step > target_steps - average_steps) & (step <= target_steps)
            return (state, sums + in_window[:, None] * reaction[None, :]), None

        sums = jnp.zeros((len(targets), n_channels), dtype=jnp.float32)
        (_, sums), _ = jax.lax.scan(
            advance, (state, sums), jnp.arange(window_steps)
        )
        return sums / average_steps

    return observe


def main():
    defaults = SimParams(model="modified_cam_clay", cell_size=0.002)
    parser = argparse.ArgumentParser(description=__doc__)
    initial_defaults = {"kappa": 0.04, "lambda": 0.18, "m": 0.75}
    for name in ("kappa", "lambda", "m"):
        field = "mcc_" + name.upper() if name == "m" else "mcc_" + name
        parser.add_argument("--reference-" + name, type=float,
                            default=getattr(defaults.material, field))
        parser.add_argument("--initial-" + name, type=float,
                            default=initial_defaults[name])
    parser.add_argument("--depth-start", type=float, default=0.030,
                        help="start depth below original soil surface, in metres")
    parser.add_argument("--depth-end", type=float, default=0.040,
                        help="end depth below original soil surface, in metres")
    parser.add_argument("--average-steps", type=int, default=1000)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.05,
                        help="Adam rate for dimensionless log parameter ratios")
    parser.add_argument("--include-sleeve", action="store_true",
                        help="fit tip and sleeve reactions instead of tip alone")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-json", type=Path)
    for item in config_fields(defaults):
        if item.name in ("model", "mcc_kappa", "mcc_lambda", "mcc_M"):
            continue
        value = config_value(defaults, item.name)
        option = "--" + item.name.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(option, action=argparse.BooleanOptionalAction,
                                default=value)
        else:
            parser.add_argument(option, type=type(value), default=value)
    args = parser.parse_args()
    include_sleeve = args.include_sleeve
    reference = np.array((args.reference_kappa, args.reference_lambda,
                          args.reference_m), dtype=float)
    initial = np.array((args.initial_kappa, args.initial_lambda,
                        args.initial_m), dtype=float)
    if (not np.all(np.isfinite(reference)) or not np.all(np.isfinite(initial))
            or min(reference[0], initial[0], reference[2], initial[2]) <= 0
            or reference[1] <= reference[0] or initial[1] <= initial[0]):
        parser.error("require finite 0 < kappa < lambda and M > 0")
    if args.iterations < 1 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("iterations and learning-rate must be positive")
    overrides = {
        item.name: getattr(args, item.name) for item in config_fields(defaults)
        if item.name not in ("model", "mcc_kappa", "mcc_lambda", "mcc_M")
    }
    try:
        params = replace_config(defaults, **overrides,
                                mcc_kappa=reference[0], mcc_lambda=reference[1],
                                mcc_M=reference[2])
        replace_config(params, mcc_kappa=initial[0], mcc_lambda=initial[1],
                       mcc_M=initial[2])
        warmup_steps, window_steps, targets = observation_window(
            params, args.depth_start, args.depth_end, args.average_steps
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.output_json and args.output_json.exists():
        parser.error(f"output file already exists: {args.output_json}")
    print(f"QoI={'tip+sleeve' if include_sleeve else 'tip'} | "
          f"settle_steps_per_trial={params.settle_steps} | "
          f"warmup_steps={warmup_steps} | ad_window_steps={window_steps} | "
          f"observation_steps={targets.tolist()}", flush=True)
    if args.dry_run:
        return

    built = CPTSetup(params).build()
    validate_initial_state(params, built)
    reference_jax = jnp.asarray(reference, dtype=jnp.float32)
    observe = make_observable(params, built, targets, warmup_steps, window_steps,
                              args.average_steps, reference_jax, include_sleeve)

    def forward(z):
        return observe(z, built.solver, built.state)

    z_ref = jnp.zeros(3, dtype=jnp.float32)
    target = forward(z_ref)
    if not bool(jnp.all(jnp.isfinite(target))):
        raise RuntimeError("reference reactions are nonfinite")
    scale = jnp.maximum(jnp.sqrt(jnp.mean(target**2, axis=0)), 1.0)
    z = jnp.asarray((np.log(initial[0] / reference[0]),
                     np.log((initial[1] - initial[0]) / (reference[1] - reference[0])),
                     np.log(initial[2] / reference[2])), dtype=jnp.float32)
    optimizer = optax.adam(args.learning_rate)
    opt_state = optimizer.init(z)
    best_loss = float("inf")
    best_z = z

    def value_and_jacobian(current):
        value = forward(current)
        columns = tuple(
            jax.jvp(forward, (current,), (basis,))[1]
            for basis in jnp.eye(3, dtype=current.dtype)
        )
        return value, jnp.stack(columns, axis=0)

    for step in range(args.iterations + 1):
        value, jacobian = value_and_jacobian(z)
        residual = (value - target) / scale
        loss = 0.5 * jnp.mean(residual**2)
        current_loss = float(loss)
        if not np.isfinite(current_loss) or not bool(jnp.all(jnp.isfinite(jacobian))):
            raise RuntimeError(f"nonfinite loss or Jacobian at step {step}")
        if current_loss < best_loss:
            best_loss, best_z = current_loss, z
        kappa, lam, m = map(float, physical(z, reference_jax))
        print(f"step={step:03d} | loss={current_loss:.6e} | "
              f"kappa={kappa:.6f} | lambda={lam:.6f} | M={m:.6f}", flush=True)
        if step == args.iterations:
            break
        gradient = jnp.mean(jacobian * (residual / scale)[None, :, :], axis=(1, 2))
        update, opt_state = optimizer.update(gradient, opt_state, z)
        z = optax.apply_updates(z, update)

    best = tuple(map(float, physical(best_z, reference_jax)))
    result = {"qoi": "tip+sleeve" if include_sleeve else "tip",
              "reference": reference.tolist(), "initial": initial.tolist(),
              "best": dict(zip(("kappa", "lambda", "M"), best)),
              "best_loss": best_loss, "settle_steps_per_trial": params.settle_steps,
              "depth_start_m": args.depth_start, "depth_end_m": args.depth_end,
              "warmup_steps": warmup_steps, "ad_window_steps": window_steps,
              "observation_steps_in_window": targets.tolist(),
              "gradient_through_pre_window_history": False}
    print("best=" + json.dumps(result), flush=True)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
