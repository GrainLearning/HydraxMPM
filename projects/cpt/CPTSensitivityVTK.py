"""Write per-particle CPT Drucker-Prager forward sensitivities to VTK.

This is a diagnostic run for one parameter pair, not an inverse optimization.
Each JVP includes settling and all probe steps up to the requested snapshots.
Only selected particle snapshots are kept for VTK output.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import hydraxmpm as hdx
from ConstitutiveParams import ConstitutiveParams
from CPTRun import validate_initial_state
from CPTSetup import BuiltSimulation, CPTSetup
from SimParams import SimParams, config_fields, config_value, replace_config


def default_snapshot_steps(params: SimParams, probe_steps: int) -> list[int]:
    """Choose four depths after the cone has crossed the initial tip gap."""
    approach_steps = round(
        params.initial_tip_gap / (params.penetration_speed * params.dt)
    )
    if probe_steps <= approach_steps:
        raise ValueError("probe motion must continue beyond first soil contact")
    return np.rint(
        approach_steps + np.arange(1, 5) * (probe_steps - approach_steps) / 4
    ).astype(int).tolist()


def write_sensitivity_vtk(params: SimParams, built: BuiltSimulation,
                          snapshot_steps: list[int], run_dir: Path) -> dict:
    """Write particle-state JVP magnitudes from one complete trajectory."""
    import pyvista as pv

    theta = jnp.asarray(
        (params.material.friction_angle_deg, params.material.cohesion),
        dtype=jnp.float32,
    )

    @eqx.filter_jit
    def trajectory(theta, solver, initial_state):
        mu_1 = ConstitutiveParams.compute_dp_friction_coefficient(theta[0])
        varied_solver = eqx.tree_at(
            lambda item: (item.constitutive_laws[0].params.mu_1,
                          item.constitutive_laws[0].params.c0),
            solver, (mu_1, theta[1]),
        )
        state = jax.lax.fori_loop(
            0, params.settle_steps,
            lambda _, current: varied_solver(current), initial_state,
        )
        state = eqx.tree_at(
            lambda item: (item.world.sdfs[built.probe_sdf_index].velocity,
                          item.mechanics.forces[built.damping_force_index].alpha,
                          item.time, item.step),
            state,
            (jnp.array((0.0, -params.penetration_speed, 0.0), dtype=jnp.float32),
             jnp.array(0.0, dtype=jnp.float32), jnp.array(0.0), jnp.array(0)),
        )
        positions, velocities, stresses, tip_heights = [], [], [], []
        completed = 0
        for target in snapshot_steps:
            state = jax.lax.fori_loop(
                0, target - completed,
                lambda _, current: varied_solver(current), state,
            )
            mp = state.world.material_points[0]
            positions.append(mp.position_stack)
            velocities.append(mp.velocity_stack)
            stresses.append(mp.stress_stack)
            tip_heights.append(
                state.world.sdfs[built.probe_sdf_index].center_of_mass[1]
            )
            completed = target
        return (jnp.stack(positions), jnp.stack(velocities),
                jnp.stack(stresses), jnp.stack(tip_heights))

    def observe(values):
        return trajectory(values, built.solver, built.state)

    angle_direction = jnp.array((1.0, 0.0), dtype=theta.dtype)
    cohesion_direction = jnp.array((0.0, 1.0), dtype=theta.dtype)
    values, angle_tangents = jax.jvp(
        observe, (theta,), (angle_direction,)
    )
    _, cohesion_tangents = jax.jvp(
        observe, (theta,), (cohesion_direction,)
    )
    positions, velocities, stresses, tip_heights = map(np.asarray, values)
    angle_position, angle_velocity, angle_stress, _ = map(np.asarray, angle_tangents)
    cohesion_position, cohesion_velocity, cohesion_stress, _ = map(
        np.asarray, cohesion_tangents
    )
    vtk_dir = run_dir / "vtk" / "material_points"
    vtk_dir.mkdir(parents=True, exist_ok=False)
    vtk_files = []
    for index, step in enumerate(snapshot_steps):
        cloud = pv.PolyData(positions[index])
        cloud.point_data["pressure_Pa"] = np.trace(
            stresses[index], axis1=-2, axis2=-1
        ) / 3.0
        cloud.point_data["stress_tangent_norm_angle_Pa_per_deg"] = np.linalg.norm(
            angle_stress[index], axis=(-2, -1)
        )
        cloud.point_data["stress_tangent_norm_cohesion_Pa_per_Pa"] = np.linalg.norm(
            cohesion_stress[index], axis=(-2, -1)
        )
        cloud.point_data["position_tangent_norm_angle_m_per_deg"] = np.linalg.norm(
            angle_position[index], axis=-1
        )
        cloud.point_data["position_tangent_norm_cohesion_m_per_Pa"] = np.linalg.norm(
            cohesion_position[index], axis=-1
        )
        cloud.point_data["velocity_tangent_norm_angle_m_per_s_per_deg"] = np.linalg.norm(
            angle_velocity[index], axis=-1
        )
        cloud.point_data["velocity_tangent_norm_cohesion_m_per_s_per_Pa"] = np.linalg.norm(
            cohesion_velocity[index], axis=-1
        )
        cloud.field_data["TimeValue"] = np.array([step * params.dt])
        cloud.field_data["tip_y_m"] = np.array([tip_heights[index]])
        cloud.field_data["probe_displacement_m"] = np.array([
            step * params.dt * params.penetration_speed
        ])
        path = vtk_dir / f"step_{step:05d}.vtp"
        cloud.save(path)
        vtk_files.append(str(path))
    return {
        "method": "full-trajectory forward-mode particle-state JVP diagnostic",
        "friction_angle_deg": params.material.friction_angle_deg,
        "cohesion_pa": params.material.cohesion,
        "settle_steps": params.settle_steps,
        "probe_steps_executed": max(snapshot_steps),
        "snapshot_steps": snapshot_steps,
        "vtk_fields": {
            "stress": "Frobenius norm of stress JVP per particle",
            "position": "Euclidean norm of position JVP per particle",
            "velocity": "Euclidean norm of velocity JVP per particle",
        },
        "vtk_files": vtk_files,
        "simulation_inputs": asdict(params),
    }


def default_output_json() -> Path:
    run_name = (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                + "_" + uuid4().hex[:8])
    run_dir = Path(__file__).resolve().parent / "output" / "sensitivity_vtk" / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir / "result.json"


def main() -> None:
    defaults = SimParams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=None,
                        help="probe steps; default: full prescribed depth")
    parser.add_argument("--snapshot-steps", nargs="+", type=int,
                        help="probe steps to save; default: four after contact")
    parser.add_argument("--dry-run", action="store_true",
                        help="print workload without building or writing files")
    parser.add_argument("--output-json", type=Path,
                        help="override the automatic run-local result path")
    for item in config_fields(defaults):
        if item.name in ("model", "write_vtk"):
            continue
        option = "--" + item.name.replace("_", "-")
        value = config_value(defaults, item.name)
        parser.add_argument(option, type=type(value), default=value)
    args = parser.parse_args()
    if args.output_json is not None and args.output_json.exists():
        parser.error(f"output file already exists: {args.output_json}")
    try:
        params = replace_config(defaults, **{
            item.name: getattr(args, item.name)
            for item in config_fields(defaults)
            if item.name not in ("model", "write_vtk")
        })
        probe_steps = params.penetration_steps if args.steps is None else args.steps
        if not 0 < probe_steps <= params.penetration_steps:
            raise ValueError("steps must lie within (0, penetration_steps]")
        if args.snapshot_steps is None:
            snapshot_steps = default_snapshot_steps(params, probe_steps)
        else:
            snapshot_steps = sorted(set(args.snapshot_steps))
        if (not snapshot_steps or snapshot_steps[0] < 1
                or snapshot_steps[-1] > probe_steps):
            raise ValueError("snapshot steps must lie within probe steps")
        if args.dry_run:
            print(json.dumps({
                "particles": round(params.chamber_width / params.spacing) ** 2
                * round(params.soil_height / params.spacing),
                "settle_steps_per_jvp": params.settle_steps,
                "probe_steps_per_jvp": max(snapshot_steps),
                "snapshot_steps": snapshot_steps,
                "jvp_evaluations": 2,
                "parameter_pair": {
                    "friction_angle_deg": params.material.friction_angle_deg,
                    "cohesion_pa": params.material.cohesion,
                },
            }, indent=2))
            return
        if hdx.VTKVisualizer is None:
            raise RuntimeError("VTK output requires PyVista")
        built = CPTSetup(params).build()
        validate_initial_state(params, built)
        output_json = args.output_json or default_output_json()
        output_json.parent.mkdir(parents=True, exist_ok=True)
        print("Computing two full-trajectory particle-state JVPs...", flush=True)
        result = write_sensitivity_vtk(params, built, snapshot_steps,
                                       output_json.parent)
        with output_json.open("x", encoding="utf-8") as output_file:
            json.dump(result, output_file, indent=2)
            output_file.write("\n")
        print(f"saved_result_json={output_json}", file=sys.stderr)
        print(json.dumps(result, indent=2))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
