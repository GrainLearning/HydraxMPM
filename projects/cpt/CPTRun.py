"""Run one three-dimensional CPT case."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import tyro

import hydraxmpm as hdx
from CPTSetup import BuiltSimulation, CPTSetup
from CPTWriter import CPTWriter
from SimParams import SimParams


@dataclass(frozen=True)
class RunArgs:
    study: str
    run_name: str
    write_vtk: bool = False
    params: SimParams = field(default_factory=lambda: SimParams(
        model="modified_cam_clay", quarter_symmetry=True
    ))


def validate_initial_state(
    params: SimParams, built: BuiltSimulation, *, write_vtk: bool = False
) -> float:
    if write_vtk and hdx.VTKVisualizer is None:
        raise RuntimeError("VTK output requested but PyVista is unavailable")
    mp = built.state.world.material_points[0]
    lateral_width = params.chamber_width - params.lateral_origin
    expected = round(lateral_width / params.spacing) ** 2 * round(
        params.soil_height / params.spacing
    )
    if mp.num_points != expected:
        raise ValueError("unexpected particle count")
    expected_mass = (
        params.material.bulk_density * lateral_width**2 * params.soil_height
    )
    if not np.isclose(float(jnp.sum(mp.mass_stack)), expected_mass, rtol=1e-5):
        raise ValueError("initial soil mass differs from chamber volume")
    if not bool(jnp.all(jnp.isfinite(mp.stress_stack)) & jnp.all(mp.mass_stack > 0)):
        raise ValueError("invalid initial particle state")
    initial_cfl_dt = float(
        built.solver.constitutive_laws[0].get_dt_crit(mp, params.cell_size, alpha=0.2)
    )
    if not np.isfinite(initial_cfl_dt) or params.dt >= initial_cfl_dt:
        raise ValueError("timestep exceeds initial CFL estimate")
    return initial_cfl_dt


def run_stages(params: SimParams, built: BuiltSimulation, writer: CPTWriter):
    solver, state = built.solver, built.state
    compiled = {}

    def advance(state, length):
        if length not in compiled:
            @eqx.filter_jit
            def step_chunk(solver, state):
                return jax.lax.scan(
                    lambda carry, _: (solver(carry), None), state, None, length=length
                )[0]

            compiled[length] = step_chunk
        return compiled[length](solver, state)

    # The approximate geostatic state settles before the probe begins moving.
    state = advance(state, params.settle_steps)
    mp = state.world.material_points[0]
    if not bool(
        jnp.all(jnp.isfinite(mp.position_stack))
        & jnp.all(jnp.isfinite(mp.stress_stack))
    ):
        raise FloatingPointError("non-finite state during settling")
    writer.write_checkpoint(state, name="settled_state")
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
    writer.write(state, stage="penetration")
    completed = 0
    while completed < params.penetration_steps:
        length = min(params.output_steps, params.penetration_steps - completed)
        state = advance(state, length)
        completed += length
        writer.write(state, stage="penetration")
    return state


def run_sim(
    params: SimParams,
    study: str,
    run_name: str,
    *,
    write_vtk: bool = False,
):
    for label, value in (("study", study), ("run_name", run_name)):
        if value in ("", ".", "..") or Path(value).name != value:
            raise ValueError(f"{label} must be one directory name")
    output_root = Path(__file__).resolve().parent / "output"
    study_dir = output_root / study
    run_dir = study_dir / run_name
    if any(path.is_symlink() for path in (output_root, study_dir, run_dir)):
        raise ValueError("output path must not contain a symlink")
    if run_dir.exists() and not run_dir.is_dir():
        raise ValueError(f"run path is not a directory: {run_dir}")

    built = CPTSetup(params).build()
    initial_cfl_dt = validate_initial_state(params, built, write_vtk=write_vtk)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    writer = CPTWriter(params, built, run_dir, write_vtk=write_vtk)
    writer.write_config(
        {
            "bulk_density_kg_m3": params.material.bulk_density,
            "initial_particle_count": built.initial_particle_count,
            "initial_cfl_dt_s": initial_cfl_dt,
            "probe_geometry": "60-degree cone with cylindrical shaft",
            "chamber_geometry": (
                "square, rigid frictionless sidewalls; quarter domain with "
                "mirror symmetry planes through the cone axis"
                if params.quarter_symmetry
                else "square, rigid frictionless sidewalls"
            ),
        }
    )
    writer.write_manifest(status="running", state=built.state)
    state = run_stages(params, built, writer)
    writer.write_manifest(status="complete", state=state)
    return state


def main() -> None:
    args = tyro.cli(RunArgs, config=(tyro.conf.OmitArgPrefixes,))
    run_sim(
        params=args.params,
        study=args.study,
        run_name=args.run_name,
        write_vtk=args.write_vtk,
    )


if __name__ == "__main__":
    main()
