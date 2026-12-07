"""Run one three-dimensional oedometric compression simulation."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

import equinox as eqx
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import tyro

from OedSetup import BuiltSimulation, OedSetup
from OedWriter import OedWriter
from SimParams import SimParams


@dataclass(frozen=True)
class RunArgs:
    study: str
    run_name: str
    write_vtk: bool = False
    params: SimParams = field(default_factory=SimParams)


def validate_initial_state(params: SimParams, built: BuiltSimulation) -> None:
    """Check quantities available only after the solver and state exist."""
    mp = built.state.world.material_points[0]
    spacing = params.particle_spacing
    lateral = (np.arange(round(params.width / spacing)) + 0.5) * spacing
    if params.cross_section == "cylinder":
        radius = params.width / 2.0
        xx, yy = np.meshgrid(lateral, lateral, indexing="ij")
        lateral_count = np.count_nonzero(
            (xx - radius) ** 2 + (yy - radius) ** 2 < radius**2
        )
    else:
        lateral_count = lateral.size**2
    expected = lateral_count * round(params.height / spacing)
    if mp.num_points != expected:
        raise ValueError("unexpected initial particle count")
    if not bool(jnp.all(jnp.isfinite(mp.position_stack))):
        raise ValueError("non-finite initial positions")
    if not bool(jnp.all(mp.mass_stack > 0)):
        raise ValueError("non-positive particle mass")
    if not bool(jnp.all(jnp.isfinite(mp.density_stack))):
        raise ValueError("non-finite initial density")
    initial_pressure = jnp.trace(mp.stress_stack, axis1=1, axis2=2) / 3.0
    if not bool(
        jnp.all(
            jnp.isclose(
                initial_pressure,
                params.initial_confining_pressure,
                rtol=1e-6,
                atol=1e-4,
            )
        )
    ):
        raise ValueError("initial stress does not match confining pressure")


def run_stages(params: SimParams, built: BuiltSimulation, writer: OedWriter):
    """Advance the compression in output-sized chunks and write each state."""
    solver, state = built.solver, built.state
    setup = OedSetup(params)

    full_chunks, remainder = divmod(params.total_steps, params.output_steps)
    chunk_lengths = [params.output_steps] * full_chunks
    if remainder:
        chunk_lengths.append(remainder)

    def make_advance_chunk(chunk_length: int):
        @eqx.filter_jit
        def advance_chunk(current_solver, current_state):
            def step_once(carry, _):
                next_state = current_solver(carry)
                next_state = setup.wrap_periodic(next_state)
                return next_state, None

            return jax.lax.scan(
                step_once, current_state, xs=None, length=chunk_length
            )[0]

        return advance_chunk

    advance_functions = {
        length: make_advance_chunk(length) for length in set(chunk_lengths)
    }
    writer.write(state, stage="initial")
    for chunk_length in chunk_lengths:
        state = advance_functions[chunk_length](solver, state)
        writer.write(state, stage="compression")
        writer.write_manifest(status="running", state=state)
    return state


def run_sim(
    params: SimParams,
    study: str,
    run_name: str,
    *,
    write_vtk: bool = False,
):
    """Build, validate, run, and save one oedometric simulation."""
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

    built = OedSetup(params).build()
    validate_initial_state(params, built)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    writer = OedWriter(params, built, run_dir, write_vtk=write_vtk)
    writer.write_config(
        build_metadata={
            "num_points": int(built.state.world.material_points[0].num_points),
            "acoustic_cfl": params.acoustic_cfl,
        }
    )
    writer.write_manifest(status="running", state=built.state)
    final_state = run_stages(params, built, writer)
    writer.write_manifest(status="complete", state=final_state)
    return final_state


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
