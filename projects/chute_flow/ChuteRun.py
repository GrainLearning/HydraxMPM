"""Run the periodic, gravity-driven granular chute-flow benchmark."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

import equinox as eqx
import jax

jax.config.update("jax_enable_x64", True)

import tyro
from ChuteWriter import ChuteWriter

from ChuteSetup import (
    BuiltSimulation,
    ChuteSetup,
)
from SimParams import SimParams


@dataclass(frozen=True)
class RunArgs:
    study: str
    run_name: str
    write_vtk: bool = False
    params: SimParams = field(default_factory=SimParams)


def run_stages(params: SimParams, built: BuiltSimulation, writer: ChuteWriter):
    """Advance the flow in output-sized chunks and write each state."""
    solver, state = built.solver, built.state
    setup = ChuteSetup(params)

    def make_advance_chunk(chunk_length):
        def advance_chunk(current_solver, current_state):
            def step_once(carry, _):
                next_state = current_solver(carry)
                next_state = setup.wrap_periodic_streamwise(next_state)
                return next_state, None

            return jax.lax.scan(step_once, current_state, xs=None, length=chunk_length)[0]

        return eqx.filter_jit(advance_chunk)

    full_chunks, remainder = divmod(params.total_steps, params.output_steps)
    chunk_lengths = [params.output_steps] * full_chunks
    if remainder:
        chunk_lengths.append(remainder)
    advance_functions = {
        length: make_advance_chunk(length) for length in set(chunk_lengths)
    }
    for chunk_length in chunk_lengths:
        state = advance_functions[chunk_length](solver, state)
        writer.write(state, stage="flow")
    return state


def run_sim(
    params: SimParams,
    study: str,
    run_name: str,
    *,
    write_vtk: bool = False,
):
    """Build, run, and save one chute-flow simulation."""
    for label, value in (("study", study), ("run_name", run_name)):
        if value in ("", ".", "..") or Path(value).name != value:
            raise ValueError(f"{label} must be one directory name")
    output_root = Path(__file__).resolve().parent / "output"
    study_dir = output_root / study
    run_dir = study_dir / run_name
    if any(path.is_symlink() for path in (output_root, study_dir, run_dir)):
        raise ValueError("output path must not contain a symlink")
    if run_dir.exists():
        if not run_dir.is_dir():
            raise ValueError(f"run path is not a directory: {run_dir}")

    setup = ChuteSetup(params)
    params = setup.params
    built = setup.build()
    state = built.state
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    writer = ChuteWriter(params, run_dir, built.solver, write_vtk)
    writer.write_config()
    writer.write_manifest(status="running", state=state)
    writer.write(state, stage="initial")

    print("Starting granular chute-flow benchmark")
    print(
        f"model={params.model}, particles="
        f"{state.world.material_points[0].num_points}, dt={params.dt}, "
        f"steps={params.total_steps}"
    )

    state = run_stages(params, built, writer)

    writer.write_manifest(status="complete", state=state)

    mp = state.world.material_points[0]
    print(f"Final particle count: {mp.num_points}")
    print(f"Saved outputs to {writer.run_dir}")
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
