"""Shared collapse evolution for saved runs and differentiable inverse runs."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np
import tyro

from CollapseSetup import BuiltSimulation, CollapseSetup
from CollapseWriter import CollapseWriter
from SimParams import SimParams

DEFAULT_PARAMS = SimParams()


@dataclass(frozen=True)
class RunArgs:
    study: str
    run_name: str
    write_vtk: bool = False
    params: SimParams = field(default_factory=SimParams)


def validate_initial_state(params: SimParams, built: BuiltSimulation) -> float:
    mp = built.state.world.material_points[0]
    expected_count = (
        np.arange(0.0, params.column_width, params.particle_spacing, dtype=np.float32).size
        * np.arange(0.0, params.column_height, params.particle_spacing, dtype=np.float32).size
    )
    if int(mp.num_points) != built.particle_count or int(mp.num_points) != expected_count:
        raise ValueError("initial particle count differs from the configured lattice")
    if not bool(np.all(np.asarray(mp.mass_stack) > 0.0)):
        raise ValueError("initial particle masses must be positive")
    if not bool(np.all(np.asarray(mp.volume_stack) > 0.0)):
        raise ValueError("initial particle volumes must be positive")
    if not bool(np.all(np.isfinite(np.asarray(mp.stress_stack)))):
        raise ValueError("initial stress must be finite")
    if not bool(np.all(np.isfinite(np.asarray(mp.position_stack)))):
        raise ValueError("initial positions must be finite")
    if np.any(np.asarray(mp.position_stack) < np.asarray(params.origin, dtype=np.float32)) or np.any(
        np.asarray(mp.position_stack) > np.asarray(params.end, dtype=np.float32)
    ):
        raise ValueError("initial particles lie outside the domain")
    if not bool(np.all(np.isfinite(np.asarray(mp.density_stack)))):
        raise ValueError("initial density must be finite")
    initial_cfl_dt = float(
        built.solver.constitutive_laws[0].get_dt_crit(mp, params.cell_size)
    )
    if not np.isfinite(initial_cfl_dt) or params.dt >= initial_cfl_dt:
        raise ValueError(f"time step {params.dt} exceeds initial CFL estimate {initial_cfl_dt}")
    if params.total_steps <= 0:
        raise ValueError("simulation requires at least one timestep")
    return initial_cfl_dt


def advance_steps(solver: Any, state: Any, num_steps: int) -> Any:
    """Advance a state without I/O so JAX can differentiate the trajectory."""
    return jax.lax.fori_loop(0, num_steps, lambda _, current: solver(current), state)


def advance_checkpointed(
    solver: Any, state: Any, num_steps: int, checkpoint_steps: int
) -> Any:
    """Rematerialize step chunks during reverse AD to limit stored states."""
    if checkpoint_steps <= 0:
        raise ValueError("checkpoint_steps must be positive")
    full_chunks, remainder = divmod(num_steps, checkpoint_steps)
    chunk = jax.checkpoint(lambda current: advance_steps(solver, current, checkpoint_steps))
    state = jax.lax.fori_loop(0, full_chunks, lambda _, current: chunk(current), state)
    if remainder:
        state = jax.checkpoint(lambda current: advance_steps(solver, current, remainder))(state)
    return state


def compute_global_measures(state: Any) -> dict[str, jax.Array]:
    mp = state.world.material_points[0]
    x, y = mp.position_stack[:, 0], mp.position_stack[:, 1]
    return {
        "final_height": jnp.max(y) - jnp.min(y),
        "final_center_of_mass": jnp.stack((jnp.mean(x), jnp.mean(y))),
        "final_runout_distance": jnp.max(x) - jnp.min(x),
    }


def project_volume_fraction_field(
    state: Any, *, params: SimParams = DEFAULT_PARAMS
) -> jax.Array:
    """Bin final solid volume fraction onto background-grid cells."""
    mp = state.world.material_points[0]
    x0, y0 = params.origin
    x1, y1 = params.end
    cell_size = params.cell_size
    nx = int(round((x1 - x0) / cell_size))
    ny = int(round((y1 - y0) / cell_size))
    cell_x = jnp.clip(
        jnp.floor((mp.position_stack[:, 0] - x0) / cell_size).astype(jnp.int32),
        0, nx - 1,
    )
    cell_y = jnp.clip(
        jnp.floor((mp.position_stack[:, 1] - y0) / cell_size).astype(jnp.int32),
        0, ny - 1,
    )
    flat_idx = cell_x + nx * cell_y
    weights = mp.mass_stack / params.material.grain_density / cell_size**2
    return jnp.bincount(flat_idx, weights=weights, length=nx * ny).reshape(ny, nx).T


def project_nodal_volume_fraction_field(
    state: Any, *, params: SimParams = DEFAULT_PARAMS
) -> jax.Array:
    """Project solid volume fraction with the selected shape-function mapping."""
    import hydraxmpm as hdx

    mp = state.world.material_points[0]
    domain = hdx.GridDomain.create(params.origin, params.end, params.cell_size, padding=0)
    mapping = hdx.ShapeFunctionMapping(params.shapefunction, dim=2)
    cache = mapping.compute(
        mp.position_stack[:, :2], domain.origin, domain.grid_size, domain._inv_cell_size
    )
    solid_volume = mp.mass_stack / params.material.grain_density
    nodal_volume = mapping.scatter_to_grid(
        cache, jnp.ones_like(solid_volume), solid_volume, domain.num_cells,
        normalize=False,
    )
    return (nodal_volume / params.cell_size**2).reshape(domain.grid_size)


def compute_bulk_height_profile(
    volume_fraction: jax.Array, *, params: SimParams = DEFAULT_PARAMS
) -> jax.Array:
    """Integrate solid volume vertically to obtain equivalent deposit height."""
    if volume_fraction.ndim != 2:
        raise ValueError("volume_fraction must be a two-dimensional grid")
    return (
        params.cell_size * jnp.sum(volume_fraction, axis=1)
        / params.material.initial_solid_fraction
    )


def simulate_collapse(
    fric_angle: float | jax.Array = DEFAULT_PARAMS.material.friction_angle_deg,
    c0: float | jax.Array = DEFAULT_PARAMS.material.cohesion,
    base_friction: float | jax.Array = DEFAULT_PARAMS.base_friction,
    *,
    params: SimParams = DEFAULT_PARAMS,
    num_steps: int | None = None,
    checkpoint_steps: int | None = None,
    compute_local: bool = True,
    compute_height_profile: bool = False,
    return_final_state: bool = False,
) -> dict[str, Any]:
    """Run an in-memory collapse trajectory for inverse analysis and plotting."""
    steps = params.total_steps if num_steps is None else int(num_steps)
    if steps <= 0:
        raise ValueError("num_steps must be positive")
    built = CollapseSetup(params).build(
        friction_angle_deg=fric_angle, cohesion=c0, base_friction=base_friction
    )
    final_state = (
        advance_steps(built.solver, built.state, steps)
        if checkpoint_steps is None
        else advance_checkpointed(built.solver, built.state, steps, checkpoint_steps)
    )
    local_field = (
        project_volume_fraction_field(final_state, params=params) if compute_local else None
    )
    height_profile = None
    if compute_height_profile:
        volume_fraction = project_nodal_volume_fraction_field(final_state, params=params)
        height_profile = compute_bulk_height_profile(volume_fraction, params=params)
    result = {
        "global": compute_global_measures(final_state),
        "local": local_field,
        "height_profile": height_profile,
        "fric_angle": fric_angle,
        "c0": c0,
        "base_friction": base_friction,
    }
    if return_final_state:
        result["final_state"] = final_state
    return result


def run_stages(params: SimParams, built: BuiltSimulation, writer: CollapseWriter):
    state = built.state
    writer.write(state, stage="initial")
    full_chunks, remainder = divmod(params.total_steps, params.output_steps)
    lengths = [params.output_steps] * full_chunks
    if remainder:
        lengths.append(remainder)
    def make_advance_chunk(chunk_length):
        def advance_chunk(solver, current):
            return advance_steps(solver, current, chunk_length)
        return eqx.filter_jit(advance_chunk)

    advance_cache = {count: make_advance_chunk(count) for count in set(lengths)}
    for count in lengths:
        state = advance_cache[count](built.solver, state)
        writer.write(state, stage="collapse")
    return state


def run_sim(params: SimParams, study: str, run_name: str, *, write_vtk: bool = False):
    for label, value in (("study", study), ("run_name", run_name)):
        if value in ("", ".", "..") or Path(value).name != value:
            raise ValueError(f"{label} must be one directory name")
    output_root = Path(__file__).resolve().parent / "output"
    study_dir = output_root / study
    run_dir = study_dir / run_name
    if any(path.is_symlink() for path in (output_root, study_dir, run_dir)):
        raise ValueError("output path must not contain a symlink")
    built = CollapseSetup(params).build()
    initial_cfl_dt = validate_initial_state(params, built)
    if run_dir.exists():
        if not run_dir.is_dir():
            raise ValueError(f"run path is not a directory: {run_dir}")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    writer = CollapseWriter(params, built, run_dir, write_vtk=write_vtk)
    writer.write_config(build_metadata={"initial_cfl_dt": initial_cfl_dt,
                                        "initial_particle_count": built.particle_count})
    writer.write_manifest(status="running", state=built.state)
    final_state = run_stages(params, built, writer)
    writer.write_manifest(status="complete", state=final_state)
    print(f"Saved collapse run to {run_dir}")
    return final_state


def main() -> None:
    args = tyro.cli(RunArgs, config=(tyro.conf.OmitArgPrefixes,))
    run_sim(args.params, args.study, args.run_name, write_vtk=args.write_vtk)


if __name__ == "__main__":
    main()
