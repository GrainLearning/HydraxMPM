"""Run granular-column collapse cases at fixed geometry and varying grid spacing."""

from __future__ import annotations

import argparse
from dataclasses import replace
from math import isfinite
from pathlib import Path
import numpy as np

from CollapseRun import run_sim
from SimParams import SimParams


def parse_cases(raw: str, defaults: SimParams) -> list[tuple[float, float]]:
    """Accept comma-separated cell sizes or explicit cell_size:dt pairs."""
    cases = []
    for token in raw.split(","):
        parts = token.strip().split(":")
        if len(parts) not in (1, 2):
            raise ValueError("each case must be cell_size or cell_size:dt")
        try:
            cell_size = float(parts[0])
            dt = float(parts[1]) if len(parts) == 2 else defaults.dt * cell_size / defaults.cell_size
        except ValueError as error:
            raise ValueError("cases must contain numeric cell_size and dt values") from error
        if not isfinite(cell_size) or not isfinite(dt) or min(cell_size, dt) <= 0:
            raise ValueError("cell_size and dt must be finite and positive")
        cases.append((cell_size, dt))
    if not cases or len({cell_size for cell_size, _ in cases}) != len(cases):
        raise ValueError("cases must contain unique cell sizes")
    return cases


def case_name(cell_size: float) -> str:
    return "dx_" + f"{1000 * cell_size:.10g}".replace(".", "p") + "mm"


def main() -> None:
    defaults = SimParams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", default="resolution")
    parser.add_argument("--cases", default="0.01,0.005,0.0025",
                        help="comma-separated cell sizes or cell_size:dt pairs in metres and seconds")
    parser.add_argument("--ppc", type=int, default=defaults.ppc)
    parser.add_argument("--total-time", type=float, default=defaults.total_time)
    parser.add_argument("--output-time", type=float, default=defaults.output_time)
    parser.add_argument("--solver-alpha", type=float, default=defaults.solver_alpha)
    parser.add_argument("--shapefunction", choices=("quadratic", "cubic"),
                        default=defaults.shapefunction)
    parser.add_argument("--friction-angle-deg", type=float,
                        default=defaults.material.friction_angle_deg)
    parser.add_argument("--cohesion", type=float, default=defaults.material.cohesion)
    parser.add_argument("--base-friction", type=float, default=defaults.base_friction)
    parser.add_argument("--write-vtk", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.study in ("", ".", "..") or Path(args.study).name != args.study:
        parser.error("study must be one directory name")
    try:
        cases = parse_cases(args.cases, defaults)
        material = replace(defaults.material, friction_angle_deg=args.friction_angle_deg,
                           cohesion=args.cohesion)
        runs = []
        for cell_size, dt in cases:
            params = replace(defaults, material=material, cell_size=cell_size,
                             dt=dt, ppc=args.ppc, total_time=args.total_time,
                             output_time=args.output_time, solver_alpha=args.solver_alpha,
                             shapefunction=args.shapefunction,
                             base_friction=args.base_friction)
            runs.append((case_name(cell_size), params))
    except ValueError as error:
        parser.error(str(error))
    for run_name, params in runs:
        count = (np.arange(0.0, params.column_width, params.particle_spacing, dtype=np.float32).size
                 * np.arange(0.0, params.column_height, params.particle_spacing, dtype=np.float32).size)
        material = params.material
        shear_modulus = 3.0 * material.bulk_modulus * (1.0 - 2.0 * material.poisson_ratio) / (
            2.0 * (1.0 + material.poisson_ratio)
        )
        wave_speed = np.sqrt((material.bulk_modulus + 4.0 * shear_modulus / 3.0)
                             / material.bulk_density)
        print(f"{args.study}/{run_name}: h={params.cell_size:g} m, "
              f"dt={params.dt:g} s, ppc={params.ppc}, "
              f"particles={count}, steps={params.total_steps}, "
              f"initial acoustic CFL={params.dt * wave_speed / params.cell_size:.3f}",
              flush=True)
    if args.dry_run:
        return
    for run_name, params in runs:
        run_sim(params, args.study, run_name, write_vtk=args.write_vtk)


if __name__ == "__main__":
    main()
