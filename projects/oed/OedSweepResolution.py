"""Run a grid-resolution convergence study for oedometric Drucker-Prager."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from OedRun import run_sim
from SimParams import CROSS_SECTIONS, SimParams


def parse_cell_sizes(raw: str) -> list[float]:
    values = [float(item.strip()) for item in raw.split(",") if item.strip()]
    if not values:
        raise ValueError("cell_sizes must contain at least one value")
    if len(values) != len(set(values)):
        raise ValueError("cell_sizes must be unique")
    return sorted(values, reverse=True)


def main() -> None:
    defaults = SimParams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", default="dp_resolution")
    parser.add_argument("--cell-sizes", default="0.016,0.008,0.004")
    parser.add_argument("--ppc", type=int, default=8)
    parser.add_argument(
        "--cross-section", choices=CROSS_SECTIONS, default=defaults.cross_section
    )
    parser.add_argument("--total-time", type=float, default=defaults.total_time)
    parser.add_argument(
        "--initial-confining-pressure",
        type=float,
        default=defaults.initial_confining_pressure,
    )
    parser.add_argument("--write-vtk", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if Path(args.study).name != args.study or args.study in ("", ".", ".."):
        parser.error("study must be one directory name")

    cell_sizes = parse_cell_sizes(args.cell_sizes)
    cases = []
    for cell_size in cell_sizes:
        dt = defaults.dt * (cell_size / defaults.cell_size)
        params = replace(
            defaults,
            model="drucker_prager",
            cross_section=args.cross_section,
            cell_size=cell_size,
            ppc=args.ppc,
            dt=dt,
            total_time=args.total_time,
            initial_confining_pressure=args.initial_confining_pressure,
        )
        run_name = f"h_{cell_size:g}"
        cases.append((run_name, params))

    for run_name, params in cases:
        print(
            f"{args.study}/{run_name}: h={params.cell_size} m, ppc={params.ppc}, "
            f"dt={params.dt:.3e} s, steps={params.total_steps}, "
            f"CFL={params.acoustic_cfl:.3f}",
            flush=True,
        )
    if args.dry_run:
        return

    for run_name, params in cases:
        print(f"Running {args.study}/{run_name}", flush=True)
        run_sim(params, args.study, run_name, write_vtk=args.write_vtk)


if __name__ == "__main__":
    main()
