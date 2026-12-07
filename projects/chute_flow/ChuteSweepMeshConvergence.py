"""Sweep chute flow over grid resolution for mesh convergence."""

import argparse
from dataclasses import replace
from math import isfinite
from pathlib import Path

from ChuteRun import run_sim
from SimParams import MODEL_NAMES, SHAPE_FUNCTIONS, SOLVER_SCHEMES, SimParams


def _format_label(value: float) -> str:
    return f"{value:.10g}".replace(".", "p").replace("+", "")


def _parse_cases(raw: str, default_dt: float) -> list[tuple[float, float]]:
    cases: list[tuple[float, float]] = []
    for item in raw.split(","):
        token = item.strip()
        if not token:
            continue
        parts = token.split(":")
        if len(parts) == 1:
            cell_size, dt = float(parts[0]), default_dt
        elif len(parts) == 2:
            cell_size, dt = float(parts[0]), float(parts[1])
        else:
            raise ValueError("each case must be dx or dx:dt")
        if not isfinite(cell_size) or cell_size <= 0:
            raise ValueError("cell_size must be finite and positive")
        if not isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        cases.append((cell_size, dt))
    if not cases:
        raise ValueError("cases must be non-empty")
    return cases


def main() -> None:
    defaults = SimParams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", default="mesh_convergence")
    parser.add_argument("--model", choices=MODEL_NAMES, default="newtonfluid")
    parser.add_argument("--solver", choices=SOLVER_SCHEMES, default="usl_aflip")
    parser.add_argument(
        "--shapefunction", choices=SHAPE_FUNCTIONS, default="cubic"
    )
    parser.add_argument(
        "--cases",
        default="0.01:1e-5,0.005:1e-5,0.0025:1e-5",
        help="Comma-separated dx:dt pairs (or plain dx values using --dt).",
    )
    parser.add_argument("--dt", type=float, default=1.0e-5)
    parser.add_argument("--max-acoustic-cfl", type=float, default=0.2)
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--ppc", type=int, default=defaults.ppc)
    parser.add_argument("--total-time", type=float, default=12.0)
    parser.add_argument("--output-time", type=float, default=defaults.output_time)
    parser.add_argument("--write-vtk", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if Path(args.study).name != args.study or args.study in {"", ".", ".."}:
        parser.error("study must be one directory name")
    if args.ppc < 1:
        parser.error("ppc must be positive")
    if not isfinite(args.alpha) or not 0.0 <= args.alpha <= 1.0:
        parser.error("alpha must lie in [0, 1]")
    for value, name in (
        (args.dt, "dt"),
        (args.max_acoustic_cfl, "max-acoustic-cfl"),
        (args.total_time, "total-time"),
        (args.output_time, "output-time"),
    ):
        if not isfinite(value) or value <= 0:
            parser.error(f"{name} must be finite and positive")

    try:
        cases = _parse_cases(args.cases, args.dt)
    except ValueError as exc:
        parser.error(str(exc))

    alpha_label = _format_label(args.alpha)
    run_names = []
    for cell_size, dt in cases:
        dx_label = _format_label(cell_size)
        dt_label = _format_label(dt)
        run_names.append(
            f"{args.model}__{args.solver}__{args.shapefunction}"
            f"__dx_{dx_label}__dt_{dt_label}__alpha_{alpha_label}"
        )
    if len(run_names) != len(set(run_names)):
        parser.error("cases must produce distinct run names")

    for (cell_size, dt), run_name in zip(cases, run_names):
        params = replace(
            defaults,
            model=args.model,
            solver_scheme=args.solver,
            shapefunction=args.shapefunction,
            cell_size=cell_size,
            dt=dt,
            max_acoustic_cfl=args.max_acoustic_cfl,
            ppc=args.ppc,
            solver_alpha=args.alpha,
            total_time=args.total_time,
            output_time=args.output_time,
        )
        cfl_text = (
            f"{params.acoustic_cfl:.4g}"
            if params.acoustic_cfl is not None
            else "n/a"
        )
        print(
            f"Run {args.study}/{run_name}: model={args.model}, solver={args.solver}, "
            f"shapefunction={args.shapefunction}, cell_size={cell_size:g} m, "
            f"dt={dt:g} s, alpha={args.alpha:g}, total_time={args.total_time:g} s, "
            f"cfl={cfl_text}",
            flush=True,
        )
        if not args.dry_run:
            run_sim(params, args.study, run_name, write_vtk=args.write_vtk)


if __name__ == "__main__":
    main()
