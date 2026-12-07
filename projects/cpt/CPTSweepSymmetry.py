"""Run matched full-domain and quarter-symmetry CPT cases and compare reactions.

Quarter symmetry keeps the full-domain particle lattice in x, z >= W/2 and
replaces the two inner faces with mirror planes through the cone axis. The
reported axial reactions are scaled by four. If the mirror force is exact the
two histories should agree up to floating-point round-off and contact-gap
differences; the summary reports the observed difference.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from CPTRun import run_sim
from CPTSweepResolution import case_name, parse_cases
from SimParams import SimParams, config_fields, config_value, replace_config

DEFAULT_CASES = "0.004:0.000005"
VARIANTS = {"full": False, "quarter": True}


def read_history(path: Path) -> dict[str, np.ndarray]:
    with (path / "history.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}


def compare(full_dir: Path, quarter_dir: Path) -> dict:
    full, quarter = read_history(full_dir), read_history(quarter_dir)
    n = min(len(full["step"]), len(quarter["step"]))
    if n == 0 or not np.array_equal(full["step"][:n], quarter["step"][:n]):
        raise ValueError("histories do not share output steps")
    summary = {"output_rows": int(n)}
    for key in ("tip_reaction_y_N", "sleeve_reaction_y_N", "reaction_y_N"):
        a, b = full[key][:n], quarter[key][:n]
        scale = max(float(np.max(np.abs(a))), 1.0e-12)
        summary[key] = {
            "full_final": float(a[-1]),
            "quarter_final": float(b[-1]),
            "max_abs_diff": float(np.max(np.abs(a - b))),
            "max_diff_relative_to_peak": float(np.max(np.abs(a - b)) / scale),
        }
    return summary


def main() -> None:
    defaults = SimParams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", default="symmetry")
    parser.add_argument("--cases", type=parse_cases, default=parse_cases(DEFAULT_CASES),
                        help="comma-separated cell_size:dt pairs in SI units")
    parser.add_argument("--variant", action="append", choices=tuple(VARIANTS),
                        help="repeat to select variants; default: full and quarter")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--write-vtk", action="store_true")
    parser.add_argument("--resume-completed", action="store_true",
                        help="skip completed cases with matching configurations")
    skipped = ("cell_size", "dt", "quarter_symmetry")
    for item in config_fields(defaults):
        if item.name in skipped:
            continue
        value = config_value(defaults, item.name)
        option = f"--{item.name.replace(chr(95), chr(45))}"
        if isinstance(value, bool):
            parser.add_argument(option, action=argparse.BooleanOptionalAction,
                                default=value)
        else:
            parser.add_argument(option, type=type(value), default=value)
    args = parser.parse_args()
    if Path(args.study).name != args.study or args.study in ("", ".", ".."):
        parser.error("study must be one directory name")
    variants = args.variant or tuple(VARIANTS)
    if len(variants) != len(set(variants)):
        parser.error("variants must be unique")
    base = replace_config(defaults, **{
        item.name: getattr(args, item.name) for item in config_fields(defaults)
        if item.name not in skipped
    })
    study_dir = Path(__file__).resolve().parent / "output" / args.study

    pending = []
    for cell_size, dt in args.cases:
        for variant in variants:
            try:
                config = replace(base, cell_size=cell_size, dt=dt,
                                 quarter_symmetry=VARIANTS[variant])
            except ValueError as error:
                parser.error(f"invalid case {cell_size:g}:{dt:g} {variant}: {error}")
            path = study_dir / f"{case_name(cell_size)}_{variant}"
            if path.exists():
                if not args.resume_completed:
                    parser.error(f"run directory already exists: {path}")
                marker, saved = path / "manifest.json", path / "config.json"
                if not marker.is_file() or not saved.is_file():
                    parser.error(f"existing run is incomplete; inspect it: {path}")
                completion = json.loads(marker.read_text(encoding="utf-8"))
                stored = json.loads(saved.read_text(encoding="utf-8"))
                expected = asdict(config)
                expected["material"] = {
                    name: getattr(config.material, name)
                    for name in config.material.__dataclass_fields__
                }
                if completion.get("status") != "complete" or any(
                    stored.get(key) != value for key, value in expected.items()
                ):
                    parser.error(f"existing run has a different configuration: {path}")
                print(f"Skipping completed {path}", flush=True)
                continue
            pending.append((config, path))

    for config, path in pending:
        lateral = config.chamber_width - config.lateral_origin
        count = (round(lateral / config.spacing) ** 2
                 * round(config.soil_height / config.spacing))
        print(f"Running {path.name}: {count} particles, {config.settle_steps} settling + "
              f"{config.penetration_steps} penetration steps", flush=True)
        if not args.dry_run:
            run_sim(config, args.study, path.name, write_vtk=args.write_vtk)

    if args.dry_run:
        return
    summaries = {}
    for cell_size, _ in args.cases:
        full_dir = study_dir / f"{case_name(cell_size)}_full"
        quarter_dir = study_dir / f"{case_name(cell_size)}_quarter"
        if (full_dir / "history.csv").is_file() and (quarter_dir / "history.csv").is_file():
            summaries[case_name(cell_size)] = compare(full_dir, quarter_dir)
    if summaries:
        out = study_dir / "comparison.json"
        out.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summaries, indent=2))
        print(f"saved_comparison_json={out}", flush=True)


if __name__ == "__main__":
    main()
