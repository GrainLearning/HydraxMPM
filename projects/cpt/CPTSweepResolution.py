"""Run CPT cell-size/timestep cases at fixed physical geometry and ppc."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from SimParams import SimParams, config_fields, config_value, flat_config_dict, replace_config


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CASES = "0.004:0.000005,0.0025:0.000003,0.002:0.0000025"


def parse_cases(raw: str) -> list[tuple[float, float]]:
    try:
        cases = []
        for item in raw.split(","):
            pair = item.split(":")
            if len(pair) != 2:
                raise ValueError
            cell_size, dt = map(float, pair)
            if not np.isfinite(cell_size) or not np.isfinite(dt) or min(cell_size, dt) <= 0:
                raise ValueError
            cases.append((cell_size, dt))
        if not cases or len({cell_size for cell_size, _ in cases}) != len(cases):
            raise ValueError
        return cases
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "cases must be unique, positive cell_size:dt pairs separated by commas"
        ) from error


def case_name(cell_size: float) -> str:
    return "dx_" + f"{1000 * cell_size:g}".replace(".", "p") + "mm"


def main() -> None:
    defaults = SimParams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", default="resolution")
    parser.add_argument("--cases", type=parse_cases, default=parse_cases(DEFAULT_CASES),
                        help="comma-separated cell_size:dt pairs in SI units")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--write-vtk", action="store_true")
    parser.add_argument("--resume-completed", action="store_true",
                        help="skip only completed cases with matching configurations")
    for item in config_fields(defaults):
        if item.name in ("cell_size", "dt"):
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
    base = replace_config(defaults, **{
        item.name: getattr(args, item.name) for item in config_fields(defaults)
        if item.name not in ("cell_size", "dt")
    })
    pending = []
    for cell_size, dt in args.cases:
        try:
            config = replace(base, cell_size=cell_size, dt=dt)
        except ValueError as error:
            parser.error(f"invalid case {cell_size:g}:{dt:g}: {error}")
        path = (Path(__file__).resolve().parent / "output" / args.study) / case_name(cell_size)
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
        count = (round(config.chamber_width / config.spacing) ** 2
                 * round(config.soil_height / config.spacing))
        command = [sys.executable, str(PROJECT_DIR / "CPTRun.py")]
        for key, value in flat_config_dict(config).items():
            option = key.lower().replace(chr(95), chr(45))
            if isinstance(value, bool):
                # tyro exposes booleans as --flag / --no-flag.
                command.append(f"--{option}" if value else f"--no-{option}")
            else:
                command.extend((f"--{option}", str(value)))
        if args.write_vtk:
            command.append("--write-vtk")
        command.extend(("--study", args.study, "--run-name", path.name))
        print(f"{path}: {count} particles, {config.settle_steps} settling + "
              f"{config.penetration_steps} penetration steps", flush=True)
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
