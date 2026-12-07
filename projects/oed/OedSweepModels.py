"""Run one oedometric case for each selected constitutive model."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from OedRun import run_sim
from SimParams import MODEL_NAMES, SimParams


def main() -> None:
    defaults = SimParams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", default="models")
    parser.add_argument(
        "--initial-confining-pressure",
        type=float,
        default=defaults.initial_confining_pressure,
    )
    parser.add_argument("--total-time", type=float, default=defaults.total_time)
    parser.add_argument("--model", action="append", choices=MODEL_NAMES)
    parser.add_argument("--write-vtk", action="store_true")
    args = parser.parse_args()

    if Path(args.study).name != args.study or args.study in ("", ".", ".."):
        parser.error("study must be one directory name")

    models = args.model or ["drucker_prager", "mu_LC"]
    if args.model is None and args.initial_confining_pressure > 0:
        models.extend(["modified_cam_clay", "elasto_plastic_inertial_curved"])

    if len(models) != len(set(models)):
        parser.error("models must be unique")

    cases = [
        (
            model,
            replace(
                defaults,
                model=model,
                initial_confining_pressure=args.initial_confining_pressure,
                total_time=args.total_time,
            ),
        )
        for model in models
    ]
    for model, params in cases:
        print(f"Running {model}: {args.study}/{model}", flush=True)
        run_sim(params, args.study, model, write_vtk=args.write_vtk)


if __name__ == "__main__":
    main()
