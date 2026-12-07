"""Run matched chute-flow cases for the default constitutive models."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import tyro

from ChuteRun import run_sim
from SimParams import MODEL_NAMES, SimParams


MODELS = ("mu_LC", "drucker_prager", "elasto_plastic_inertial_curved")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", default="models")
    parser.add_argument(
        "--model",
        action="append",
        choices=MODEL_NAMES,
        help="repeat to select models; default: mu_LC, drucker_prager, and elasto_plastic_inertial_curved",
    )
    parser.add_argument("--write-vtk", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args, param_args = parser.parse_known_args()

    if Path(args.study).name != args.study or args.study in {"", ".", ".."}:
        parser.error("study must be one directory name")
    models = args.model or MODELS
    if len(models) != len(set(models)):
        parser.error("models must be unique")
    params = tyro.cli(SimParams, config=(tyro.conf.OmitArgPrefixes,), args=param_args)

    for model in models:
        case_params = replace(params, model=model)
        print(f"Run {args.study}/{model}: {case_params}", flush=True)
        if not args.dry_run:
            run_sim(case_params, args.study, model, write_vtk=args.write_vtk)


if __name__ == "__main__":
    main()
