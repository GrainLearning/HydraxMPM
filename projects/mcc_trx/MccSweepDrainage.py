"""Run matched drained and undrained MCC triaxial cases in one study."""

import argparse
from dataclasses import replace
from pathlib import Path

import tyro

from MccRun import run_sim
from SimParams import SimParams


MODES = ("drained", "undrained")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", default="drainage_modes")
    parser.add_argument("--mode", action="append", choices=MODES,
                        help="repeat to select modes; default: both")
    parser.add_argument("--dry-run", action="store_true")
    args, param_args = parser.parse_known_args()
    if args.study in ("", ".", "..") or Path(args.study).name != args.study:
        parser.error("study must be one directory name")
    modes = args.mode or MODES
    if len(modes) != len(set(modes)):
        parser.error("modes must be unique")
    params = tyro.cli(SimParams, config=(tyro.conf.OmitArgPrefixes,), args=param_args)
    cases = [(mode, replace(params, mode=mode)) for mode in modes]
    for mode, case in cases:
        print(f"Run {args.study}/{mode}: {case}", flush=True)
        if not args.dry_run:
            run_sim(case, args.study, mode)


if __name__ == "__main__":
    main()
