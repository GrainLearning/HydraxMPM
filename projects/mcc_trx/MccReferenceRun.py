"""Run the independent MCC reference for an existing numerical run."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from SimParams import SimParams


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("run_name")
    args = parser.parse_args()
    for label, value in (("study", args.study), ("run_name", args.run_name)):
        if value in ("", ".", "..") or Path(value).name != value:
            parser.error(f"{label} must be one directory name")

    project_dir = Path(__file__).resolve().parent
    output_root = project_dir / "output"
    study_dir = output_root / args.study
    run_dir = study_dir / args.run_name
    if any(path.is_symlink() for path in (output_root, study_dir, run_dir)):
        parser.error("output path must not contain a symlink")
    config_path = run_dir / "config.json"
    manifest_path = run_dir / "manifest.json"
    if not config_path.is_file() or not manifest_path.is_file():
        parser.error(f"numerical run does not exist: {run_dir}")
    manifest = json.loads(manifest_path.read_text())
    params = SimParams(**json.loads(config_path.read_text())["params"])
    numerical_path = run_dir / "benchmark_data" / f"mcc_numerical_{params.mode}.csv"
    if manifest.get("status") != "complete" or not numerical_path.is_file():
        parser.error(f"numerical run is incomplete: {run_dir}")

    environment = os.environ.copy()
    environment.update(
        MCC_TRX_CONFIG=str(config_path),
        MCC_TRX_DATA=str(run_dir / "benchmark_data"),
    )
    subprocess.run(
        [sys.executable, str(project_dir / "MccReference.py"), params.mode],
        env=environment,
        check=True,
    )


if __name__ == "__main__":
    main()
