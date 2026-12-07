"""Run and save one numerical MCC triaxial benchmark."""

from dataclasses import dataclass, field
from pathlib import Path
import shutil

import tyro

from MccNumerical import run_triaxial_test
from MccWriter import MccWriter
from SimParams import SimParams


@dataclass(frozen=True)
class RunArgs:
    study: str
    run_name: str
    params: SimParams = field(default_factory=SimParams)


def run_sim(params: SimParams, study: str, run_name: str) -> Path:
    for label, value in (("study", study), ("run_name", run_name)):
        if value in ("", ".", "..") or Path(value).name != value:
            raise ValueError(f"{label} must be one directory name")
    project_dir = Path(__file__).resolve().parent
    output_root = project_dir / "output"
    study_dir = output_root / study
    run_dir = study_dir / run_name
    if any(path.is_symlink() for path in (output_root, study_dir, run_dir)):
        raise ValueError("output path must not contain a symlink")
    if run_dir.exists() and not run_dir.is_dir():
        raise ValueError(f"run path is not a directory: {run_dir}")
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    writer = MccWriter(params, run_dir)
    writer.write_config()
    writer.write_manifest(status="running", stage="initial")
    result = run_triaxial_test(params)
    writer.write(result)
    writer.write_manifest(status="complete", stage="numerical")
    return run_dir


def main() -> None:
    args = tyro.cli(RunArgs, config=(tyro.conf.OmitArgPrefixes,))
    print(run_sim(args.params, args.study, args.run_name))


if __name__ == "__main__":
    main()
