"""Time-average saved grid fields over the chute steady window."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ChuteAnalysisCommon import (
    AVERAGING_END,
    AVERAGING_START,
    evaluate_bagnold,
    grid_depth_profile,
    load_csv,
    load_study_cases,
    make_bagnold_parameters,
)
from SimParams import SimParams


def load_grid_snapshot(path: Path) -> dict[str, np.ndarray]:
    """Read fields projected by ChuteWriter at one output time."""
    required = {
        "time", "position", "physical_node", "nodal_mass", "supported",
        "velocity", "stress", "volume_fraction",
    }
    with np.load(path) as archive:
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"grid snapshot {path} is missing {sorted(missing)}")
        return {name: np.asarray(archive[name]) for name in required}


def measure_grid_snapshot(
    sample: dict[str, np.ndarray], parameters: SimParams
) -> tuple[float, float, float, float]:
    """Estimate depth and packing from the saved nodal mass and packing field."""
    mass = np.asarray(sample["nodal_mass"], dtype=float).reshape(-1)
    packing = np.asarray(sample["volume_fraction"], dtype=float).reshape(-1)
    supported = np.asarray(sample["supported"], dtype=bool).reshape(-1)
    valid = supported & np.isfinite(packing) & (packing > 0.0) & (mass > 0.0)
    if not np.any(valid):
        raise ValueError("grid snapshot has no supported solid volume fraction")
    solid_fraction = float(np.average(packing[valid], weights=mass[valid]))
    if not 0.0 < solid_fraction <= 1.0:
        raise ValueError("grid solid volume fraction lies outside (0, 1]")
    width = parameters.periodic_x_max - parameters.periodic_x_min
    total_mass = float(np.sum(mass))
    volume_equivalent_depth = total_mass / (parameters.material.grain_density * width)
    flow_depth = volume_equivalent_depth / solid_fraction
    if not np.isfinite(flow_depth) or flow_depth <= 0.0:
        raise ValueError("invalid grid-derived flow depth")
    return flow_depth, solid_fraction, volume_equivalent_depth, solid_fraction


def average_grid_fields(samples: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Average each node only over frames in which it has material support."""
    first = samples[0]
    position = np.asarray(first["position"], dtype=float)
    physical = np.asarray(first["physical_node"], dtype=bool)
    for sample in samples[1:]:
        if not np.array_equal(sample["position"], position):
            raise ValueError("grid positions changed during averaging window")
    masses = np.stack([np.asarray(s["nodal_mass"], dtype=float) for s in samples])
    supported = np.stack([np.asarray(s["supported"], dtype=bool) for s in samples])
    supported &= physical[None, :]
    counts = np.sum(supported, axis=0)

    def supported_mean(name: str) -> np.ndarray:
        values = np.stack([np.asarray(s[name], dtype=float) for s in samples])
        mask = supported.reshape(supported.shape + (1,) * (values.ndim - 2))
        numerator = np.sum(np.where(mask, values, 0.0), axis=0)
        denominator = counts.reshape(counts.shape + (1,) * (numerator.ndim - 1))
        result = np.full(numerator.shape, np.nan)
        np.divide(numerator, denominator, out=result, where=denominator > 0)
        return result

    return {
        "position": position,
        "physical_node": physical,
        "support_fraction": counts / len(samples),
        "mass": np.where(physical, np.mean(masses, axis=0), np.nan),
        "volume_fraction": supported_mean("volume_fraction"),
        "velocity": supported_mean("velocity"),
        "stress": supported_mean("stress"),
    }


def save_grid_fields(run_dir: Path, fields: dict[str, np.ndarray]) -> None:
    position = fields["position"]
    velocity = fields["velocity"]
    stress = fields["stress"]
    columns = np.column_stack([
        position[:, 0], position[:, 1], fields["physical_node"].astype(int),
        fields["support_fraction"], fields["mass"], fields["volume_fraction"],
        velocity[:, 0], velocity[:, 1], np.linalg.norm(velocity, axis=1),
        stress[:, 1, 1], stress[:, 1, 0],
    ])
    np.savetxt(
        run_dir / "steady_grid_fields.csv", columns, delimiter=",",
        header=("x,y,physical_node,support_fraction,nodal_mass,volume_fraction,"
                "velocity_x,velocity_y,speed,sigma_yy,sigma_yx"),
        comments="",
    )
    np.savez_compressed(run_dir / "steady_grid_fields.npz", **fields)


def save_depth_profile_range(
    run_dir: Path,
    samples: list[dict[str, np.ndarray]],
    parameters: SimParams,
    flow_depth: float,
) -> None:
    """Save temporal minima and maxima of streamwise-averaged grid rows."""
    position = np.asarray(samples[0]["position"], dtype=float)
    physical = np.asarray(samples[0]["physical_node"], dtype=bool)
    levels = np.unique(position[physical & (position[:, 1] >= parameters.base_y)
                                & (position[:, 1] <= parameters.base_y + flow_depth + 1.0e-9), 1])
    support = np.stack([np.asarray(sample["supported"], dtype=bool) for sample in samples])
    fields = {
        "sigma_yy": np.stack([sample["stress"][:, 1, 1] for sample in samples]),
        "sigma_yx": np.stack([sample["stress"][:, 1, 0] for sample in samples]),
        "volume_fraction": np.stack([sample["volume_fraction"] for sample in samples]),
        "velocity_x": np.stack([sample["velocity"][:, 0] for sample in samples]),
    }
    ranges = {}
    for name, values in fields.items():
        row_min = np.full(levels.shape, np.nan)
        row_max = np.full(levels.shape, np.nan)
        for index, level in enumerate(levels):
            valid = support & physical[None, :] & np.isclose(position[None, :, 1], level)
            valid &= np.isfinite(values)
            counts = np.sum(valid, axis=1)
            row_mean = np.full(len(samples), np.nan)
            np.divide(np.sum(np.where(valid, values, 0.0), axis=1), counts,
                      out=row_mean, where=counts > 0)
            observed = row_mean[np.isfinite(row_mean)]
            if observed.size:
                row_min[index] = np.min(observed)
                row_max[index] = np.max(observed)
        ranges[f"{name}_min"] = row_min
        ranges[f"{name}_max"] = row_max
    np.savetxt(
        run_dir / "steady_depth_profile_range.csv",
        np.column_stack((levels, *(ranges[name] for name in ranges))),
        delimiter=",",
        header="y," + ",".join(ranges),
        comments="",
    )


def save_bagnold_reference(
    run_dir: Path, parameters: SimParams, num_samples: int
) -> None:
    """Save the steady Bagnold reference when the friction law admits flow."""
    if parameters.model not in ("mu_LC", "mu_phi"):
        return
    reference = make_bagnold_parameters(parameters, run_dir)
    if not (
        reference.static_friction_coefficient
        < reference.slope_friction
        < reference.dynamic_friction_coefficient
    ):
        print(f"Skipping Bagnold reference outside flowing range: {run_dir.name}")
        return
    depth = np.linspace(0.0, reference.height, num_samples)
    values = evaluate_bagnold(depth, reference)
    np.savetxt(
        run_dir / "bagnold_reference.csv",
        np.column_stack([
            values["y"], values["velocity"], values["shear_rate"],
            values["pressure"], values["inertial_number"], values["stress_ratio"],
        ]),
        delimiter=",",
        header="y,velocity,shear_rate,pressure,inertial_number,stress_ratio",
        comments="",
    )
    with (run_dir / "bagnold_summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("metric", "value"))
        for name, value in (
            ("flow_depth", reference.height),
            ("solid_fraction", reference.solid_fraction),
            ("inertial_number", reference.inertial_number),
            ("stress_ratio", reference.slope_friction),
            ("mean_velocity", reference.mean_velocity),
            ("surface_velocity", reference.surface_velocity),
        ):
            writer.writerow((name, f"{value:.16e}"))
    print(f"Saved Bagnold reference: {run_dir}")


def average_run(
    run_dir: Path, parameters: SimParams, start: float, end: float, num_samples: int = 201
) -> None:
    paths = sorted((run_dir / "grid_fields").glob("step_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no grid snapshots in {run_dir / 'grid_fields'}")
    samples = []
    measurements = []
    for path in paths:
        sample = load_grid_snapshot(path)
        time = float(sample["time"])
        if start - 1.0e-9 <= time <= end + 1.0e-9:
            samples.append(sample)
            measurements.append((time, *measure_grid_snapshot(sample, parameters)))
    if not samples:
        raise ValueError(f"no grid snapshots in averaging window [{start}, {end}]")
    fields = average_grid_fields(samples)
    save_grid_fields(run_dir, fields)
    measured = np.asarray(measurements, dtype=float)
    summary = {
        "schema_version": 3,
        "method": "grid nodal mass-weighted packing; volume-equivalent depth divided by packing",
        "window_start": start,
        "window_end": end,
        "first_sample_time": float(measured[0, 0]),
        "last_sample_time": float(measured[-1, 0]),
        "sample_count": len(samples),
        "flow_depth": float(np.mean(measured[:, 1])),
        "flow_depth_std": float(np.std(measured[:, 1])),
        "solid_fraction": float(np.mean(measured[:, 2])),
        "solid_fraction_std": float(np.std(measured[:, 2])),
        "volume_equivalent_depth": float(np.mean(measured[:, 3])),
        "geometric_solid_fraction": float(np.mean(measured[:, 4])),
        "mass_fits_measured_depth": bool(np.max(measured[:, 4]) <= 1.0),
    }
    (run_dir / "steady_measurements.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    save_depth_profile_range(run_dir, samples, parameters, summary["flow_depth"])
    table = load_csv(run_dir / "steady_grid_fields.csv")
    y, velocity = grid_depth_profile(table, "velocity_x", parameters, summary["flow_depth"])
    np.savetxt(
        run_dir / "steady_velocity_profile.csv", np.column_stack((y, velocity)),
        delimiter=",", header="y,mean_vx", comments="",
    )
    save_bagnold_reference(run_dir, parameters, num_samples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--start", type=float, default=AVERAGING_START)
    parser.add_argument("--end", type=float, default=AVERAGING_END)
    parser.add_argument("--num-samples", type=int, default=201)
    args = parser.parse_args()
    if args.study in ("", ".", "..") or Path(args.study).name != args.study:
        parser.error("study must be one directory name")
    if not np.isfinite(args.start) or not np.isfinite(args.end) or args.start >= args.end:
        parser.error("averaging window requires finite --start < --end")
    if args.num_samples < 2:
        parser.error("num-samples must be at least two")
    study_dir = Path(__file__).resolve().parent / "output" / args.study
    cases, parameters = load_study_cases(study_dir)
    for case in cases:
        average_run(
            case["directory"], parameters[case["name"]],
            args.start, args.end, args.num_samples,
        )


if __name__ == "__main__":
    main()
