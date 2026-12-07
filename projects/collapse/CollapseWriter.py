"""Persist one granular-collapse run and its raw material-point states."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import hydraxmpm as hdx

from CollapseSetup import BuiltSimulation
from SimParams import SimParams


class CollapseWriter:
    def __init__(self, params: SimParams, built: BuiltSimulation, run_dir: Path, *, write_vtk: bool = False):
        self.params = params
        self.built = built
        self.run_dir = Path(run_dir)
        self.snapshots_dir = self.run_dir / "particle_states"
        self.history_path = self.run_dir / "global_history.csv"
        self.visualizer = None
        if write_vtk:
            if hdx.VTKVisualizer is None:
                raise RuntimeError("VTK output requires PyVista; use the project's full environment")
            self.visualizer = hdx.VTKVisualizer(output_dir=str(self.run_dir / "vtk"))
            self.visualizer.log_static_domain(
                origin=params.origin, end=params.end, cell_size=params.cell_size
            )

    def write_config(self, build_metadata: dict | None = None) -> None:
        data = asdict(self.params)
        data["build"] = build_metadata or {}
        (self.run_dir / "config.json").write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8"
        )
        self.history_path.write_text(
            "step,time,stage,center_of_mass_x,center_of_mass_y,runout_distance,height,total_mass,kinetic_energy\n",
            encoding="utf-8",
        )

    def write_manifest(self, *, status: str, state) -> None:
        data = {
            "schema_version": 1,
            "status": status,
            "last_step": int(state.step),
            "last_time": float(state.time),
            "output": {"history": self.history_path.name, "snapshots": self.snapshots_dir.name,
                       "vtk": "vtk" if self.visualizer is not None else None},
        }
        (self.run_dir / "manifest.json").write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8"
        )

    def write(self, state, *, stage: str) -> None:
        mp = state.world.material_points[0]
        position = np.asarray(mp.position_stack)
        velocity = np.asarray(mp.velocity_stack)
        mass = np.asarray(mp.mass_stack)
        density = np.asarray(mp.density_stack)
        volume = np.asarray(mp.volume_stack)
        stress = np.asarray(mp.stress_stack)
        if not all(np.all(np.isfinite(array)) for array in (position, velocity, mass, volume, density, stress)):
            raise FloatingPointError(f"non-finite collapse state at step {int(state.step)}")
        if np.any(mass <= 0.0) or np.any(volume <= 0.0) or np.any(density <= 0.0):
            raise FloatingPointError(f"non-positive particle mass, volume, or density at step {int(state.step)}")
        if np.any(position < np.asarray(self.params.origin, dtype=np.float32) - self.params.cell_size) or np.any(
            position > np.asarray(self.params.end, dtype=np.float32) + self.params.cell_size
        ):
            raise ValueError(f"particles left the grid at step {int(state.step)}")
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.snapshots_dir / f"step_{int(state.step):08d}.npz",
            step=np.asarray(state.step),
            time=np.asarray(state.time),
            stage=np.asarray(stage),
            position=position,
            velocity=velocity,
            mass=mass,
            volume=volume,
            density=density,
            stress=stress,
        )
        center = np.average(position, axis=0, weights=mass)
        extent = np.max(position, axis=0) - np.min(position, axis=0)
        total_mass = np.sum(mass)
        kinetic_energy = 0.5 * np.sum(mass * np.sum(velocity**2, axis=1))
        with self.history_path.open("a", encoding="utf-8") as stream:
            stream.write(
                f"{int(state.step)},{float(state.time):.16e},{stage},"
                f"{center[0]:.16e},{center[1]:.16e},{extent[0]:.16e},{extent[1]:.16e},"
                f"{total_mass:.16e},{kinetic_energy:.16e}\n"
            )
        self.write_manifest(status="running", state=state)
        if self.visualizer is not None:
            self.visualizer.log_particles(
                mp, label="material_points",
                property_name=("velocity_stack", "pressure_stack", "density_stack"),
                time=float(state.time), step=int(state.step),
            )
