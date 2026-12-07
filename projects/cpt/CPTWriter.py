"""Save raw CPT states and the probe contact reaction."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict

import equinox as eqx
from pathlib import Path

import numpy as np
import hydraxmpm as hdx


FIELDS = ("step", "time_s", "probe_displacement_m", "tip_y_m", "reaction_y_N",
          "tip_reaction_y_N", "sleeve_reaction_y_N",
          "average_probe_pressure_Pa", "total_mass_kg", "kinetic_energy_J")


class CPTWriter:
    def __init__(self, params, built, run_dir: Path, *, write_vtk: bool = False):
        self.params = params
        self.built = built
        self.run_dir = Path(run_dir)
        self.write_vtk = write_vtk
        self.probe_sdf_index = built.probe_sdf_index
        self.probe_force_index = built.probe_force_index
        self.probe_sdf_logic = built.solver.sdf_logics[built.probe_sdf_index]
        solver = built.solver
        coupling = next(c for c in solver.couplings
                        if c.p_idx == 0 and not c.skip_mpm_logic)
        self.shape_map = coupling.shape_map
        self.grid_domain = solver.grid_domains[coupling.g_idx]
        self.snapshot_dir = self.run_dir / "particle_states"
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        with (self.run_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=FIELDS).writeheader()
        self.visualizer = None
        if self.write_vtk:
            self.visualizer = hdx.VTKVisualizer(output_dir=str(self.run_dir / "vtk"))
            self.visualizer.log_static_domain(
                origin=(params.lateral_origin, 0., params.lateral_origin),
                end=(params.chamber_width, params.domain_height, params.chamber_width),
                cell_size=params.cell_size,
            )

    def write_config(self, build_metadata: dict | None = None) -> None:
        data = asdict(self.params)
        data["material"] = {
            name: getattr(self.params.material, name)
            for name in self.params.material.__dataclass_fields__
        }
        data["build"] = build_metadata or {}
        (self.run_dir / "config.json").write_text(
            json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def write_manifest(self, *, status: str, state) -> None:
        data = {
            "schema_version": 1,
            "status": status,
            "last_step": int(state.step),
            "last_time": float(state.time),
            "snapshot_schema": "particle_states/step_*.npz",
            "history_schema": "history.csv",
        }
        (self.run_dir / "manifest.json").write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8"
        )

    def write_checkpoint(self, state, *, name: str) -> None:
        checkpoint_dir = self.run_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        eqx.tree_serialise_leaves(checkpoint_dir / f"{name}.eqx", state)

    def write(self, state, *, stage: str):
        c = self.params
        mp = state.world.material_points[0]
        arrays = {
            "position": np.asarray(mp.position_stack),
            "velocity": np.asarray(mp.velocity_stack),
            "mass": np.asarray(mp.mass_stack),
            "volume": np.asarray(mp.volume_stack),
            "stress": np.asarray(mp.stress_stack),
            "density": np.asarray(mp.density_stack),
        }
        step = int(state.step)
        if not all(np.all(np.isfinite(array)) for array in arrays.values()):
            raise FloatingPointError(f"non-finite particle state at step {step}")
        if np.any(arrays["mass"] <= 0) or np.any(arrays["volume"] <= 0):
            raise ValueError(f"non-positive mass or volume at step {step}")
        if np.any(arrays["position"] < -c.cell_size) or np.any(
            arrays["position"] > np.array((c.chamber_width, c.domain_height,
                                           c.chamber_width)) + c.cell_size
        ):
            raise ValueError(f"particles left the grid at step {step}")
        tip_y = float(np.asarray(state.world.sdfs[self.probe_sdf_index].center_of_mass)[1])
        probe_force = state.mechanics.forces[self.probe_force_index]
        reaction_y = float(np.asarray(probe_force.reaction_force)[1])
        tip_reaction_y = float(np.asarray(probe_force.tip_reaction_force)[1])
        sleeve_reaction_y = float(np.asarray(probe_force.sleeve_reaction_force)[1])
        displacement = c.soil_height + c.initial_tip_gap - tip_y
        area = np.pi * c.cone_radius**2
        row = {
            "step": step,
            "time_s": float(state.time),
            "probe_displacement_m": displacement,
            "tip_y_m": tip_y,
            "reaction_y_N": reaction_y,
            "tip_reaction_y_N": tip_reaction_y,
            "sleeve_reaction_y_N": sleeve_reaction_y,
            # Total axial probe reaction includes cone and shaft contact.
            "average_probe_pressure_Pa": reaction_y / area,
            "total_mass_kg": float(np.sum(arrays["mass"])),
            "kinetic_energy_J": float(0.5 * np.sum(
                arrays["mass"] * np.sum(arrays["velocity"]**2, axis=1))),
        }
        with (self.run_dir / "history.csv").open("a", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=FIELDS).writerow(row)
        np.savez_compressed(
            self.snapshot_dir / f"step_{step:08d}.npz",
            step=step, time=row["time_s"], stage=stage, **arrays,
        )
        if self.visualizer is not None:
            import pyvista as pv

            domain = self.grid_domain
            cache = self.shape_map.compute(
                mp.position_stack, origin=domain.origin,
                grid_size=domain.grid_size,
                inv_cell_size=domain._inv_cell_size,
            )
            nodal_pressure = self.shape_map.scatter_to_grid(
                cache, mp.pressure_stack, mp.mass_stack, domain.num_cells,
            )
            pressure_smoothed = np.zeros(mp.num_points, dtype=float)
            np.add.at(pressure_smoothed, np.asarray(cache.point_ids),
                      np.asarray(cache.shape_vals) *
                      np.asarray(nodal_pressure)[np.asarray(cache.node_hashes)])
            self.visualizer.log_particles(
                mp, label="material_points",
                property_name=("velocity_stack", "pressure_stack"),
                time=row["time_s"], step=step,
            )
            particle_vtk = (self.run_dir / "vtk" / "material_points" /
                            f"step_{step:05d}.vtp")
            cloud = pv.read(particle_vtk)
            cloud.point_data["pressure_smoothed"] = pressure_smoothed
            cloud.save(particle_vtk)
            self.visualizer.log_sdf(
                sdf_logic=self.probe_sdf_logic,
                sdf_state=state.world.sdfs[self.probe_sdf_index],
                start=(0., 0., 0.),
                end=(c.chamber_width, c.domain_height, c.chamber_width),
                resolution=60, label="probe", step=step, time=row["time_s"],
            )
        self.write_manifest(status="running", state=state)
        print(f"step={step}, displacement={displacement:.5f} m, "
              f"reaction_y={reaction_y:.4e} N", flush=True)
