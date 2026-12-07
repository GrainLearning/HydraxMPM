"""Save raw oedometric particle states, stress history, and optional VTK."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import jax.numpy as jnp
import numpy as np

import hydraxmpm as hdx
from OedSetup import BuiltSimulation
from SimParams import SimParams


class OedWriter:
    def __init__(
        self,
        params: SimParams,
        built: BuiltSimulation,
        run_dir: Path,
        *,
        write_vtk: bool = False,
    ):
        self.params = params
        self.built = built
        self.run_dir = Path(run_dir)
        self.write_vtk = write_vtk
        solver = built.solver
        coupling = next(
            c for c in solver.couplings if c.p_idx == 0 and not c.skip_mpm_logic
        )
        self.shape_map = coupling.shape_map
        self.grid_domain = solver.grid_domains[coupling.g_idx]
        self.snapshot_dir = self.run_dir / "particle_states"
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

        self.visualizer = None
        if self.write_vtk:
            if hdx.VTKVisualizer is None:
                raise RuntimeError(
                    "VTK output requires PyVista; use the project's full environment"
                )
            self.visualizer = hdx.VTKVisualizer(output_dir=str(self.run_dir / "vtk"))
            self.visualizer.log_static_domain(
                origin=(0.0, 0.0, 0.0),
                end=(params.width, params.width, params.height),
                cell_size=params.cell_size,
            )

        self.history_path = self.run_dir / "history.csv"
        self.history_path.write_text(
            "step,time,engineering_axial_strain,platen_z,platen_reaction_z,"
            "mean_sigma_zz,mean_sigma_xx,mean_sigma_yy,mean_density\n",
            encoding="utf-8",
        )

    def write_config(self, build_metadata: dict | None = None) -> None:
        data = asdict(self.params)
        data["material"] = {
            name: getattr(self.params.material, name)
            for name in self.params.material.__dataclass_fields__
        }
        data["build"] = build_metadata or {}
        (self.run_dir / "config.json").write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8"
        )

    def write_manifest(self, *, status: str, state) -> None:
        data = {
            "schema_version": 1,
            "status": status,
            "last_step": int(state.step),
            "last_time": float(state.time),
        }
        (self.run_dir / "manifest.json").write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8"
        )

    def write(self, state, *, stage: str) -> None:
        del stage
        params = self.params
        built = self.built
        step = int(state.step)
        time = float(state.time)
        mp = state.world.material_points[0]
        if not bool(
            jnp.all(jnp.isfinite(mp.position_stack))
            & jnp.all(jnp.isfinite(mp.velocity_stack))
            & jnp.all(jnp.isfinite(mp.stress_stack))
            & jnp.all(jnp.isfinite(mp.density_stack))
        ):
            raise FloatingPointError(f"non-finite state at step {step}")

        position = np.asarray(mp.position_stack)
        if (
            np.min(position[:, 2]) < -params.cell_size
            or np.max(position[:, 2]) > params.height + params.cell_size
        ):
            raise ValueError(f"particles left the vertical grid at step {step}")
        if params.cross_section == "cylinder":
            radius = params.width / 2.0
            radial_distance = np.hypot(position[:, 0] - radius, position[:, 1] - radius)
            if np.max(radial_distance) > radius + params.cell_size:
                raise ValueError(
                    f"particles left the cylindrical specimen at step {step}"
                )

        stress = np.asarray(mp.stress_stack)
        density = np.asarray(mp.density_stack)
        platen_z = float(
            np.asarray(state.world.sdfs[built.platen_sdf_index].center_of_mass)[2]
        )
        reaction_z = float(
            np.asarray(state.mechanics.forces[built.platen_force_index].reaction_force)[
                2
            ]
        )
        strain = (params.height - platen_z) / params.height
        with self.history_path.open("a", encoding="utf-8") as stream:
            stream.write(
                f"{step},{time:.16e},{strain:.16e},{platen_z:.16e},{reaction_z:.16e},"
                f"{np.mean(stress[:, 2, 2]):.16e},{np.mean(stress[:, 0, 0]):.16e},"
                f"{np.mean(stress[:, 1, 1]):.16e},{np.mean(density):.16e}\n"
            )
        np.savez_compressed(
            self.snapshot_dir / f"step_{step:08d}.npz",
            step=step,
            time=time,
            position=position,
            velocity=np.asarray(mp.velocity_stack),
            mass=np.asarray(mp.mass_stack),
            volume=np.asarray(mp.volume_stack),
            density=density,
            stress=stress,
        )

        if self.visualizer is not None:
            import pyvista as pv

            domain = self.grid_domain
            cache = self.shape_map.compute(
                mp.position_stack,
                origin=domain.origin,
                grid_size=domain.grid_size,
                inv_cell_size=domain._inv_cell_size,
            )
            nodal_pressure = self.shape_map.scatter_to_grid(
                cache, mp.pressure_stack, mp.mass_stack, domain.num_cells
            )
            pressure_smoothed = np.zeros(mp.num_points, dtype=float)
            np.add.at(
                pressure_smoothed,
                np.asarray(cache.point_ids),
                np.asarray(cache.shape_vals)
                * np.asarray(nodal_pressure)[np.asarray(cache.node_hashes)],
            )
            self.visualizer.log_particles(
                mp,
                label="material_points",
                property_name=("velocity_stack", "pressure_stack"),
                time=time,
                step=step,
            )
            particle_vtk = (
                self.run_dir / "vtk" / "material_points" / f"step_{step:05d}.vtp"
            )
            cloud = pv.read(particle_vtk)
            cloud.point_data["pressure_smoothed"] = pressure_smoothed
            cloud.save(particle_vtk)
            self.visualizer.log_sdf(
                sdf_logic=built.solver.sdf_logics[built.platen_sdf_index],
                sdf_state=state.world.sdfs[built.platen_sdf_index],
                start=(0.0, 0.0, 0.0),
                end=(params.width, params.width, params.height),
                resolution=40,
                label="platen",
                step=step,
                time=time,
            )
            if built.wall_sdf_index is not None:
                self.visualizer.log_sdf(
                    sdf_logic=built.solver.sdf_logics[built.wall_sdf_index],
                    sdf_state=state.world.sdfs[built.wall_sdf_index],
                    start=(-params.cell_size, -params.cell_size, 0.0),
                    end=(
                        params.width + params.cell_size,
                        params.width + params.cell_size,
                        params.height,
                    ),
                    resolution=40,
                    label="cylinder_wall",
                    step=step,
                    time=time,
                )

        print(
            f"step={step}, t={time:.5f}, axial_strain={strain:.5f}, "
            f"platen_reaction_z={reaction_z:.4e}",
            flush=True,
        )
