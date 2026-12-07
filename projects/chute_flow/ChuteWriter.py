"""Output handling for granular chute-flow simulations."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from SimParams import SimParams

import hydraxmpm as hdx


DEBUG_FIELDS = (
    "step", "time", "y_min", "y_max", "vy_rms", "volume_depth",
    "max_abs_volume_change", "bottom_row_mean_volume_ratio",
    "max_streamwise_gap_cv", "p95_streamwise_gap_cv", "max_gap_cv_row_y",
    "max_row_y_std", "original_row_crossings", "max_particles_per_cell",
    "nonpositive_mean_normal_stress", "nonpositive_mean_normal_stress_nonbasal",
    "newton_raw_pressure_min", "newton_raw_pressure_nonpositive",
    "newton_raw_pressure_nonpositive_nonbasal", "min_positive_nodal_mass",
    "nodes_below_mass_cutoff", "mean_cutoff_shape_weight",
    "max_cutoff_shape_weight",
)

WALL_REACTION_FIELDS = (
    "step", "time", "interval_s", "component",
    "instant_p2g_N", "instant_stress_N", "instant_gravity_N",
    "instant_total_N", "instant_closure_N", "instant_constrained_mass_kg",
    "interval_p2g_N", "interval_stress_N", "interval_gravity_N",
    "interval_total_N", "interval_closure_N", "interval_constrained_mass_kg",
)


class ChuteWriter:
    """Validate and save simulation output at each output stride."""

    def __init__(
        self,
        params: SimParams,
        run_dir: Path,
        solver,
        write_vtk: bool = False,
    ):
        self.params = params
        self.run_dir = Path(run_dir)
        self.solver = solver
        coupling = next(
            c for c in solver.couplings if c.p_idx == 0 and not c.skip_mpm_logic
        )
        self.shape_map = coupling.shape_map
        self.grid_domain = solver.grid_domains[coupling.g_idx]
        if (
            len(solver.forces) != 3
            or not isinstance(solver.forces[0], hdx.Gravity)
            or not solver.forces[0].is_apply_on_grid
            or not isinstance(solver.forces[1], hdx.DirichletNodes)
            or solver.forces[1].components != (True, False)
            or not isinstance(solver.forces[2], hdx.DirichletNodes)
            or solver.forces[2].components != (False, True)
        ):
            raise ValueError("wall reaction split requires grid gravity followed by x and y wall constraints")
        self.visualizer = None
        if write_vtk:
            if hdx.VTKVisualizer is None:
                raise RuntimeError("VTK output requested but PyVista is unavailable")
            self.visualizer = hdx.VTKVisualizer(output_dir=str(self.run_dir))
            self.visualizer.log_static_domain(
                origin=params.origin,
                end=params.end,
                cell_size=params.cell_size,
            )
        self.previous_time = 0.0
        self.previous_mean_vx = 0.0
        self.previous_reaction_impulse_x = 0.0
        self.velocity_history_path = self.run_dir / "mean_velocity.csv"
        self.debug_history_path = self.run_dir / "debug_diagnostics.csv"
        self.wall_reaction_path = self.run_dir / "wall_reaction_terms.csv"
        self.grid_fields_dir = self.run_dir / "grid_fields"
        self.previous_wall_integrals = {}
        # ChuteSetup uses the grid-builder and USLAFLIP defaults.
        self.grid_padding = 3
        self.grid_mass_cutoff = 1.0e-7

    def write_config(self) -> None:
        data = asdict(self.params)
        (self.run_dir / "config.json").write_text(
            json.dumps(data, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        self.velocity_history_path.write_text(
            "time,mean_speed,mean_vx,mean_acceleration_x,basal_reaction_x,"
            "downslope_weight,momentum_residual_x\n",
            encoding="utf-8",
        )
        with self.debug_history_path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(DEBUG_FIELDS)
        with self.wall_reaction_path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(WALL_REACTION_FIELDS)

    def write_manifest(self, *, status: str, state) -> None:
        data = {
            "schema_version": 1,
            "status": status,
            "last_step": int(state.step),
            "last_time": float(state.time),
            "output": {
                "history": "mean_velocity.csv",
                "debug_history": "debug_diagnostics.csv",
                "wall_reaction_terms": "wall_reaction_terms.csv",
                "snapshots": "particle_states",
                "grid_fields": "grid_fields",
            },
        }
        (self.run_dir / "manifest.json").write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8"
        )

    def write(self, state, *, stage: str) -> None:
        """Validate, record, and save one simulation output state."""
        step = int(state.step)
        time = float(state.time)
        mp = state.world.material_points[0]
        arrays_finite = (
            jnp.all(jnp.isfinite(mp.position_stack))
            & jnp.all(jnp.isfinite(mp.velocity_stack))
            & jnp.all(jnp.isfinite(mp.stress_stack))
            & jnp.all(jnp.isfinite(mp.mass_stack))
            & jnp.all(jnp.isfinite(mp.density_stack))
            & jnp.all(mp.mass_stack > 0)
            & jnp.all(mp.density_stack > 0)
        )
        if not bool(arrays_finite):
            raise FloatingPointError(f"non-finite particle state at step {step}")

        total_mass = jnp.sum(mp.mass_stack)
        speed = float(
            jnp.sum(mp.mass_stack * jnp.linalg.norm(mp.velocity_stack, axis=1))
            / total_mass
        )
        mean_vx = float(
            jnp.sum(mp.mass_stack * mp.velocity_stack[:, 0]) / total_mass
        )
        interval = time - self.previous_time
        mean_acceleration_x = (mean_vx - self.previous_mean_vx) / interval if interval else 0.0
        reaction_impulse_x = sum(
            float(np.asarray(force_state.reaction_impulse)[0])
            for force_state in state.mechanics.forces
            if hasattr(force_state, "reaction_impulse")
        )
        basal_reaction_x = (
            reaction_impulse_x - self.previous_reaction_impulse_x
        ) / interval if interval else 0.0
        downslope_weight = float(total_mass) * float(self.params.gravity[0])
        momentum_residual_x = (
            float(total_mass) * mean_acceleration_x
            - downslope_weight
            - basal_reaction_x
        )
        with self.velocity_history_path.open("a", encoding="utf-8") as stream:
            stream.write(
                f"{time:.16e},{speed:.16e},{mean_vx:.16e},"
                f"{mean_acceleration_x:.16e},{basal_reaction_x:.16e},"
                f"{downslope_weight:.16e},{momentum_residual_x:.16e}\n"
            )
        self._write_wall_reaction_terms(state, step, time, interval)
        self.previous_time = time
        self.previous_mean_vx = mean_vx
        self.previous_reaction_impulse_x = reaction_impulse_x

        self._write_debug_diagnostics(mp, step, time)
        self._save_particle_state(mp, state.mechanics.solvers[0], step, time, stage)
        self._save_grid_fields(mp, step, time, stage)
        self.write_manifest(status="running", state=state)
        if self.visualizer is not None:
            self.visualizer.log_particles(
                mp,
                label="material_points",
                property_name=["velocity_stack", "pressure_stack"],
                time=time,
                step=step,
            )

        min_y = float(jnp.min(mp.position_stack[:, 1]))
        max_y = float(jnp.max(mp.position_stack[:, 1]))
        print(
            f"step={step:05d}, t={time:.4f}, "
            f"mean_vx={mean_vx:.4e}, mean_speed={speed:.4e}, "
            f"y=[{min_y:.4f}, {max_y:.4f}]",
            flush=True,
        )

    def _write_wall_reaction_terms(self, state, step: int, time: float, interval: float) -> None:
        """Record exact last-step and output-interval wall reaction contributions.

        The constraint state samples P2G momentum and grid force before either
        is clamped. In this chute, grid force comprises only stress and constant
        nodal gravity, so the latter is -g times constrained nodal mass.
        """
        gravity = np.asarray(state.mechanics.forces[0].gravity)
        rows = []
        names = (
            "reaction_impulse", "reaction_momentum_impulse",
            "reaction_grid_force_impulse", "constrained_mass_time_integral",
        )
        for force_idx, component, label in ((1, 0, "x"), (2, 1, "y")):
            force_state = state.mechanics.forces[force_idx]
            current = {
                name: float(np.asarray(getattr(force_state, name))[component])
                for name in names
            }
            previous = self.previous_wall_integrals.get(
                force_idx, {name: 0.0 for name in names}
            )
            instant_total = float(np.asarray(force_state.reaction_force)[component])
            instant_p2g = float(np.asarray(force_state.reaction_momentum_force)[component])
            instant_grid = float(np.asarray(force_state.reaction_grid_force)[component])
            instant_mass = float(np.asarray(force_state.constrained_mass)[component])
            instant_gravity = -float(gravity[component]) * instant_mass
            instant_stress = instant_grid - instant_gravity

            if interval:
                average = {
                    name: (current[name] - previous[name]) / interval
                    for name in names
                }
            else:
                average = {name: 0.0 for name in names}
            interval_total = average["reaction_impulse"]
            interval_p2g = average["reaction_momentum_impulse"]
            interval_grid = average["reaction_grid_force_impulse"]
            interval_mass = average["constrained_mass_time_integral"]
            interval_gravity = -float(gravity[component]) * interval_mass
            interval_stress = interval_grid - interval_gravity

            rows.append((
                step, time, interval, label,
                instant_p2g, instant_stress, instant_gravity, instant_total,
                instant_total - instant_p2g - instant_grid, instant_mass,
                interval_p2g, interval_stress, interval_gravity, interval_total,
                interval_total - interval_p2g - interval_grid, interval_mass,
            ))
            self.previous_wall_integrals[force_idx] = current
        with self.wall_reaction_path.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows(rows)

    def _write_debug_diagnostics(self, mp, step: int, time: float) -> None:
        """Record particle disorder and reconstructed grid-mass support."""
        position = np.asarray(mp.position_stack)
        velocity = np.asarray(mp.velocity_stack)
        mass = np.asarray(mp.mass_stack)
        volume = np.asarray(mp.volume_stack)
        volume_ref = np.asarray(mp.volume_ref_stack)
        density = mass / volume
        stress = np.asarray(mp.stress_stack)
        width = self.params.periodic_x_max - self.params.periodic_x_min
        nx = round(width / self.params.particle_spacing)
        ny = round(self.params.fill_depth / self.params.particle_spacing)
        if position.shape[0] != nx * ny:
            raise ValueError("debug row diagnostics require the original chute particle lattice")

        x = np.mod(position[:, 0] - self.params.periodic_x_min, width).reshape(ny, nx)
        y = position[:, 1].reshape(ny, nx)
        sorted_x = np.sort(x, axis=1)
        gaps = np.diff(np.concatenate((sorted_x, sorted_x[:, :1] + width), axis=1), axis=1)
        gap_cv = np.std(gaps, axis=1) / np.mean(gaps, axis=1)
        max_gap_row = int(np.argmax(gap_cv))
        volume_ratio = volume / (self.params.cell_size**2 / self.params.ppc)
        mean_normal_stress = np.trace(stress, axis1=1, axis2=2) / 3.0
        nonpositive_stress = mean_normal_stress <= 0.0

        if self.params.model == "newtonfluid":
            density_ref = mass / volume_ref
            raw_pressure = self.params.material.bulk_modulus * (
                (density / density_ref) ** self.params.material.newton_beta - 1.0
            )
            raw_pressure_min = float(np.min(raw_pressure))
            raw_nonpositive = raw_pressure <= 0.0
            raw_nonpositive_count = int(np.count_nonzero(raw_nonpositive))
            raw_nonpositive_nonbasal = int(np.count_nonzero(raw_nonpositive[nx:]))
        else:
            raw_pressure_min = float("nan")
            raw_nonpositive_count = -1
            raw_nonpositive_nonbasal = -1

        cell_x = np.floor(x.ravel() / self.params.cell_size).astype(int)
        cell_y = np.floor((position[:, 1] - self.params.base_y) / self.params.cell_size).astype(int)
        nx_cells = round(width / self.params.cell_size)
        ny_cells = round(self.params.fill_depth / self.params.cell_size)
        cell_x %= nx_cells
        inside = (cell_y >= 0) & (cell_y < ny_cells)
        occupancy = np.bincount(
            cell_x[inside] * ny_cells + cell_y[inside],
            minlength=nx_cells * ny_cells,
        )
        min_node_mass, low_mass_nodes, mean_cutoff_weight, max_cutoff_weight = (
            self._nodal_mass_diagnostics(position, mass)
        )
        values = (
            step, time, float(np.min(y)), float(np.max(y)),
            float(np.sqrt(np.mean(velocity[:, 1] ** 2))),
            float(np.sum(volume) / width),
            float(np.max(np.abs(volume_ratio - 1.0))),
            float(np.mean(volume_ratio[:nx])),
            float(np.max(gap_cv)), float(np.percentile(gap_cv, 95)),
            float(np.mean(y[max_gap_row])), float(np.max(np.std(y, axis=1))),
            int(np.count_nonzero(np.diff(y, axis=0) <= 0.0)),
            int(np.max(occupancy)),
            int(np.count_nonzero(nonpositive_stress)),
            int(np.count_nonzero(nonpositive_stress[nx:])),
            raw_pressure_min, raw_nonpositive_count, raw_nonpositive_nonbasal,
            min_node_mass, low_mass_nodes, mean_cutoff_weight, max_cutoff_weight,
        )
        with self.debug_history_path.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(values)

    def _nodal_mass_diagnostics(self, position, mass):
        """Rebuild P2G masses at the output position for cutoff checks."""
        dx = self.params.cell_size
        width = self.params.periodic_x_max - self.params.periodic_x_min
        nx = round(width / dx)
        ny = round(self.params.domain_height / dx) + 2 * self.grid_padding + 1
        x = np.mod(position[:, 0] - self.params.periodic_x_min, width) / dx
        y = (position[:, 1] - self.params.base_y + self.grid_padding * dx) / dx
        if self.params.shapefunction == "cubic":
            base_x = np.floor(x).astype(int)
            base_y = np.floor(y).astype(int)
            offsets = (-1, 0, 1, 2)

            def weight(distance):
                d = np.abs(distance)
                return np.where(
                    d < 1.0,
                    0.5 * d**3 - d**2 + 2.0 / 3.0,
                    np.where(d < 2.0, ((2.0 - d) ** 3) / 6.0, 0.0),
                )
        else:
            base_x = np.floor(x - 0.5).astype(int)
            base_y = np.floor(y - 0.5).astype(int)
            offsets = (0, 1, 2)

            def weight(distance):
                distance = np.abs(distance)
                return np.where(
                    distance < 0.5,
                    0.75 - distance**2,
                    np.where(distance < 1.5, 0.5 * (1.5 - distance) ** 2, 0.0),
                )

        node_mass = np.zeros((nx, ny), dtype=np.float64)
        interactions = []

        for ix in offsets:
            node_x = base_x + ix
            wx = weight(x - node_x)
            for iy in offsets:
                node_y = base_y + iy
                valid = (node_y >= 0) & (node_y < ny)
                shape = wx * weight(y - node_y) * valid
                node_hash_x = node_x % nx
                node_hash_y = np.clip(node_y, 0, ny - 1)
                np.add.at(node_mass, (node_hash_x, node_hash_y), mass * shape)
                interactions.append((node_hash_x, node_hash_y, shape))

        positive = node_mass[node_mass > 0.0]
        min_positive = float(np.min(positive)) if positive.size else float("nan")
        low_mass_nodes = int(np.count_nonzero((node_mass > 0.0) & (node_mass <= self.grid_mass_cutoff)))
        cutoff_weight = np.zeros(position.shape[0], dtype=np.float64)
        for node_x, node_y, shape in interactions:
            cutoff_weight += shape * (node_mass[node_x, node_y] <= self.grid_mass_cutoff)
        return (
            min_positive,
            low_mass_nodes,
            float(np.mean(cutoff_weight)),
            float(np.max(cutoff_weight)),
        )

    def _save_particle_state(self, mp, solver_state, step: int, time: float, stage: str) -> None:
        """Write one raw particle snapshot for independent analysis."""
        snapshot_dir = self.run_dir / "particle_states"
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(solver_state, "Bp_stack"):
            bp = np.asarray(solver_state.Bp_stack)
            bp_trace = np.trace(bp, axis1=1, axis2=2)
        else:
            bp = np.full((mp.num_points, 3, 3), np.nan)
            bp_trace = np.full(mp.num_points, np.nan)
        np.savez_compressed(
            snapshot_dir / f"step_{step:08d}.npz",
            step=np.asarray(step),
            time=np.asarray(time),
            stage=np.asarray(stage),
            position=np.asarray(mp.position_stack),
            velocity=np.asarray(mp.velocity_stack),
            mass=np.asarray(mp.mass_stack),
            volume=np.asarray(mp.volume_stack),
            density=np.asarray(mp.density_stack),
            stress=np.asarray(mp.stress_stack),
            volume_ref=np.asarray(mp.volume_ref_stack),
            jacobian_inc=(
                np.linalg.det(np.asarray(mp.F_inc_stack))
                if step > 0 else np.full(mp.num_points, np.nan)
            ),
            Bp_trace=bp_trace,
            Bp=bp,
        )

    def _save_grid_fields(self, mp, step: int, time: float, stage: str) -> None:
        """Save mass-weighted grid velocity, stress, and solid volume fraction."""
        domain = self.grid_domain
        cache = self.shape_map.compute(
            mp.position_stack,
            origin=domain.origin,
            grid_size=domain.grid_size,
            inv_cell_size=domain._inv_cell_size,
        )
        nodal_mass = self.shape_map.scatter_to_grid(
            cache,
            jnp.ones_like(mp.mass_stack),
            mp.mass_stack,
            domain.num_cells,
            normalize=False,
        )
        nodal_stress = self.shape_map.scatter_to_grid(
            cache,
            mp.stress_stack,
            mp.mass_stack,
            domain.num_cells,
        )
        nodal_velocity = self.shape_map.scatter_to_grid(
            cache,
            mp.velocity_stack,
            mp.mass_stack,
            domain.num_cells,
        )
        nodal_volume_fraction = self.shape_map.scatter_to_grid(
            cache,
            mp.density_stack / self.params.material.grain_density,
            mp.mass_stack,
            domain.num_cells,
        )
        position = np.asarray(domain.position_stack)
        physical_node = (
            (position[:, 0] >= self.params.periodic_x_min)
            & (position[:, 0] < self.params.periodic_x_max)
            & (position[:, 1] >= self.params.base_y)
            & (position[:, 1] < self.params.base_y + self.params.domain_height)
        )
        mass = np.asarray(nodal_mass)
        supported = physical_node & (mass > 1.0e-9)
        stress = np.asarray(nodal_stress)
        velocity = np.asarray(nodal_velocity)
        self.grid_fields_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.grid_fields_dir / f"step_{step:08d}.npz",
            step=np.asarray(step),
            time=np.asarray(time),
            stage=np.asarray(stage),
            position=position,
            physical_node=physical_node,
            nodal_mass=mass,
            supported=supported,
            stress=np.where(supported[:, None, None], stress, np.nan),
            velocity=np.where(supported[:, None], velocity, np.nan),
            volume_fraction=np.where(supported, np.asarray(nodal_volume_fraction), np.nan),
            shapefunction=np.asarray(self.shape_map.shapefunction),
        )
