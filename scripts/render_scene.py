"""Render a HydraxMPM VTK time series as an animated GIF using PyVista.

Run directly with ``python scripts/render_scene.py /path/to/output/vtk``, or
use the repository command ``just render /path/to/output/vtk``.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Force headless rendering before importing pyvista
os.environ["PYVISTA_OFF_SCREEN"] = "true"

import pyvista as pv

@dataclass(frozen=True)
class RenderSceneConfig:
    """Input, scalar, camera, and display parameters for the GIF renderer."""

    input_dir: str | Path | None = None
    variable: str = "velocity_stack"
    v_min: float | None = None
    v_max: float | None = None
    output_gif: str | Path | None = None
    fps: int = 15
    cmap: str = "turbo"
    point_size: int = 5
    show_time: bool = True
    view_3d: bool = False
    show_sdfs: bool = False
    domain_start: tuple[float, float] | None = None
    domain_end: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not self.variable:
            raise ValueError("variable must not be empty")
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        if self.point_size <= 0:
            raise ValueError("point_size must be positive")
        for name in ("v_min", "v_max"):
            value = getattr(self, name)
            if value is not None and not np.isfinite(value):
                raise ValueError(f"{name} must be finite when provided")
        if (self.domain_start is None) != (self.domain_end is None):
            raise ValueError("domain_start and domain_end must be provided together")
        if self.domain_start is not None and self.domain_end is not None:
            start = np.asarray(self.domain_start, dtype=float)
            end = np.asarray(self.domain_end, dtype=float)
            if start.shape != (2,) or end.shape != (2,):
                raise ValueError("domain_start and domain_end must be two-dimensional")
            if not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)):
                raise ValueError("domain bounds must be finite")
            if np.any(end <= start):
                raise ValueError("each domain_end coordinate must exceed domain_start")


try:
    pv.start_xvfb()
except Exception:
    pass

pv.OFF_SCREEN = True


def extract_time(mesh: pv.PolyData) -> float | None:
    """Extracts TimeValue saved by VTKVisualizer."""
    if "TimeValue" in mesh.field_data:
        return float(mesh.field_data["TimeValue"][0])
    if "time" in mesh.field_data:
        return float(mesh.field_data["time"][0])
    return None


def extract_step(path: Path) -> int:
    """Extract the integer step from a ``step_<step>.vtp`` filename."""
    return int(path.stem.removeprefix("step_"))


def render_simulation_to_gif(
    params: RenderSceneConfig | None = None,
) -> Path:
    """Render all saved particle frames using one validated configuration."""
    params = params or RenderSceneConfig()
    if params.input_dir is None:
        raise ValueError("input_dir is required; pass a VTK output folder")
    input_path = Path(params.input_dir).resolve()
    if not (input_path / "material_points").is_dir() and (
        input_path / "vtk" / "material_points"
    ).is_dir():
        input_path = input_path / "vtk"
    if not input_path.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_path}")

    variable = params.variable

    # 1. Discover Material Points and Colliders
    mp_dir = input_path / "material_points"
    col_dir = input_path / "colliders"

    particle_files = sorted(mp_dir.glob("step_[0-9]*.vtp"), key=extract_step)
    if not particle_files:
        raise FileNotFoundError(f"No particle files ('step_*.vtp') found in: {mp_dir}")

    print(f"Loaded {len(particle_files)} frames from: {input_path}")

    # 2. Check variables on the first frame
    first_frame = pv.read(particle_files[0])
    available_fields = list(first_frame.point_data.keys())

    if variable not in available_fields:
        print(f"\n⚠️  Variable '{variable}' not found!")
        print(f"Available variables in .vtp: {available_fields}\n")
        # Try matching or fallback
        matches = [f for f in available_fields if f != "Radius"]
        if not matches:
            raise ValueError(
                f"No scalar or vector point fields available in {particle_files[0]}"
            )
        variable = matches[0] if matches else available_fields[0]
        print(f"Defaulting to '{variable}' instead.\n")

    # 3. Dynamic Color Range (1st to 99th percentile)
    data_sample = first_frame.point_data[variable]
    if data_sample.ndim > 1:
        data_sample = np.linalg.norm(data_sample, axis=-1)

    actual_min = float(np.percentile(data_sample, 1))
    actual_max = float(np.percentile(data_sample, 99))

    final_vmin = (
        params.v_min
        if params.v_min is not None
        else (0.0 if actual_min >= 0 else actual_min)
    )
    final_vmax = params.v_max if params.v_max is not None else actual_max

    if final_vmax <= final_vmin:
        final_vmax = final_vmin + 1.0

    clim = [final_vmin, final_vmax]
    print(f"Variable: '{variable}' | Range: [{final_vmin:.3e}, {final_vmax:.3e}]")

    # 4. Determine Output Path
    if params.output_gif is None:
        output_gif = input_path.parent / f"{input_path.name}_{variable}.gif"
    else:
        output_gif = Path(params.output_gif).resolve()

    output_gif.parent.mkdir(parents=True, exist_ok=True)

    # 5. Setup Plotter
    plotter = pv.Plotter(off_screen=True, window_size=[1280, 800])
    plotter.background_color = "white"

    # Number format for legend
    fmt = "%.1f" if (0.1 <= final_vmax < 1000) else "%.2e"

    # 6. Add Material Points Mesh (lighting=False for flat, crisp colors)
    current_mp_mesh = pv.read(particle_files[0])
    plotter.add_mesh(
        current_mp_mesh,
        scalars=variable,
        cmap=params.cmap,
        clim=clim,
        render_points_as_spheres=True,
        point_size=params.point_size,
        lighting=False,
        scalar_bar_args={
            "title": f"{variable.replace('_', ' ').title()}\n",
            "vertical": True,
            "position_x": 0.86,
            "position_y": 0.15,
            "width": 0.04,
            "height": 0.70,
            "color": "black",
            "title_font_size": 13,
            "label_font_size": 10,
            "n_labels": 6,
            "fmt": fmt,
            "shadow": False,
        },
    )

    # 7. Add the static domain outline, if the writer saved it.
    domain_file = input_path / "domain" / "bounds.vtp"
    domain_mesh = None
    if domain_file.is_file():
        domain_mesh = pv.read(domain_file)
        plotter.add_mesh(
            domain_mesh,
            color="#222222",
            line_width=2.0,
            style="wireframe",
        )

    # Legacy colliders and optional named SDF series share the particle step names.
    sdf_dirs = [col_dir] if (col_dir / particle_files[0].name).is_file() else []
    if params.show_sdfs:
        sdf_dirs.extend(
            path for path in sorted(input_path.iterdir())
            if path.is_dir() and path not in (mp_dir, col_dir, input_path / "domain")
            and (path / particle_files[0].name).is_file()
        )
    sdf_actors = {}
    for sdf_dir in sdf_dirs:
        mesh = pv.read(sdf_dir / particle_files[0].name)
        style = ({"color": "#222222", "line_width": 3.0}
                 if mesh.n_lines > 0 else
                 {"color": "lightgray", "opacity": 0.3,
                  "show_edges": True, "edge_color": "#222222"})
        sdf_actors[sdf_dir] = (plotter.add_mesh(mesh, **style), style)

    # 8. Fit the camera to the domain mesh, or to the first particle frame.
    if params.domain_start is not None and params.domain_end is not None:
        x_min, y_min = params.domain_start
        x_max, y_max = params.domain_end
        camera_bounds = (
            x_min,
            x_max,
            y_min,
            y_max,
            first_frame.bounds[4],
            first_frame.bounds[5],
        )
    elif domain_mesh is not None:
        camera_bounds = domain_mesh.bounds
    else:
        camera_bounds = first_frame.bounds
    if params.view_3d:
        plotter.view_isometric()
    else:
        plotter.view_xy()
    plotter.reset_camera(bounds=camera_bounds)
    plotter.render()

    # 9. Open GIF & Animation Loop
    plotter.open_gif(str(output_gif), fps=params.fps)
    print(f"Generating GIF -> {output_gif}")

    for i, p_file in enumerate(particle_files):
        # Update points & data
        new_mp_data = pv.read(p_file)
        current_mp_mesh.points = new_mp_data.points
        current_mp_mesh.point_data.update(new_mp_data.point_data)

        for sdf_dir, (actor, style) in list(sdf_actors.items()):
            sdf_file = sdf_dir / p_file.name
            if not sdf_file.is_file():
                raise FileNotFoundError(f"Missing SDF frame: {sdf_file}")
            if i:
                plotter.remove_actor(actor, render=False)
                sdf_actors[sdf_dir] = (plotter.add_mesh(pv.read(sdf_file), **style), style)

        # Overlay accurate simulation time from TimeValue
        if params.show_time:
            sim_time = extract_time(new_mp_data)
            if sim_time is not None:
                if sim_time < 0.01:
                    time_label = f"Time: {sim_time * 1e3:.2f} ms"
                else:
                    time_label = f"Time: {sim_time:.3f} s"

                plotter.add_text(
                    time_label,
                    position="upper_left",
                    name="sim_timer",
                    color="black",
                    font_size=13,
                    font="courier",
                )

        plotter.render()
        plotter.write_frame()

        if (i + 1) % 50 == 0 or i == len(particle_files) - 1:
            print(f"Rendered frame {i + 1}/{len(particle_files)}...")

    plotter.close()
    print(f"✓ Render complete: {output_gif}")
    return output_gif


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_dir",
        type=Path,
        help="VTK output directory containing material_points/ (or parent with vtk/)",
    )
    parser.add_argument("--var", type=str, default="velocity_stack")
    parser.add_argument("--vmin", type=float, default=None)
    parser.add_argument("--vmax", type=float, default=None)
    parser.add_argument("--cmap", type=str, default="turbo")
    parser.add_argument("--point-size", type=int, default=5)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument(
        "--domain-start",
        nargs=2,
        type=float,
        metavar=("X_MIN", "Y_MIN"),
        default=None,
    )
    parser.add_argument(
        "--domain-end",
        nargs=2,
        type=float,
        metavar=("X_MAX", "Y_MAX"),
        default=None,
    )
    parser.add_argument("--no-time", action="store_true", help="Disable time overlay")
    parser.add_argument("--view-3d", action="store_true", help="Use a 3D camera")
    parser.add_argument("--show-sdfs", action="store_true", help="Show named SDF series")
    parser.add_argument("-o", "--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    render_simulation_to_gif(
        RenderSceneConfig(
            input_dir=args.input_dir,
            variable=args.var,
            v_min=args.vmin,
            v_max=args.vmax,
            output_gif=args.output,
            fps=args.fps,
            cmap=args.cmap,
            point_size=args.point_size,
            show_time=not args.no_time,
            view_3d=args.view_3d,
            show_sdfs=args.show_sdfs,
            domain_start=(
                None if args.domain_start is None else tuple(args.domain_start)
            ),
            domain_end=None if args.domain_end is None else tuple(args.domain_end),
        )
    )


if __name__ == "__main__":
    main()
