"""Open any HydraxMPM VTK time series with a preconfigured ParaView scene.

Run from a terminal with::

    HYDRAXMPM_VTK_DIR=/path/to/output/vtk \\
        paraview --script=scripts/paraview_scene.py

The script may also be opened from ParaView with ``Tools > Python Shell`` and
``Run Script``. It discovers all currently available ``step_*.vtp`` files.
"""

from __future__ import annotations

import os
from pathlib import Path

from paraview.simple import (  # type: ignore[import-not-found]
    ColorBy,
    GetActiveViewOrCreate,
    GetAnimationScene,
    GetColorTransferFunction,
    GetOpacityTransferFunction,
    GetScalarBar,
    RenderAllViews,
    Show,
    XMLPolyDataReader,
)

def _default_vtk_dir() -> Path:
    """Locate VTK output from an override or the current project/workspace."""
    configured_dir = os.environ.get("HYDRAXMPM_VTK_DIR") or os.environ.get(
        "BAR_COLLAPSE_VTK_DIR"
    )
    if configured_dir:
        return Path(configured_dir).expanduser().resolve()

    script_file = globals().get("__file__")
    if script_file:
        script_dir = Path(script_file).resolve().parent
        script_candidates = (
            script_dir / "output" / "vtk",
            script_dir.parent / "projects" / "bar_collapse" / "output" / "vtk",
        )
        for candidate in script_candidates:
            if (candidate / "material_points").is_dir():
                return candidate

    working_dir = Path.cwd().resolve()
    candidates = []
    for directory in (working_dir, *working_dir.parents):
        candidates.extend(
            (
                directory / "output" / "vtk",
                directory / "projects" / "bar_collapse" / "output" / "vtk",
            )
        )

    for candidate in candidates:
        if (candidate / "material_points").is_dir():
            return candidate

    workspace_candidate = (
        Path.home()
        / "king"
        / "phd"
        / "cpc"
        / "implementations"
        / "HydraxMPM-integration-attempt"
        / "projects"
        / "bar_collapse"
        / "output"
        / "vtk"
    )
    if (workspace_candidate / "material_points").is_dir():
        return workspace_candidate

    raise RuntimeError(
        "Cannot locate the HydraxMPM VTK output because ParaView's Python "
        "shell does not define __file__. Start ParaView from the project/repo "
        "directory or set HYDRAXMPM_VTK_DIR to the output/vtk directory."
    )


VTK_DIR = _default_vtk_dir()
VELOCITY_RANGE = (0.0, 1.0)


def build_scene(vtk_dir: str | Path = VTK_DIR):
    """Create and return the particle source, domain source, and render view."""
    vtk_dir = Path(vtk_dir).resolve()
    particle_files = sorted((vtk_dir / "material_points").glob("step_*.vtp"))
    domain_file = vtk_dir / "domain" / "bounds.vtp"

    if not particle_files:
        raise FileNotFoundError(
            f"No particle files ('step_*.vtp') found in "
            f"{vtk_dir / 'material_points'}"
        )
    if not domain_file.is_file():
        raise FileNotFoundError(f"Domain file not found: {domain_file}")

    particles = XMLPolyDataReader(
        registrationName="HydraxMPM particles",
        FileName=[str(path) for path in particle_files],
    )
    particles.PointArrayStatus = [
        "Radius",
        "velocity_stack",
        "pressure_stack",
    ]

    domain = XMLPolyDataReader(
        registrationName="Computational domain",
        FileName=[str(domain_file)],
    )
    domain.UpdatePipeline()
    domain_bounds = domain.GetDataInformation().GetBounds()
    x_min, x_max, y_min, y_max, z_min, z_max = (
        domain_bounds[0],
        domain_bounds[1],
        domain_bounds[2],
        domain_bounds[3],
        domain_bounds[4],
        domain_bounds[5],
    )
    if x_max <= x_min or y_max <= y_min:
        raise ValueError(f"Invalid domain bounds in {domain_file}: {domain_bounds}")
    is_3d = z_max > z_min + 1.0e-9

    view = GetActiveViewOrCreate("RenderView")
    view.ViewSize = [1280, 800]
    view.InteractionMode = "3D" if is_3d else "2D"
    view.CameraParallelProjection = 1
    view.Background = [1.0, 1.0, 1.0]
    view.OrientationAxesVisibility = 0

    particles_display = Show(particles, view, "GeometryRepresentation")
    particles_display.Representation = "Surface"
    particles_display.PointSize = 5.0
    particles_display.RenderPointsAsSpheres = 1
    ColorBy(particles_display, ("POINTS", "velocity_stack", "Magnitude"))

    velocity_lut = GetColorTransferFunction("velocity_stack")
    velocity_lut.ApplyPreset("Turbo", True)
    velocity_lut.RescaleTransferFunction(*VELOCITY_RANGE)
    velocity_opacity = GetOpacityTransferFunction("velocity_stack")
    velocity_opacity.RescaleTransferFunction(*VELOCITY_RANGE)

    particles_display.SetScalarBarVisibility(view, True)
    scalar_bar = GetScalarBar(velocity_lut, view)
    scalar_bar.Title = "Velocity magnitude"
    scalar_bar.ComponentTitle = "m/s"
    scalar_bar.WindowLocation = "Upper Right Corner"
    scalar_bar.ScalarBarLength = 0.33

    domain_display = Show(domain, view, "GeometryRepresentation")
    domain_display.Representation = "Wireframe"
    domain_display.AmbientColor = [0.1, 0.1, 0.1]
    domain_display.DiffuseColor = [0.1, 0.1, 0.1]
    domain_display.LineWidth = 2.0

    sdf_sources = []
    for sdf_dir in sorted(path for path in vtk_dir.rglob("*") if path.is_dir()):
        if sdf_dir.name in {"material_points", "domain"}:
            continue
        sdf_files = sorted(sdf_dir.glob("step_*.vtp"))
        if not sdf_files:
            continue
        sdf_name = sdf_dir.relative_to(vtk_dir).as_posix()
        sdf_source = XMLPolyDataReader(
            registrationName=f"SDF: {sdf_name}",
            FileName=[str(path) for path in sdf_files],
        )
        sdf_display = Show(sdf_source, view, "GeometryRepresentation")
        sdf_display.Representation = "Surface"
        sdf_display.DiffuseColor = [0.85, 0.35, 0.15]
        sdf_display.Opacity = 0.45
        sdf_sources.append(sdf_source)

    domain_width = x_max - x_min
    domain_height = y_max - y_min
    aspect_ratio = view.ViewSize[0] / view.ViewSize[1]
    parallel_scale = max(
        0.5 * domain_height,
        0.5 * domain_width / aspect_ratio,
    )
    center = (
        0.5 * (x_min + x_max),
        0.5 * (y_min + y_max),
    )
    if is_3d:
        center_3d = [center[0], center[1], 0.5 * (z_min + z_max)]
        extent = max(domain_width, domain_height, z_max - z_min)
        view.CameraFocalPoint = center_3d
        view.CameraPosition = [
            center_3d[0] + 1.5 * extent,
            center_3d[1] - 1.5 * extent,
            center_3d[2] + 1.5 * extent,
        ]
        view.CameraViewUp = [0.0, 0.0, 1.0]
        view.CameraParallelScale = 0.9 * extent
    else:
        view.CameraPosition = [center[0], center[1], 1.0]
        view.CameraFocalPoint = [center[0], center[1], 0.0]
        view.CameraViewUp = [0.0, 1.0, 0.0]
        view.CameraParallelScale = 1.02 * parallel_scale

    animation_scene = GetAnimationScene()
    animation_scene.UpdateAnimationUsingDataTimeSteps()
    animation_scene.GoToFirst()
    RenderAllViews()
    print(
        f"Loaded HydraxMPM scene: {len(particle_files)} particle frames and "
        f"{len(sdf_sources)} SDF series from {vtk_dir}"
    )

    return particles, domain, view


# This is an executable ParaView script. Run the scene setup when ParaView's
# Python Shell executes the file, regardless of the shell's __name__ value.
build_scene()
