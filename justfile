mod? mcc 'projects/mcc_trx/justfile'
mod? chute 'projects/chute_flow/justfile'
mod? bar_collapse 'projects/bar_collapse/justfile'
mod? oed 'projects/oed/justfile'
mod? wang 'projects/wang_discharge/justfile'
mod? cylinder 'projects/cylinder_chute_flow/justfile'
mod? cpt 'projects/cpt/justfile'
mod? collapse 'projects/collapse/justfile'
mod? epi 'projects/epi/justfile'


repo_dir := source_directory()

# Open any HydraxMPM VTK output directory in the ParaView GUI.
paraview vtk_dir:
    HYDRAXMPM_VTK_DIR="{{vtk_dir}}" paraview --script="{{repo_dir}}/scripts/paraview_scene.py"

# Render any HydraxMPM VTK output folder to an animated GIF with PyVista.
render vtk_dir *args:
    uv run --project "{{repo_dir}}" --extra full-cpu \
        python "{{repo_dir}}/scripts/render_scene.py" "{{vtk_dir}}" {{args}}

