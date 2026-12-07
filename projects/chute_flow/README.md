# Granular chute flow

Periodic, gravity-driven chute-flow simulations in HydraxMPM. The project includes `mu_LC`, `mu_phi`, NewtonFluid, Drucker–Prager, and EPI constitutive models and supports parameter studies.

## Run

From the HydraxMPM repository root:

```sh
just --justfile projects/chute_flow/justfile run baseline drucker_prager drucker_prager
just --justfile projects/chute_flow/justfile sweep-solver-alpha --model drucker_prager --values 0.0,0.2 --dt 0.0001
just --justfile projects/chute_flow/justfile sweep-bulk-modulus-alpha --dry-run
just --justfile projects/chute_flow/justfile sweep-transfer-resolution --dry-run
just --justfile projects/chute_flow/justfile sweep-models --dry-run
```

Run and sweep commands replace their selected run directories when those names already exist. Pass `--write-vtk` when VTK output is needed. The default setup uses `K=300,000 Pa`, `dt=4e-5 s`, `ppc=9`, 20 s runtime, isotropic initial normal stress, and pure APIC (`alpha=0`). `sweep-bulk-modulus-alpha` runs the `mu_LC` model at selected bulk moduli and transfer blends; `--dt` changes its timestep. `sweep-transfer-resolution` compares four CFL-safe `mu_LC` cases at `K=300,000 Pa`. The other sweep commands are `sweep-solver-alpha-delta` and `sweep-resolution`. `ChuteSetup.build()` rejects a configured initial acoustic CFL above 0.1 for models with a known tangent; the Tait and `mu_phi` speeds require smaller timesteps than Hencky `mu_LC` at the same grid spacing.

## Project structure

`ConstitutiveParams.py` holds material inputs and properties. `SimParams.py` holds validated simulation inputs. `ChuteSetup.py` builds the solver and initial state, `ChuteRun.py` advances it, and `ChuteWriter.py` records output. Purpose-named `ChuteSweep*.py` scripts run studies; `ChuteAnalysis*.py` scripts inspect saved results. `ChuteAnalysisBagnold.py` compares saved runs with the analytical reference.

## Output

Each run is saved in `output/<study>/<run_name>/`, with `config.json`, `manifest.json`, `mean_velocity.csv`, and raw particle states in `particle_states/`. Postprocessing saves `steady_measurements.json` in each run, with a particle-surface estimate of flow depth and a particle-density estimate of solid fraction over the same time window. It also records volume-equivalent depth and a mass-versus-height check; an inconsistent bed makes the Bagnold curve only a formal comparison. Combined plots and summaries are saved in `output/<study>/`. The manifest identifies complete and interrupted runs.

## Checks and analysis

```sh
just --justfile projects/chute_flow/justfile analysis-sanity baseline
just --justfile projects/chute_flow/justfile analysis-postprocess baseline
just --justfile projects/chute_flow/justfile analysis-bagnold baseline
just --justfile projects/chute_flow/justfile analysis-metrics baseline
just --justfile projects/chute_flow/justfile analysis-plots baseline
just --justfile projects/chute_flow/justfile analysis-velocity baseline
just --justfile projects/chute_flow/justfile analysis-depth baseline
just --justfile projects/chute_flow/justfile analysis-velocity resolution
just --justfile projects/chute_flow/justfile analysis-velocity mu_i_transfer_resolution
```

The sanity report checks saved data against explicit criteria; passing it does not establish physical validity.
