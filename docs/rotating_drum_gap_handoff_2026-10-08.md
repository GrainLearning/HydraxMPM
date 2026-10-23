# Rotating-Drum MPM Internal-Gap Investigation: Complete Handoff

**Date:** 8 October 2026  
**Status:** active diagnosis; no final cause has yet been proved  
**Purpose:** allow a new model or researcher to continue the investigation without reconstructing the prior conversation.

This document supersedes the earlier working interpretation in
`docs/rotating_drum_internal_gap_diagnosis.md` wherever the two disagree. In
particular, the newer `200 x 200` result shows a localized cumulative-Jacobian
flare around the gap that was not clear in the earlier result.

## 1. Research objective and immediate concern

The project is attempting to reproduce coarse-grained discrete-element-method
(DEM) results for a two-dimensional plane-strain rotating granular drum using
MPM. A narrow particle-centre depletion region, visually resembling an
internal slit or gap, develops inside the bulk. The user needs to determine:

1. whether this is physical shear localization, a constitutive error, an MPM
   solver/integration error, a wall-contact/SDF error, or only a visualization
   artefact;
2. whether local momentum and pressure fields remain reliable;
3. how to mitigate the feature without changing the physical boundary
   conditions; and
4. what can be defended in a PhD publication.

The user is concerned that the feature may prevent replication of the DEM
results. The investigation is difficult but tractable; the evidence does not
currently invalidate the overall research programme.

## 2. Relevant files

### HydraxMPM

- `hydraxmpm/solvers/usl.py`
- `hydraxmpm/sdf/sdfobject.py`
- `hydraxmpm/forces/sdf_collider.py`
- `hydraxmpm/common/builder.py`

### External geotechnique project

- `/home/retief/Documents/projects/geotechnique_2026/analysis/scripts/drum_mpm/drum_setup.py`
- `/home/retief/Documents/projects/geotechnique_2026/analysis/scripts/drum_mpm/drum_postprocess.py`
- `/home/retief/Documents/projects/geotechnique_2026/analysis/globals/constants.py`

### Reference paper

- `/home/retief/Downloads/Numerical Meth Engineering - 2023 - Baumgarten - Analysis and mitigation of spatial integration errors for the material.pdf`

The paper was introduced in the discussion as the reference for a
delta-position/spatial-integration correction. A future continuation should
perform or confirm a line-by-line comparison between the final implementation
and the paper rather than assume visual gap removal is sufficient validation.

### Diagnostic files supplied during the discussion

- `/home/retief/Downloads/dp_velocity_stack_flip_99.gif`
- `/home/retief/Downloads/dp_full_pic.zip` (pressure from the full-PIC run)
- `/home/retief/Downloads/jacobian_full_pic.zip` (Jacobian from the full-PIC run)
- `/home/retief/Downloads/jac_Stop rotate.png`
- `/home/retief/Downloads/pressure_01599984.png`
- `/home/retief/Downloads/jacobian_01499985.png`
- `/home/retief/Downloads/jacobian_00899991.png`
- `/home/retief/Downloads/pressure_jump.png`

## 3. Simulation configuration discussed

The setup uses:

- 2-D plane strain;
- quadratic shape functions/B-splines;
- a local granular constitutive model;
- a rotating rough/corrugated drum represented by an SDF;
- a custom drum `SDFCollider` with `friction=0.0`;
- a gravity ramp, settling stage, initial rotation and later smooth change in
  angular velocity;
- a very small time step, approximately `1e-5` in the present units.

Current values found in `drum_setup.py` include:

- `drum_radius = 45.0`;
- `n_wedges = 64`;
- grid domain approximately `[-49.5, 49.5]^2`;
- current fine-grid setup `cell_size = 0.5`, giving approximately `199 x 199`
  grid nodes rather than exactly `200 x 200`;
- current fine run `total_ppc = 4`;
- `roi = 0.01570796`;
- `ros = 0.00041888` in the inspected version;
- transition duration `rtt = 0.1`;
- transition begins `rts = 22.0` after rotation starts;
- gravity ramp plus settling causes rotation to start at approximately absolute
  time `2.5` depending on the exact values used by the run wrapper.

The exact runtime values should be read from the saved solver/state for each
case because setup values changed during the investigation.

## 4. Chronology of observations

1. A narrow internal gap was first observed before the delta-position
   correction was introduced. Therefore delta correction is not the original
   cause.
2. The continuum/grid pressure initially appeared smooth despite the visible
   particle-centre gap.
3. The drum was observed to move quickly and then slow or stop sharply. Near
   the transition, some material moved upward while neighbouring material
   moved more horizontally, producing a strong internal velocity gradient.
4. The gap persisted when the transfer was set to pure PIC.
5. The gap persisted on the coarse grid with 16 particles per cell and about
   31,912 particles in the occupied drum region.
6. In the earlier full-PIC Jacobian result near `t = 14.69`, cumulative `J` was
   mostly near one (much of the bulk approximately `0.98--1.00`) and
   incremental `J_inc` was approximately `1 +/- 1e-5`. A strong dilation band
   was not initially obvious.
7. In the newer fine-grid result near `t = 8.9636`, cumulative `J` visibly
   flares to roughly `1.02--1.03` immediately around the slit. The incremental
   `J_inc` at that saved frame remains approximately `1 +/- 1e-5`.
8. At the same time, the grid-pressure plot contains a narrow saturated
   hotspot near the left side/tip of the slit.
9. The gap therefore is not only a choice of scatter-marker radius. A genuine
   particle-centre depletion and a stored deformation anomaly are present.
   It is still not established that this is a literal continuum void.

## 5. Tests already performed and what they establish

### 5.1 Pure PIC

The gap persists under full/pure PIC.

**Establishes:** FLIP noise or FLIP amplification is not required for the gap.

**Does not establish:** that transfer is irrelevant. PIC is strongly
dissipative and can influence the speed decay, but it does not repair an
irregular particle distribution.

### 5.2 Coarse grid with 16 PPC

The gap persists with approximately `100 x 100`, 16 PPC and about 31,912
occupied material points.

**Establishes:** the original 4-PPC coarse calculation is not the only reason
for the gap. Sixteen PPC is acceptable and reportable in a 2-D MPM paper.

### 5.3 Fine grid with 4 PPC

The newer calculation uses approximately `200 x 200` with 4 PPC. The gap
persists and the cumulative-Jacobian flare is clearer.

The important sampling calculation is:

- coarse: cell size approximately `1`, `4 x 4` particles per cell, initial
  particle spacing approximately `0.25`;
- fine: cell size approximately `0.5`, `2 x 2` particles per cell, initial
  particle spacing approximately `0.25`.

Thus this test refined the grid while retaining approximately the same
physical particle spacing and approximately the same total occupied particle
count.

**Establishes:** coarse grid resolution alone is not the sole cause.

**Does not establish:** particle/quadrature convergence. The decisive particle
refinement is approximately `200 x 200` with 16 PPC, giving particle spacing
approximately `0.125`.

### 5.4 Cumulative and incremental Jacobian

The plotted quantities are:

\[
J = V/V_0,
\qquad
J_{\mathrm{inc}} = \det F_{\mathrm{inc}}.
\]

The plotting function uses percentile-centred colour limits. Red values can be
clipped beyond the 99th-percentile range.

Interpretation of the latest frame:

- cumulative `J > 1` around the slit indicates a brief history of local
  volumetric expansion/dilation;
- `J_inc approximately 1` at the displayed instant means that dilation is no
  longer developing appreciably during that time step;
- the critical event occurred before the saved frame;
- `J` does not measure shear distortion, so an equivalent shear/plastic-strain
  field is still required.

### 5.5 Grid pressure

The pressure hotspot is apparent, but the current image does not yet prove a
physical pressure discontinuity. Reasons:

1. pressure is clipped using `vmax = 5e-5`;
2. every node with `grid_volume > 1e-12` is displayed, including almost-empty
   nodes;
3. quadratic supports from particles on both sides of a narrow particle gap
   can overlap on common nodes;
4. grid stress is normalized by mapped current volume, so a low-occupancy node
   can be dominated by a few stressed particles.

There is also a labelling error: the code divides the stress trace by
`constants.k_n`, but labels the colour bar `pressure / rho_grain`. The label
should be `p/k_n`, or `p d_grain/k_n` according to the final chosen
nondimensionalization. Since `d_grain = 1` in the current numerical reference
units, those two may be numerically equal but are conceptually distinct.

### 5.6 Delta-position correction

The gap existed before delta correction and persists after its introduction.
It is not the original cause and it has not yet solved the issue. Delta
correction remains a possible mitigation for quadrature deterioration, but it
must be conservative and validated against the Baumgarten paper.

## 6. Current leading mechanism

The most coherent explanation is a combination of a physically plausible
localization path and a numerical material-point/quadrature defect:

```text
rough rotating wall
        |
        v
normal impulses establish bulk circulation
        |
        v
neighbouring regions acquire different velocity directions
        |
        v
large localized shear plus brief dilation
        |
        v
particle rows move apart
        |
        v
fixed material-point quadrature does not create/reseed points
        |
        v
narrow particle-centre depletion/slit
        |
        +--> quadratic supports still share grid nodes
                   |
                   v
           pressure and momentum bridge across the slit
```

For a material Jacobian,

\[
\dot J = J\,\nabla\!\cdot v.
\]

A short episode of positive velocity divergence can therefore produce the
observed cumulative `J approximately 1.02--1.03`. Once the episode ends,
`J_inc` returns very close to one but the separated particle positions remain.

The particle plot shows particle centres, not explicit finite particle
domains. A white stripe means that no integration-point centres occupy the
stripe. It does not by itself prove that the continuum has formed two resolved
free surfaces or a vacuum crack.

## 7. MPM and shear localization

MPM is not inherently incompatible with shear localization. Two separate
issues must be distinguished.

### 7.1 Continuum/local constitutive localization

A classical local Cauchy constitutive model that softens, dilates strongly or
loses ellipticity has no internal spatial length with which to select a finite
shear-band thickness. The numerical grid may then provide the effective length
scale, and the band width may scale with cell size. This problem also occurs in
FEM.

If band width shrinks systematically with the grid, a spatially regularized
model may be required: nonlocal, strain-gradient, Cosserat/micropolar,
nonlocal-fluidity or another model containing a physical length scale. A local
viscoplastic/Perzyna-type rate regularization can improve well-posedness and
smooth transients, but it does not automatically guarantee a unique
rate-independent spatial band width.

### 7.2 MPM moving-quadrature deterioration

Material points are moving integration points without mesh connectivity.
Under large shear and dilation they can become anisotropically distributed,
leaving an under-sampled stripe. PIC damps velocity noise but does not
repopulate the stripe. This can be mitigated without changing the
constitutive model through actual particle refinement, conservative shifting,
reseeding/remapping or deformation-aware domains such as GIMP/CPDI.

A nonlocal constitutive model alone will not repair bad particle quadrature.

## 8. Drum SDF and contact inspection

### 8.1 Implemented wall shape

The custom SDF contains:

```python
beta = pi / n_wedges
phi_folded = mod(phi + beta, 2 * beta) - beta
d = (R - (r + abs(r * phi_folded))) / sqrt(2)
```

Its zero contour is

\[
r_{wall}(\phi)=\frac{R}{1+|\phi_{folded}|}.
\]

For `R = 45` and 64 wedges:

- maximum radius: `45.0`;
- minimum radius: approximately `42.894`;
- radial tooth amplitude: approximately `2.106`;
- angular half-sector: `pi/64 approximately 0.04909`;
- circumferential pitch at radius 45: approximately `4.418`.

The local cusp is approximately a 90-degree wedge because near a sector centre
the expression resembles `x + |y| = R`. It is not an exact Euclidean signed
distance everywhere, and its normals are nonsmooth at the folded/cusp rays.

### 8.2 Geometry description that must be reconciled

The user supplied the description:

> The wedges have an inner angle of 90 degrees and a height of approximately
> 2.5 m, resulting in an inner edge approximately 47.5 m from the centre.

If this means a drum wall at radius 50 with wedges projecting inward to radius
47.5, it does not match the current `42.894--45.0` contour. However, project
notes also refer to an “effective drum radius 45d”. The exact DEM geometry and
the meaning of outer radius, wedge base, wedge tip, particle-centre clearance
and effective radius must be checked against the original DEM input before
changing the SDF.

### 8.3 How the wall drives motion

The custom drum collider explicitly uses `friction = 0.0`. A smooth circular
wall with zero friction would transmit almost no tangential drum motion. The
current drum instead drives material by the normal impulses of inclined wedge
faces—geometric roughness/geometric friction.

Therefore, replacing it with a smooth circle while retaining zero friction is
not an equivalent validation run. The MPM wall should reproduce the actual DEM
mechanism: smooth frictional wall, faceted wall, glued particles, or explicit
roughness elements.

The normal contact projection is dissipative: it removes approaching relative
normal velocity. Combined with full PIC, this may contribute to sudden kinetic
energy loss, although it has not been proved to cause the internal slit.

### 8.4 SDF rigid motion

The inspected rigid-body motion is internally consistent:

- world positions are inverse-rotated into the SDF frame;
- angle advances as `theta + omega * dt`;
- wall velocity uses `v + omega cross r`;
- USL advances the SDF and then evaluates nodal contact from the updated state;
- negative angular velocity corresponds to clockwise 2-D rotation.

No obvious frame, sign or nodal one-step-lag error was found in SDF motion.

### 8.5 Radial lines visible in SDF plots

The `mod` and `abs` operations create derivative/normal seams along radial
rays. Interpolation and rendering can display these as lines through the drum
centre. They are probably visual/normal-field seams rather than internal
contact surfaces because at the centre

\[
d(0)=R/\sqrt{2},
\]

which is far from the contact threshold. Contact should only activate where
`distance <= contact_gap`.

The decisive check is to evaluate the signed distance at particles/nodes near
the internal slit. If it is much greater than `contact_gap`, the SDF is not
directly applying an invisible internal wall there.

### 8.6 Contact/ordering implementation issue

The observed USL order is approximately:

1. cache particle SDF distances and normals;
2. perform delta-position correction, moving particles;
3. apply particle contact using the cached pre-shift geometry.

Thus particle contact can use stale distances/normals whenever delta correction
moves particles. Particle SDF geometry should be recomputed after delta
correction and before particle constraints.

The post-G2P particle collider also directly shifts penetrated particle
positions without updating velocity, deformation gradient or particle volume.
This can create position/state inconsistencies. It acts only near the wall and
does not directly explain a central gap, but it needs validation.

### 8.7 Secondary builder/domain issues

- `builder.add_sdf_collider` accepts a friction argument but the inspected
  default-construction path does not pass it into `SDFCollider`. This does not
  affect the explicitly constructed drum collider, but can affect the outer
  domain collider.
- `DomainSDF` wall offsets should be checked for symmetry; the inspected bounds
  appeared to use the same offset direction at both minimum and maximum.
- The square outer domain lies outside the drum and is unlikely to be the
  direct cause of the central slit.

## 9. Why the speed transition is unlikely to be the original cause

The newer slit is already visible near `t = 8.96`. The configured angular-speed
transition begins much later (approximately absolute time 24--24.5 depending
on the exact start convention). Therefore the later prescribed slowdown cannot
be the original cause of this early gap.

The wall-contact mechanism and PIC dissipation may nevertheless contribute to
the observed rapid speed/energy loss, and a later transition can amplify an
already existing particle-distribution defect.

## 10. Current ranked diagnosis

1. **Most likely:** a physically plausible internal shear/dilatancy path is
   exaggerated into a particle-centre slit by moving-quadrature deterioration.
2. **Plausible trigger/amplifier:** strong normal impulses from the rough drum
   geometry and its sharp/nonsmooth wedge normals.
3. **Plausible field artefact:** shared quadratic grid support and division by
   low mapped volume amplify the pressure hotspot across an under-sampled
   stripe.
4. **Still unresolved:** classical local-model localization without an
   internal length, producing grid-dependent band thickness.
5. **Unlikely as sole cause:** FLIP noise, since full PIC still produces it.
6. **Not the original cause:** delta correction, since the feature predates it.
7. **Unlikely:** the radial lines in the SDF rendering acting directly as
   internal walls, unless signed-distance sampling near the gap disproves this.
8. **Not yet supported:** interpreting the white stripe as a physical crack or
   vacuum void.

## 11. What is and is not trustworthy at present

### Potentially still trustworthy after convergence checks

- global mass and momentum trends;
- free-surface shape and angle;
- coarse-grained velocity field;
- flowing-layer thickness;
- integrated drum torque and energy trends;
- pressure/stress away from the slit.

### Not yet trustworthy quantitatively

- local pressure magnitude at the slit;
- local stress divergence at low-occupancy nodes;
- literal slit aperture as a physical void width;
- shear-band width without a grid/particle convergence study;
- conclusions about constitutive dilation based on a single late frame.

Global momentum conservation does not guarantee correct local quadrature.
Conversely, a particle-centre slit does not automatically mean the global
momentum solution is invalid. Quadratic supports can keep both sides coupled.

## 12. Highest-priority next actions

### Action 1: verify the actual DEM wall

From original DEM input/source, determine:

- outer/reference radius;
- wedge base and innermost tip radii;
- wedge included angle and orientation;
- whether wall particles have a finite radius;
- whether wall friction is nonzero;
- whether roughness consists of geometric wedges or glued particles.

Then implement and unit-test the exact corresponding SDF/contact geometry.

### Action 2: fix contact geometry ordering

Recompute particle SDF distance and normals after any delta-position shift and
before applying particle contact. Add a test in which a known shift changes the
expected penetration/contact state.

### Action 3: perform actual particle refinement

Run only through the onset time using:

- fine grid (`cell_size approximately 0.5`, about `200 x 200`);
- 16 PPC (`4 x 4` particles per cell);
- initial particle spacing approximately `0.125`;
- unchanged physical parameters and time step.

This is computationally acceptable and publication-acceptable. It is the
decisive quadrature-resolution comparison with the existing fine 4-PPC run.

### Action 4: capture the onset rather than a late frame

Output more frequently around the first appearance of the slit. At each output
save or plot:

- cumulative `J`;
- incremental `J_inc`;
- velocity divergence `tr(L)`;
- equivalent/deviatoric shear-rate magnitude;
- accumulated equivalent plastic/shear strain if available;
- particle count per cell;
- kernel/grid volume occupancy;
- particle pressure directly from particle stress;
- grid pressure with occupancy;
- particle shift magnitude;
- contact impulse and drum torque;
- kinetic energy and angular momentum.

### Action 5: make the pressure diagnostic honest

- Rename the scale to `p/k_n` or the final correct dimensionless definition.
- Plot `grid_volume / nodal_volume` next to pressure.
- Mask nodes below a meaningful occupancy threshold, initially testing values
  such as `0.05--0.1` and comparing against normal bulk occupancy.
- Plot particle pressure directly, with no P2G volume normalization.
- Plot a line profile across the slit containing pressure, occupancy, velocity
  and Jacobian.
- Print unclipped extrema and percentiles; do not infer jump magnitude from the
  saturated colour alone.

### Action 6: test grid objectivity if needed

Measure shear-band width and slit aperture in physical units and in units of
`h`. If possible, repeat with a grid translated by half a cell. A physical band
should not follow grid alignment; a grid/quadrature defect often will.

## 13. Decision tree after the fine 16-PPC run

| Observation | Interpretation/action |
|---|---|
| Slit shrinks or disappears as particle spacing halves | Moving-quadrature problem; retain local constitutive model and use adequate PPC plus conservative redistribution |
| Shear-band width scales with grid spacing | Local constitutive localization is not mesh objective; introduce a physical length/nonlocal/gradient/Cosserat regularization |
| Band width converges, but the particle-centre slit changes with PPC | Physical localization plus MPM sampling defect; fix quadrature rather than constitutive law |
| Gap/onset changes strongly after correcting wall | SDF/contact geometry was an important trigger |
| Particle pressure is smooth but grid pressure peaks only at low occupancy | Pressure peak is a P2G/postprocessing artefact |
| Particle and well-occupied grid pressure both peak | Genuine localized stress concentration is present, though the white slit can still be a sampling defect |
| Particles jump without prior `J_inc > 1` or positive divergence | Investigate delta shifting, particle contact projection or particle/deformation update consistency |
| `J_inc > 1` and positive divergence precede depletion | Dilation drives the initial separation |
| Event coincides with a wall-contact torque/impulse spike | Rough-wall forcing triggers the localization |

## 14. Simplest defensible mitigation path

Do not change the constitutive model first. The simplest current path is:

1. match/verify the wall geometry and friction against DEM;
2. fix stale SDF contact geometry after delta shifting;
3. use the fine grid with 16 PPC;
4. use a small conservative particle-shifting/delta correction, typically
   capped around `0.05h--0.1h` per correction;
5. suppress, project tangentially or otherwise specially treat shifting near
   the free surface and rigid wall;
6. ensure shifting uses the paper's state/Taylor corrections and preserves
   mass and momentum;
7. consider reseeding/remapping or GIMP/CPDI only if conservative shifting is
   insufficient.

A method must not be accepted only because it cosmetically fills the slit. It
must improve particle coverage while preserving conservation and converged
coarse-grained observables.

Only introduce constitutive nonlocal/gradient regularization if the actual
shear-band width fails the grid-objectivity test. If a rate-dependent local
regularization is used, its parameter should be calibrated physically against
DEM rather than tuned only to hide the gap. Grain diameter provides a
defensible physical length scale for a spatial regularization.

## 15. Suggested publication position, subject to remaining tests

Do not publish the slit as a physical crack. Compare MPM to DEM using equally
coarse-grained continuum quantities:

- free-surface angle/shape;
- velocity relative to the drum;
- flowing-layer and shear-band thickness;
- shear-rate profile;
- solid volume fraction;
- pressure and stress away from low-occupancy points;
- torque, angular momentum and kinetic energy;
- transition/arrest timing.

If those quantities converge while the point-centre slit changes with PPC,
describe it explicitly as material-point quadrature depletion in a localized
shear zone. If those quantities do not converge, further numerical
regularization is required before constitutive conclusions are made.

A possible eventual wording is:

> A localized particle-depletion feature developed within the high-shear
> region. Pure-PIC transfer and grid refinement did not eliminate the feature;
> however, the grid-refined calculation retained the same initial particle
> spacing. The influence of moving material-point quadrature was therefore
> assessed using independent particle refinement and occupancy-filtered field
> diagnostics. Reported comparisons use coarse-grained quantities shown to be
> insensitive to the selected grid and particle resolution.

This wording must be updated with the actual outcome of the 16-PPC fine-grid
test.

## 16. Questions the next session should resolve first

1. What exactly are the DEM drum radii and wedge coordinates in the original
   input—not only in prose?
2. Does the fine-grid 16-PPC run reduce the slit in physical units?
3. What is the first time at which local particle occupancy begins to fall?
4. Does positive `div(v)` or `J_inc > 1` precede that fall?
5. Is particle pressure also high at the slit, or only mapped grid pressure?
6. What is `grid_volume/nodal_volume` at the yellow pressure pixels?
7. Does drum contact torque/impulse spike immediately before formation?
8. Does translating the background grid alter the band location or onset?
9. Does the accumulated shear/plastic-strain band have a converged physical
   width?
10. Does the corrected delta-shift implementation match the Baumgarten
    formulation and conserve the quantities claimed by that paper?

## 17. Concise current conclusion

The best current explanation is not “MPM cannot model shear bands” and not
“the centre line in the SDF plot is an invisible wall.” It is:

> A physically plausible wall-driven shear/dilatancy event creates a narrow
> localization path. Standard moving material-point quadrature then becomes
> depleted inside that path and exaggerates it into a particle-centre slit.
> Quadratic supports continue coupling both sides through the grid, while
> low-occupancy volume normalization can exaggerate the apparent pressure
> hotspot. Rough-wall geometry may be the trigger and must be matched exactly
> to the DEM boundary. Classical local constitutive localization remains an
> open issue only if the measured band width proves grid dependent.

