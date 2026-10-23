# Diagnosis of the Internal Material-Point Gap in the 2D Rotating-Drum Simulation

> **Superseded working note:** Newer results and the complete continuation
> context are recorded in
> `docs/rotating_drum_gap_handoff_2026-10-08.md`. Use that document as the
> authoritative handoff; this file is retained to preserve the diagnostic
> history.

**Status:** working technical diagnosis  
**Date:** 8 October 2026

## 1. Purpose

This document records the diagnosis of the particle-free slit that develops inside the bulk material in the two-dimensional plane-strain rotating-drum MPM simulation. It distinguishes observations from interpretations, lists the numerical changes already tested, and defines the remaining verification work.

The current evidence supports the following working conclusion:

> The location of the localized shear zone may be a genuine part of the continuum solution, but the finite particle-free opening is most likely a numerical material-point distribution or quadrature defect. The available Jacobian results do not support interpreting it as a constitutive prediction of volumetric opening.

This conclusion does **not** yet establish that every local grid quantity is accurate near the gap. It does indicate that the gap should not be presented as a physical crack or void without further evidence.

## 2. Observed behaviour

The main observations are:

1. A narrow, curved particle-free gap develops within the bulk rather than only at the free surface.
2. The gap develops in a region of strong deformation resembling the expected flowing-layer or shear-localization region.
3. During the transition in drum rotation, some material travels upward while adjacent material travels more horizontally. The onset or growth of the gap is associated with this change in the velocity pattern.
4. When the imposed rotation changes rapidly or stops, the particle arrangement becomes strongly layered and distorted.
5. The grid pressure remains comparatively smooth through the region in which the particle cloud contains a narrow gap.
6. The gap existed before the delta-position correction was introduced or modified.
7. The gap persists with pure PIC transfer.
8. The gap persists after increasing the material-point density to 16 material points per initially occupied grid cell.

The latest relevant calculation uses:

- a `100 x 100` background grid;
- quadratic B-spline interpolation;
- 16 material points per initially occupied cell;
- approximately 31,912 material points in the initially occupied drum region;
- pure PIC velocity transfer.

## 3. Tests performed

### 3.1 Delta-position correction

The delta-position correction implementation was reviewed in the USL solver. Its ordering was corrected so that the shape-function mapping used by the correction is evaluated at the post-G2P particle positions, followed by a connectivity update after shifting.

This correction is relevant to accumulated spatial-integration errors. However:

- the gap was present before this correction;
- the correction has not removed the gap;
- the correction therefore cannot be identified as the original cause of the gap.

The correction may still influence the detailed material-point distribution, so its conservation and convergence properties should remain documented separately.

### 3.2 Pure PIC transfer

The simulation was run with the transfer parameter corresponding to classical pure PIC. Inspection of the solver showed that the P2G transfer does not include an APIC affine momentum term, so setting the blending parameter to zero genuinely selects PIC rather than an APIC-like variant.

**Result:** the internal gap still develops.

**Inference:** FLIP noise or FLIP amplification is not the primary cause of the gap.

Pure PIC is strongly dissipative. It may contribute to the observed rapid loss of kinetic energy or sudden slowing, but it does not explain the persistence of the internal particle-free slit.

### 3.3 Increased material-point density

The material-point density was increased from the original 4 PPC arrangement to 16 PPC on the `100 x 100` grid.

**Result:** the gap still develops with approximately 31,912 particles.

**Inference:** simple undersampling by the original 4 PPC arrangement is not the primary cause. Increasing the quadrature density alone does not eliminate the mechanism.

Sixteen PPC is acceptable for a two-dimensional MPM publication. It should be described as the material-point or quadrature density, not as grid resolution.

### 3.4 Cumulative and incremental Jacobian

The following particle measures were plotted:

\[
J = \frac{V}{V_0}
\]

and

\[
J_{\mathrm{inc}} = \det(\mathbf F_{\mathrm{inc}}).
\]

The cumulative Jacobian at approximately `t = 14.69` is mostly close to one, with much of the bulk slightly compressed. Values in the displayed field are approximately in the range `0.96` to `1.03`, with most of the interior much closer to `0.98` to `1.00`.

The incremental Jacobian is extremely close to one, with the plotted range approximately

\[
J_{\mathrm{inc}} = 1 \pm 10^{-5}.
\]

At the visible internal slit there is no clear localized band of cumulative `J > 1` large enough to account for a finite physical opening.

**Inference:** the constitutive/deformation update is not predicting sufficient local volumetric dilation to form the observed empty slit. The deformation is predominantly isochoric shear with modest accumulated compression.

The determinant does not measure shear distortion. A particle can experience very large deviatoric deformation while retaining `J` close to one. Consequently, the Jacobian fields are compatible with severe shear localization, but not with interpreting the empty slit as a volumetric crack.

### 3.5 Grid pressure

The Cauchy stress was projected to the grid using a current-volume normalization, and compression-positive pressure was plotted. The pressure field at approximately `t = 15.64` remains smooth through most of the drum and does not display a pressure-free slit corresponding to the particle gap.

**Inference:** the grid representation continues to connect the two sides of the narrow material-point gap.

This does not prove that the local momentum balance is exact. Quadratic B-splines have multi-cell support and can project mass, momentum, and stress across a sub-cell or approximately one-cell particle gap. A smooth projected pressure field can therefore bridge a quadrature hole.

## 4. What the evidence rules out or makes unlikely

### 4.1 A FLIP instability as the primary cause

The gap persists under pure PIC. FLIP noise is therefore not required for the gap to form.

### 4.2 Insufficient material-point count as the primary cause

The gap persists with 16 PPC. The original 4 PPC distribution may influence its detailed appearance, but simply adding particles does not remove it.

### 4.3 The delta correction as the original cause

The gap existed before the delta correction and persists after its implementation was adjusted.

### 4.4 Constitutive volumetric dilation sufficient to create a void

Neither cumulative nor incremental `J` shows the expansion expected for a resolved physical opening. The available evidence therefore does not support classifying the slit as a constitutive-model prediction of a crack or dilated void.

### 4.5 Smooth pressure as proof of physical continuity or numerical accuracy

The pressure field is smooth, but the basis-function support can bridge the slit. Smooth pressure does not by itself prove that the material-point quadrature or local momentum balance is accurate.

## 5. Most likely current explanation

The strongest current hypothesis is:

1. The drum kinematics create a strongly localized, largely isochoric shear zone.
2. The initially regular material-point quadrature becomes highly distorted by the accumulated shear.
3. Point material particles do not tile the continuum and do not enforce space filling. Their positions can therefore separate even while each particle retains approximately constant volume.
4. A particle-poor or particle-free quadrature region develops inside the localized shear zone.
5. The quadratic B-spline basis continues to couple the neighbouring material points through common grid nodes, producing smooth grid pressure and velocity fields across a particle-cloud slit that is narrower than the interpolation support.

This is a numerical particle-distribution/spatial-integration problem. Its visible manifestation can be described as a particle-cloud or quadrature artefact, but it is not merely a rendering error: there are genuinely no material-point samples in the slit.

## 6. Consequences for the momentum balance

The current results do not justify either of the two extreme conclusions that “the momentum solution is wrong” or that “the gap is purely visual and has no effect.”

The more precise interpretation is:

- The grid solver can still conserve global momentum, subject to the implemented contact and boundary forces.
- Nodes on both sides of the narrow slit can receive mass, momentum, and stress contributions from overlapping quadratic B-spline supports.
- Global observables may therefore remain accurate and converged.
- Locally, the distorted material-point distribution changes the quadrature used for P2G integration. The local stress divergence, mass distribution, and momentum balance near the slit may be less accurate.
- A smooth pressure field is evidence that the grid has not interpreted the slit as a resolved free surface. It is not proof that the quadrature error is negligible.

Whether the numerical separation materially affects the reported result must be established through convergence of the quantities used in the DEM comparison.

## 7. Hypotheses that remain plausible

Listed in approximate order of present likelihood:

1. **Material-point quadrature distortion under localized shear.** This is the leading hypothesis.
2. **A grid-scale spatial-integration error associated with the localized velocity gradient.** Quadratic B-splines improve continuity but do not prevent distorted point quadrature.
3. **Accumulated inconsistency between particle advection and the deformation/volume update.** Small local differences can accumulate during long, strongly sheared motion while `J` remains close to one.
4. **A sub-grid shear localization that the continuum grid cannot resolve as a finite-width band.** The band location may be physical while the empty aperture is numerical.
5. **A transient caused or amplified by the rapid rotation-rate transition.** The boundary schedule may trigger the velocity bifurcation, although the prescribed final boundary condition need not be changed for the study.
6. **Contact or boundary-force discretization near the drum wall.** This is less directly supported because the slit appears inside the bulk, but wall-driven velocity and force errors can propagate into the shear zone.

## 8. Recommended next test

Run a short simulation, only through the onset of the gap, using:

- a `200 x 200` grid;
- 4 PPC;
- the same physical geometry, constitutive parameters, time-dependent boundary motion, and output diagnostics.

Halving the cell size while reducing from 16 PPC to 4 PPC should produce approximately the same total number of particles in two dimensions. This is an efficient diagnostic that primarily exchanges particle quadrature density for grid resolution. It is not a strict grid-convergence pair because PPC also changes, but it is highly informative.

Compare the `100 x 100, 16 PPC` and `200 x 200, 4 PPC` cases using:

1. gap aperture in physical units;
2. gap aperture divided by cell size `h`;
3. gap location relative to the shear-rate band;
4. free-surface angle;
5. flowing-layer or shear-band thickness;
6. velocity profiles relative to the rotating drum;
7. pressure and solid-volume-fraction fields;
8. drum torque, angular momentum, and kinetic energy;
9. the time at which the rapid slowing or arrest occurs.

Interpretation of the refinement test:

| Observation | Interpretation |
|---|---|
| Gap remains approximately one cell wide, so its physical aperture halves | Strong evidence of a grid/particle quadrature artefact |
| Gap changes substantially in location or onset | Current local solution is not spatially converged |
| Gap retains the same physical width and develops a matching band of `J > 1` | Possible resolved continuum dilation/opening |
| Gap retains physical width while `J` remains approximately one | Particle-advection/deformation or quadrature inconsistency remains likely |
| Coarse-grained fields and global observables agree despite changes in the particle slit | Continuum-scale results are likely usable; the slit is mainly a material-point representation defect |
| Coarse-grained fields or global observables change materially | The existing result is not yet numerically converged |

If a publication-quality strict refinement result is required later, one additional `200 x 200` calculation with 9 or 16 PPC can be run over only the critical time interval.

## 9. Additional diagnostic fields

The next useful fields are:

### 9.1 Velocity divergence

\[
\nabla \cdot \mathbf v = \operatorname{tr}(\mathbf L).
\]

A physical opening should be associated with sustained positive volumetric strain rate and eventually `J > 1`.

### 9.2 Deviatoric strain-rate magnitude

\[
\left\|\operatorname{dev}(\mathbf D)\right\|,
\qquad
\mathbf D = \frac{1}{2}\left(\mathbf L + \mathbf L^T\right).
\]

High deviatoric strain rate with small divergence and `J` close to one would confirm predominantly isochoric shear at the slit.

### 9.3 Particle/quadrature coverage

Plot both particle count per cell and a kernel-weighted volume-coverage measure. This identifies whether the slit is associated with depleted or highly anisotropic quadrature sampling.

### 9.4 Momentum residual

If the required solver states are available, evaluate the local nodal residual

\[
\mathbf r_i =
\frac{\mathbf p_i^{n+1}-\mathbf p_i^n}{\Delta t}
- \left(\mathbf f_i^{\mathrm{int}}+\mathbf f_i^{\mathrm{ext}}+\mathbf f_i^{\mathrm{contact}}\right).
\]

This is the direct test of whether the local momentum equation is being satisfied near the gap. Global sums alone can conceal compensating local errors.

## 10. Implications for comparison with DEM

The continuum MPM solution should be compared against coarse-grained DEM quantities, not against individual DEM particle trajectories or an unfiltered particle pattern.

Recommended comparison quantities are:

- free-surface angle and shape;
- velocity relative to the drum;
- flowing-layer thickness;
- shear-rate profile;
- solid-volume-fraction field;
- pressure and stress fields;
- drum torque or energy ratio;
- arrest or transition time.

If these quantities are insensitive to the numerical refinement while the visual slit changes, the MPM result remains useful for reproducing the continuum-scale DEM response. The slit should then be explicitly identified as material-point distribution distortion and should not be interpreted as a physical crack.

If the comparison quantities change significantly, the discretization or integration method requires further work before constitutive conclusions can be drawn.

## 11. Possible mitigation after verification

Mitigation should only be applied after the refinement and field comparisons establish what is being corrected. Potential approaches include:

- deformation-aware particle domains such as GIMP or CPDI;
- conservative particle regularization, redistribution, or remapping;
- a particle-position update made more consistent with the deformation-gradient update;
- improved or updated quadrature in regions of strong shear;
- a carefully verified particle-shifting/delta-correction method;
- increased grid resolution where the shear band forms.

A method should not be accepted merely because it visually fills the slit. It must preserve or improve mass and momentum conservation and give converged coarse-grained observables.

## 12. Publication wording

A conservative description suitable for a methods or verification section is:

> Quadratic B-spline interpolation and 16 material points per initially occupied background-grid cell were used. Pure-PIC calculations and an increase in material-point density from 4 to 16 PPC did not eliminate a narrow material-point depletion region within the localized shear zone. The particle Jacobian remained close to unity and showed no volumetric expansion sufficient to interpret this region as a physical opening. The feature was therefore treated as a material-point quadrature/distribution artefact, and its influence was assessed using grid refinement and convergence of the reported coarse-grained observables.

This wording should only be used after the stated refinement and convergence assessment has been completed.
