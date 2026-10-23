# MPM Solver and SDF Contact Correctness Review

Date: 2026-10-08

## Scope

This note reviews the compression-positive MPM implementation in:

- `hydraxmpm/solvers/usl.py`
- `hydraxmpm/solvers/usl_asflip.py`
- `hydraxmpm/forces/sdf_collider.py`
- `hydraxmpm/sdf/sdfobject.py`

Related state, constitutive-law, builder, and test code was inspected where it
directly affects these paths.

## Summary

The core compression-positive Kirchhoff-stress convention is consistent:

\[
f_I^{\mathrm{int}} = V_0\,\boldsymbol{\tau}\,\nabla N_I
\]

is equivalent to the usual tension-positive expression because
\(V_0\boldsymbol{\tau}=V\boldsymbol{\sigma}\), with the sign reversed by the
compression-positive stress convention.

The SDF normal and basic grid-velocity contact projection are also correct:
the SDF gradient is outward, contact uses velocity relative to the wall, the
inward normal velocity is removed, and Coulomb friction is limited by the
normal velocity impulse.

The implementation is nevertheless not correct as a complete solver because
of several runtime, indexing, accumulation, and ordering defects listed below.

## Confirmed findings

### 1. Incomplete reference-volume rename [Critical, Medium]

`MaterialPointState` now exposes `volume_ref_stack` and `density_ref_stack`,
but the reference USL solver still reads `volume0_stack`, and several
constitutive laws still read `density0_stack`.

Observed with minimal current-API smoke tests:

```text
usl:       AttributeError: MaterialPointState has no attribute volume0_stack
usl_aflip: AttributeError: MaterialPointState has no attribute density0_stack
```

The repository should adopt one naming convention consistently across material
points, solvers, constitutive laws, I/O, examples, and tests.

### 2. Nodal force is overwritten between couplings [Critical, Easy]

Both P2G implementations create `grid_force_stack` from `zeros_like(...)` for
each coupling. Mass and momentum accumulate from the previous grid state, but
force contributions from earlier bodies are discarded.

The scatter must start from `grid_cache.force_stack` or add the new scattered
force to it.

### 3. AFLIP solver-state indexing is inconsistent [Critical, Easy]

AFLIP P2G reads the affine state with `c.s_idx`, while G2P reads and writes it
with `c.p_idx`. This is only accidentally correct when particle and solver
indices are identical.

All affine-state access must use `c.s_idx`.

### 4. Standard USL constructs the transpose of the velocity gradient [High, Easy-Medium]

The standard USL outer product currently evaluates
\(-\nabla N_I\otimes\mathbf{v}_I\). The required compression-positive velocity
gradient is
\(-\mathbf{v}_I\otimes\nabla N_I\).

The symmetric strain rate is unchanged by this transpose, which can conceal
the defect, but the spin changes sign. Consequently, deformation-gradient
tracking and objective stress rotation are incorrect for rotational or general
non-symmetric flows.

### 5. Nodal SDF distance is shifted by one cell [High, Hard/design decision]

Node geometry stores

```python
dist = sdf(node_position) - cell_size
```

and the collider activates when `dist <= gap`. The physical activation
condition is therefore

\[
\phi(\mathbf{x}_I) \le h + \mathrm{gap},
\]

so the collider is effectively expanded by one cell. This can cause premature
contact or material hovering away from the actual surface.

If a support-width contact band is required, it should be represented by a
separate, documented parameter and tested independently from the true signed
distance and physical gap.

### 6. Penetration stabilization in the grid collider is disabled [High, Medium]

`bias_factor` and `dt` are accepted but unused, and the push-out expression is
multiplied by zero. The projection prevents additional inward velocity but does
not remove existing penetration from a stationary node or particle.

A bounded Baumgarte-style normal bias may be added, but it should remain
separate from the geometric particle projection described below.

### 7. Delta correction can shift particles into an SDF [High, Easy-Medium]

Delta correction runs after grid contact and particle advection, but its final
position is clamped only against the grid domain. It can therefore reintroduce
penetration after contact has already been resolved.

The agreed solution is an additional particle-level SDF projection immediately
after the delta shift. For a negative-inside SDF:

```python
dist = sdf.signed_distance(sdf_state, position)
normal = sdf.get_normal(sdf_state, position)
correction = maximum(particle_gap - dist, 0.0)
position = position + correction * normal
```

Requirements:

- Recompute distance and normal at the delta-shifted position; do not reuse the
  pre-G2P particle geometry cache.
- Use the true SDF distance, without the nodal `cell_size` offset.
- Apply only SDFs that are configured as colliders for the corresponding body
  and grid.
- For corners or intersecting SDFs, use a small number of sequential projection
  iterations because one projection can violate another constraint.
- Normally change position only. Grid contact already supplies the physical
  velocity and friction response, so a second velocity impulse risks applying
  contact twice.
- Clamp excessive delta displacement before projection if large corrections
  are possible.

Connectivity should be recomputed after both delta shifting and SDF projection,
not between them. Since connectivity is already recomputed at the start of the
next step, the end-of-step recomputation can likely be removed unless another
operation consumes it during the current step.

### 8. Documented S-FLIP controls are inactive [Medium, Medium-Hard]

`beta_min` and `beta_max` are stored but never used. Particle positions are
advanced using pure PIC grid velocity, so the implementation is not currently
the documented separable S-FLIP update.

The density/support-dependent position blend should either be implemented and
tested or the inactive parameters and claims should be removed.

### 9. CFL limiting does not limit particle displacement [Medium, Easy-Medium]

The stored blended particle velocity is clamped, but position is advanced with
the unclamped PIC grid velocity. A particle may therefore move farther than the
claimed fraction of one cell despite the clamp.

The position-advection velocity must be limited consistently. This velocity
clamp is a regularization and does not replace a timestep restriction based on
wave speed and velocity-gradient stability.

### 10. Multi-body particle-SDF geometry loop is malformed [High, Medium]

`_get_particle_sdfs()` loops over couplings and then loops over all material
point sets while retaining an accumulator sized for the outer coupling. This
duplicates work, mixes union masks between bodies, and can produce shape errors
when bodies have different particle counts.

Each active particle set should be processed once, with a fresh union mask of
its own size.

### 11. Builder friction argument is ignored [High, Very easy]

`SimBuilder.add_sdf_collider(friction=...)` does not pass `friction` to the
`SDFCollider` constructor. The requested value is therefore replaced by the
collider default.

## Recommended timestep order

1. Update SDF kinematics to \(t+\Delta t\).
2. Compute particle-grid connectivity and SDF geometry.
3. Transfer particle mass, momentum, and force to the grid.
4. Integrate grid forces.
5. Apply grid-level SDF velocity contact and friction.
6. Transfer grid quantities to particles and advect particles.
7. Perform the constitutive update.
8. Apply delta correction.
9. Recompute particle SDF geometry and project shifted particles out of active
   colliders.
10. Recompute connectivity only if it is needed again before the next step.

## Recommended repair order

1. Complete the reference-volume/density rename. [Critical]
2. Accumulate nodal forces across couplings. [Critical]
3. Use `c.s_idx` consistently for AFLIP state. [Critical]
4. Correct the standard-USL velocity-gradient outer product. [High]
5. Pass builder friction into `SDFCollider`. [High]
6. Repair the multi-body particle-SDF loop. [High]
7. Add post-delta particle SDF projection. [High]
8. Decide and document the nodal contact-band formulation. [High]
9. Add bounded penetration stabilization if required. [High]
10. Implement or remove the inactive S-FLIP controls. [Medium]
11. Make position advection consistent with CFL limiting. [Medium]

## Verification status

- Direct contact checks confirmed the expected frictionless, frictional,
  separating, moving-wall, and outside-contact velocity projections.
- Minimal current-API solver smoke tests confirmed the missing
  `volume0_stack` and `density0_stack` runtime failures.
- The full test suite currently stops during collection because tests still use
  removed APIs such as `GridState` and outdated constitutive-law arguments.
- A targeted test run produced ten failures, primarily from obsolete
  `GridState`, `L_stack`, and missing `volume_ref_stack` usage.

Before numerical validation, the tests should be migrated to the current state
and builder APIs. New regression tests should cover rigid rotation, multiple
bodies sharing a grid, nonmatching particle/solver indices, stationary and
moving SDF contact, configured friction, deep penetration, corners, and
post-delta SDF projection.
