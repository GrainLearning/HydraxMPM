# Copyright (c) 2024, Retiefasuarus
# SPDX-License-Identifier: BSD-3-Clause
#
# Part of HydraxMPM: https://github.com/GrainLearning/HydraxMPM

# -*- coding: utf-8 -*-

import equinox as eqx
import jax
import jax.numpy as jnp

from .constitutive_law import ConstitutiveLawState
from .constitutive_law import ConstitutiveLaw
from .constitutive_law import MaterialParams

from ..material_points.material_points import MaterialPointState

from jaxtyping import Float, Array

class LinearElasticHEState(ConstitutiveLawState):
    """
    State for Large Strain Linear Elasticity (Hyperelastic).
    We store the elastic Left Cauchy-Green tensor 'be'.
    """

    be_stack: Float[Array, "num_points 3 3"]


class LinearElasticHEParams(MaterialParams):
    bulk_modulus: float | Float[Array, ""]
    poisson_ratio: float | Float[Array, ""]


class LinearElasticHE(ConstitutiveLaw[LinearElasticHEState, None]):
    """Finite-strain quadratic Hencky elastic material."""

    params: LinearElasticHEParams | MaterialParams
    shear_modulus: float | Float[Array, ""]

    tension_cutoff: bool = eqx.field(static=True, default=True)
    debug_convergence: bool = eqx.field(static=True, default=False)

    def __init__(
        self,
        *,
        params: LinearElasticHEParams | MaterialParams,
        tension_cutoff: bool = False,
        debug_convergence: bool = False,
    ) -> None:
        self.params = params
        E = 3.0 * params.bulk_modulus * (1.0 - 2.0 * params.poisson_ratio)
        self.shear_modulus = E / (2.0 * (1.0 + params.poisson_ratio))
        self.tension_cutoff = tension_cutoff
        self.debug_convergence = debug_convergence

    def density_from_pressure(self, pressure_stack, density_ref_stack, law_state=None):
        """Return density for the constant-bulk-modulus Hencky EOS."""
        del law_state
        return density_ref_stack * jnp.exp(pressure_stack / self.params.bulk_modulus)

    def pressure_from_density(self, density_stack, density_ref_stack, law_state=None):
        """Return pressure for the constant-bulk-modulus Hencky EOS."""
        del law_state
        density_ratio = density_stack / jnp.maximum(density_ref_stack, 1e-12)
        return self.params.bulk_modulus * jnp.log(jnp.maximum(density_ratio, 1e-12))

    def create_state(
        self,
        mp_state: MaterialPointState,
        initial: None = None,
    ) -> LinearElasticHEState:
        """Create the constitutive state from a material-point state."""
        del initial
        return self.create_state_from_stress(mp_state.stress_stack)

    def create_state_from_stress(
        self,
        stress_stack: Float[Array, "num_points 3 3"],
    ) -> LinearElasticHEState:
        """Initialize internal variables directly from a stress stack."""

        def invert_stress(tau):

            p_tau = jnp.trace(tau) / 3.0

            s_tau = tau - p_tau * jnp.eye(3)

            eps_v = p_tau / jnp.maximum(self.params.bulk_modulus, 1e-12)
            eps_d = s_tau / jnp.maximum(2.0 * self.shear_modulus, 1e-12)

            # Total strain tensor
            eps_total = eps_d + (1.0 / 3.0) * eps_v * jnp.eye(3)

            return jax.scipy.linalg.expm(-2.0 * eps_total)

        be_initial = jax.vmap(invert_stress)(stress_stack)
        return LinearElasticHEState(be_stack=be_initial)

    def _update_stress(
        self,
        F_inc: Float[Array, "3 3"],
        stress_prev: Float[Array, "3 3"],
        density: float | Float[Array, ""],
        density_ref: float | Float[Array, ""],
        state_prev: LinearElasticHEState,
        dt: float | Float[Array, ""],
    ) -> tuple[Float[Array, "3 3"], LinearElasticHEState]:
        del stress_prev, density, density_ref, dt
        be_prev = state_prev.be_stack

        be_next = F_inc @ be_prev @ F_inc.T

        eigvals, V = jnp.linalg.eigh(be_next)
        eigvals = jnp.maximum(eigvals, 1e-12)  # Numerical stability

        # Hencky Strain (Compression Positive)
        eps_e = -0.5 * jnp.log(eigvals)
        eps_e_v = jnp.sum(eps_e)
        eps_e_q = eps_e - (eps_e_v / 3.0)

        # Stress Update
        p = self.params.bulk_modulus * eps_e_v

        s = 2.0 * self.shear_modulus * eps_e_q
        stress_principal = s + p

        # Reconstruct Kirchhoff Stress Tensor & elastic strain
        tau = (V * stress_principal) @ V.T
        be_next = (V * jnp.exp(-2.0 * eps_e)) @ V.T

        # Handle tension cut-off (no negative pressure)
        if self.tension_cutoff:
            is_tension = p <= 1e-6
            stress_next, be_next = jax.lax.cond(
                is_tension,
                lambda: (jnp.zeros((3, 3)), jnp.eye(3)),
                lambda: (tau, be_next),
            )
        else:
            stress_next = tau

        return stress_next, LinearElasticHEState(be_stack=be_next)

    def get_dt_crit(
        self,
        material_points_state: MaterialPointState,
        cell_size: float,
        alpha: float = 0.5,
    ) -> Float[Array, ""]:
        """
        CFL condition based on P-wave speed.
        v_p = sqrt( (bulk_modulus + 4/3G) / density )
        """
        density = material_points_state.mass_stack / material_points_state.volume_stack

        # Dilational wave speed
        # constrained modulus M = bulk_modulus + 4/3G
        M = self.params.bulk_modulus + (4.0 / 3.0) * self.shear_modulus
        c_dil = jnp.sqrt(M / density)

        # Particle velocity
        vel_mag = jnp.linalg.norm(material_points_state.velocity_stack, axis=1)

        max_signal_speed = jnp.max(c_dil + vel_mag)

        return (alpha * cell_size) / (max_signal_speed + 1e-9)
