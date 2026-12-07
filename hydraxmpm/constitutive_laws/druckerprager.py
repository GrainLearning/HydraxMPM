# Copyright (c) 2024, Retiefasuarus
# SPDX-License-Identifier: BSD-3-Clause
#
# Part of HydraxMPM: https://github.com/GrainLearning/HydraxMPM

# -*- coding: utf-8 -*-

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array

from .constitutive_law import ConstitutiveLaw, ConstitutiveLawState, MaterialParams
from ..material_points.material_points import MaterialPointState
from ..utils.math_helpers import (
    get_dev_strain,
    get_J2,
    get_volumetric_strain,
    get_pressure,
    get_dev_stress,
    get_sym_tensor,
    get_spin_tensor,
    get_jaumann_increment,
)


class DruckerPragerState(ConstitutiveLawState):
    """Drucker--Prager state with stacked or point-level leading dimensions."""

    eps_e_stack: Float[Array, "... 3 3"]
    eps_p_acc_stack: Float[Array, "..."]
    p_initial_stack: Float[Array, "..."]


class DruckerPragerParams(MaterialParams):
    bulk_modulus: float | Float[Array, ""]
    poisson_ratio: float | Float[Array, ""]
    mu_1: float | Float[Array, ""]
    mu_2: float | Float[Array, ""] = 0.0
    c0: float | Float[Array, ""] = 0.0
    mu_1_hat: float | Float[Array, ""] = 0.0
    H: float | Float[Array, ""] = 0.0
    density_cutoff: float | Float[Array, ""] = 1000.0
    grain_density: float | Float[Array, ""] = 1.0


class DruckerPrager(ConstitutiveLaw[DruckerPragerState, None]):
    """
    Non-associated Drucker-Prager model with linear hardening and
    isotropic linear elasticity. Follows return mapping algorithm described in [1].


    - [1] de Souza Neto, Eduardo A., Djordje Peric, and David RJ Owen. Computational methods for plasticity: theory and applications. John Wiley & Sons, 2008.
    """

    debug_convergence: bool = eqx.field(static=True, default=False)
    params: DruckerPragerParams | MaterialParams
    shear_modulus: float | Float[Array, ""]

    def __init__(
        self,
        *,
        params: DruckerPragerParams | MaterialParams,
        debug_convergence: bool = False,
    ):
        self.params = params
        E = 3.0 * params.bulk_modulus * (1.0 - 2.0 * params.poisson_ratio)
        self.shear_modulus = E / (2.0 * (1.0 + params.poisson_ratio))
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

    def specific_volume_from_density(self, density_stack):
        """Return dimensionless granular specific volume grain_density / rho."""
        return self.params.grain_density / jnp.maximum(density_stack, 1e-12)

    def density_from_specific_volume(self, specific_volume_stack):
        """Return bulk density from dimensionless granular specific volume."""
        return self.params.grain_density / jnp.maximum(specific_volume_stack, 1e-12)

    def create_state(
        self,
        mp_state: MaterialPointState,
        initial: None = None,
    ) -> DruckerPragerState:
        """Initialize internal variables from a material-point state."""
        del initial
        return self.create_state_from_stress(mp_state.stress_stack)

    def create_state_from_stress(
        self,
        stress_stack: Float[Array, "num_points 3 3"],
    ) -> DruckerPragerState:
        """Initialize internal variables directly from a stress stack."""
        num_points = stress_stack.shape[0]

        # Initial pressure from the material point state
        p_initial_stack = jax.vmap(get_pressure)(stress_stack)
        dev_stress_stack = jax.vmap(get_dev_stress)(stress_stack, p_initial_stack)
        eps_e_stack = dev_stress_stack / (2.0 * self.shear_modulus)

        return DruckerPragerState(
            eps_e_stack=eps_e_stack,
            eps_p_acc_stack=jnp.zeros(num_points),
            p_initial_stack=p_initial_stack,
        )

    def _update_stress(
        self,
        F_inc: Float[Array, "3 3"],
        stress_prev: Float[Array, "3 3"],
        density: float | Float[Array, ""],
        density_ref: float | Float[Array, ""],
        state_prev: DruckerPragerState,
        dt: float | Float[Array, ""],
    ) -> tuple[Float[Array, "3 3"], DruckerPragerState]:
        is_connected = density >= self.params.density_cutoff
        F_inc = jnp.where(is_connected, F_inc, jnp.eye(3))
        density = jnp.where(is_connected, density, density_ref)

        eps_e_prev = jnp.where(is_connected, state_prev.eps_e_stack, jnp.zeros((3, 3)))
        eps_p_acc_prev = state_prev.eps_p_acc_stack
        p_ref = state_prev.p_initial_stack

        # kinematics
        # compression positive
        L = (jnp.eye(3) - F_inc) / dt
        D = get_sym_tensor(L)
        W = get_spin_tensor(L)
        deps = D * dt

        # objective rate correction (Jaumann)
        # Rotates previous tensors to current configuration
        eps_e_prev_rot = get_jaumann_increment(eps_e_prev, W, dt)

        # elastic Predictor
        eps_e_tr = eps_e_prev_rot + deps
        vol_e_tr = get_volumetric_strain(eps_e_tr)
        dev_e_tr = get_dev_strain(eps_e_tr, vol_e_tr)

        p_tr = (self.params.bulk_modulus * vol_e_tr) + p_ref
        s_tr = 2.0 * self.shear_modulus * dev_e_tr
        # Use +eps instead of maximum(.,eps) so the gradient is finite when J2->0
        sqrt_J2_tr = jnp.sqrt(get_J2(dev_stress=s_tr) + 1e-12)

        # linear hardening cohesion
        c = self.params.c0 + self.params.H * eps_p_acc_prev
        yf = sqrt_J2_tr - self.params.mu_1 * p_tr - self.params.mu_2 * c

        is_ep = yf > 0.0

        def elastic_update():
            stress = s_tr + p_tr * jnp.eye(3)
            return stress, eps_e_tr, eps_p_acc_prev

        def plastic_update():
            # return mapping for non-associated Drucker-Prager

            # Pull to Cone
            pmulti = yf / (
                self.shear_modulus
                + self.params.bulk_modulus * self.params.mu_1 * self.params.mu_1_hat
                + self.params.H * self.params.mu_2 * self.params.mu_2
            )

            p_cone = p_tr - self.params.bulk_modulus * pmulti * self.params.mu_1_hat
            sqrt_J2_cone = sqrt_J2_tr - self.shear_modulus * pmulti

            # If sqrt_J2_cone < 0, we hit the apex
            is_apex = sqrt_J2_cone < 0.0

            def pull_to_cone():
                s_cone = s_tr * (1.0 - (self.shear_modulus * pmulti) / sqrt_J2_tr)
                eps_p_acc_cone = eps_p_acc_prev + self.params.mu_2 * pmulti
                stress_cone = s_cone + p_cone * jnp.eye(3)

                # Reconstruct elastic strain
                eps_e_v_cone = (p_cone - p_ref) / self.params.bulk_modulus
                eps_e_d_cone = s_cone / (2.0 * self.shear_modulus)
                eps_e_cone = eps_e_d_cone + (1.0 / 3.0) * eps_e_v_cone * jnp.eye(3)

                return stress_cone, eps_e_cone, eps_p_acc_cone

            def pull_to_apex():
                # at Apex: sqrt_J2 = 0 and  p = - (mu_2/mu_1) * c
                # This requires solving for volumetric plastic strain increment
                # or linear hardening: p_next = p_tr - bulk_modulus*deps_p_v
                alpha = self.params.mu_2 / jnp.maximum(self.params.mu_1, 1e-8)

                # Solve deps_p_v
                deps_p_v = (
                    self.params.mu_1 * p_tr
                    + self.params.mu_2
                    * (self.params.c0 + self.params.H * eps_p_acc_prev)
                ) / jnp.maximum(
                    self.params.bulk_modulus * self.params.mu_1
                    - self.params.H * self.params.mu_2 * alpha,
                    1e-12,
                )

                p_apex = p_tr - self.params.bulk_modulus * deps_p_v
                eps_p_acc_apex = eps_p_acc_prev + alpha * deps_p_v

                stress_apex = +p_apex * jnp.eye(3)
                eps_e_v_apex = (p_apex - p_ref) / self.params.bulk_modulus
                eps_e_apex = (1.0 / 3.0) * eps_e_v_apex * jnp.eye(3)

                return stress_apex, eps_e_apex, eps_p_acc_apex

            return jax.lax.cond(is_apex, pull_to_apex, pull_to_cone)

        # disconnection/vacuum check (stress-free assumption)
        stress_next, eps_e_next, eps_p_acc_next = jax.lax.cond(
            is_connected,
            lambda: jax.lax.cond(is_ep, plastic_update, elastic_update),
            lambda: (jnp.zeros((3, 3)), jnp.zeros((3, 3)), eps_p_acc_prev),
        )

        state_next = DruckerPragerState(
            eps_e_stack=eps_e_next,
            eps_p_acc_stack=eps_p_acc_next,
            p_initial_stack=p_ref,
        )

        J = density_ref / jnp.maximum(density, 1e-9)
        return jnp.where(is_connected, J * stress_next, jnp.zeros((3, 3))), state_next

    def get_dt_crit(
        self, mp_state: MaterialPointState, cell_size: float, alpha: float = 0.5
    ) -> Float[Array, ""]:
        """Critical timestep for stability based on P-wave speed."""

        c_p = jnp.sqrt(
            (self.params.bulk_modulus + (4.0 / 3.0) * self.shear_modulus)
            / mp_state.density_stack
        )
        vel_mag = jnp.linalg.norm(mp_state.velocity_stack, axis=1)
        max_speed = jnp.max(c_p + vel_mag)

        return (alpha * cell_size) / (max_speed + 1e-9)
