# Copyright (c) 2024, Retiefasuarus
# SPDX-License-Identifier: BSD-3-Clause
#
# Part of HydraxMPM: https://github.com/GrainLearning/HydraxMPM

# -*- coding: utf-8 -*-

from typing import Optional
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array

from .constitutive_law import (
    ConstitutiveLawState,
    ConstitutiveLaw,
    MaterialParams,
    Convergence,
    dummy_convergence,
)
from ..material_points.material_points import MaterialPointState


@jax.custom_jvp
def safe_eigh(A):
    w, v = jnp.linalg.eigh(A)
    return w, v


@safe_eigh.defjvp
def _safe_eigh_jvp(primals, tangents):
    (A,) = primals
    (dA,) = tangents
    dA_sym = 0.5 * (dA + jnp.swapaxes(dA, -1, -2))
    w, v = jnp.linalg.eigh(A)
    vt_dA_v = jnp.matmul(jnp.swapaxes(v, -1, -2), jnp.matmul(dA_sym, v))
    dw = jnp.diagonal(vt_dA_v, axis1=-2, axis2=-1)
    diff = w[..., None, :] - w[..., :, None]

    safe_diff = jnp.where(jnp.abs(diff) > 1e-12, diff, 1.0)
    inv_diff = jnp.where(jnp.abs(diff) > 1e-12, 1.0 / safe_diff, 0.0)
    eye_mask = 1.0 - jnp.eye(A.shape[-1], dtype=A.dtype)
    F_mat = inv_diff * eye_mask
    dv = jnp.matmul(v, F_mat * vt_dA_v)
    return (w, v), (dw, dv)


class DruckerPragerHEState(ConstitutiveLawState):
    be_stack: Float[Array, "... 3 3"]
    eps_v_pradhana_stack: Float[Array, "..."]
    convergence: Optional[Convergence] = None


class DruckerPragerHEParams(MaterialParams):
    bulk_modulus: float | Float[Array, ""]
    poisson_ratio: float | Float[Array, ""]
    M_csl: float | Float[Array, ""]
    grain_density: float | Float[Array, ""] = 1.0
    c0: float | Float[Array, ""] = 0.0
    cohesion_factor: float | Float[Array, ""] = 1.0
    density_cutoff: float | Float[Array, ""] = 1000.0


class DruckerPragerHE(ConstitutiveLaw[DruckerPragerHEState, None]):
    """
    Non-associated Drucker-Prager model with linear hardening and
    isotropic linear elasticity. Follows return mapping algorithm described in [1].


    - [1] de Souza Neto, Eduardo A., Djordje Peric, and David RJ Owen. Computational methods for plasticity: theory and applications. John Wiley & Sons, 2008.
    """

    # Return mapping
    NUM_NEWTON_ITERS = 5
    NUM_RESIDUALS = 1
    NUM_UNKNOWNS = 1

    params: DruckerPragerHEParams | MaterialParams
    shear_modulus: float | Float[Array, ""]
    debug_convergence: bool = eqx.field(static=True, default=False)

    def __init__(
        self,
        *,
        params: DruckerPragerHEParams | MaterialParams,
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
    ) -> DruckerPragerHEState:
        del initial
        return self.create_state_from_stress(mp_state.stress_stack)

    def create_state_from_stress(
        self,
        stress_stack: Float[Array, "num_points 3 3"],
    ) -> DruckerPragerHEState:
        """Initialize internal variables directly from a stress stack."""

        def invert_stress(tau):

            p_tau = jnp.trace(tau) / 3.0

            s_tau = tau - p_tau * jnp.eye(3)

            eps_v = p_tau / jnp.maximum(self.params.bulk_modulus, 1e-12)
            eps_d = s_tau / jnp.maximum(2.0 * self.shear_modulus, 1e-12)

            # Total strain tensor
            eps_total = eps_d + (1.0 / 3.0) * eps_v * jnp.eye(3)

            return jax.scipy.linalg.expm(-2.0 * eps_total)

        convergence = None
        if self.debug_convergence:
            jacobians = jnp.zeros(
                (
                    stress_stack.shape[0],
                    self.NUM_NEWTON_ITERS,
                    self.NUM_UNKNOWNS,
                    self.NUM_UNKNOWNS,
                )
            )
            residuals = jnp.zeros(
                (stress_stack.shape[0], self.NUM_NEWTON_ITERS, self.NUM_RESIDUALS)
            )
            unknowns = jnp.zeros(
                (stress_stack.shape[0], self.NUM_NEWTON_ITERS, self.NUM_UNKNOWNS)
            )

            convergence = Convergence(
                residuals=residuals,
                unknowns=unknowns,
                jacobians=jacobians,
            )

        be_initial = jax.vmap(invert_stress)(stress_stack)
        eps_v_init = jnp.zeros(stress_stack.shape[0])

        return DruckerPragerHEState(
            be_stack=be_initial,
            convergence=convergence,
            eps_v_pradhana_stack=eps_v_init,
        )

    def _update_stress(
        self,
        F_inc: Float[Array, "3 3"],
        stress_prev: Float[Array, "3 3"],
        density: float | Float[Array, ""],
        density_ref: float | Float[Array, ""],
        state_prev: DruckerPragerHEState,
        dt: float | Float[Array, ""],
    ) -> tuple[Float[Array, "3 3"], DruckerPragerHEState]:
        del stress_prev, density_ref, dt

        is_connected = density >= self.params.density_cutoff
        F_inc_safe = jnp.where(is_connected, F_inc, jnp.eye(3))
        be_prev = jnp.where(is_connected, state_prev.be_stack, jnp.eye(3))
        eps_v_pradhana_prev = state_prev.eps_v_pradhana_stack

        cohesion_intercept = self.params.cohesion_factor * self.params.c0
        cohesion_pressure = cohesion_intercept / jnp.maximum(self.params.M_csl, 1e-12)
        be_tr = F_inc_safe @ be_prev @ F_inc_safe.T

        eigvals, V = safe_eigh(0.5 * (be_tr + be_tr.T))
        eigvals = jnp.maximum(eigvals, 1e-12)

        # Hencky Strain (Compression Positive)
        eps_e_tr = -0.5 * jnp.log(eigvals)
        eps_e_v_tr = jnp.sum(eps_e_tr)
        eps_e_q_tr = eps_e_tr - (eps_e_v_tr / 3.0)

        # Predictor Kirchhoff Stress
        p_tr_raw = self.params.bulk_modulus * eps_e_v_tr

        # p_tr = self.bulk_modulus * eps_e_v_tr

        p_prad = self.params.bulk_modulus * eps_v_pradhana_prev
        # p_tr = p_tr_raw + p_prad
        p_tr = p_tr_raw

        s_tr = 2.0 * self.shear_modulus * eps_e_q_tr

        sqrt_J2_tr = jnp.sqrt(0.5 * jnp.sum(s_tr**2) + 1e-12)
        q_tr = jnp.sqrt(3.0) * sqrt_J2_tr

        # Drucker-Prager Yield
        yf = q_tr - self.params.M_csl * p_tr - cohesion_intercept

        is_ep = yf > 0.0
        # is_tension = p_tr <= 1e-6
        is_tension = p_tr <= -cohesion_pressure

        def apex_projection():
            p_target = -cohesion_pressure
            eps_v_pred_next = (p_target - p_tr_raw) / self.params.bulk_modulus
            convergence = None
            if self.debug_convergence:
                convergence = dummy_convergence(
                    self.debug_convergence,
                    self.NUM_NEWTON_ITERS,
                    self.NUM_RESIDUALS,
                    self.NUM_UNKNOWNS,
                )
            return jnp.zeros((3, 3)), jnp.eye(3), eps_v_pred_next, convergence

        def elastic_update():

            stress_principal = s_tr + p_tr
            tau_next = (V * stress_principal) @ V.T
            be_next = (V * jnp.exp(-2.0 * eps_e_tr)) @ V.T

            convergence = None
            if self.debug_convergence:
                convergence = dummy_convergence(
                    self.debug_convergence,
                    self.NUM_NEWTON_ITERS,
                    self.NUM_RESIDUALS,
                    self.NUM_UNKNOWNS,
                )
            return tau_next, be_next, 0.0, convergence

        def pull_to_ys():
            # 1. Closed-form projection
            # The yield surface has a cohesion-dependent q intercept.
            # The solution where res = 0 is simply:
            q_next = self.params.M_csl * p_tr + cohesion_intercept

            # Ensure q_next is not negative at the apex.
            q_next = jnp.maximum(q_next, 0.0)

            # 2. Scale the deviatoric stress
            # s_next / s_tr = q_next / q_tr
            scaling = q_next / jnp.maximum(q_tr, 1e-12)
            s_next = s_tr * scaling

            # 3. Update the elastic strains
            # Assuming p_tr remains constant (as in your Newton version)
            eps_e_next = (s_next / (2.0 * self.shear_modulus)) + (
                p_tr / (3.0 * self.params.bulk_modulus)
            )

            # 4. Reconstruct Stress and be
            stress_principal = s_next + p_tr
            tau_next = (V * stress_principal) @ V.T
            be_next = (V * jnp.exp(-2.0 * eps_e_next)) @ V.T

            # Dummy convergence for API compatibility
            convergence = None
            if self.debug_convergence:
                convergence = dummy_convergence(
                    self.debug_convergence,
                    self.NUM_NEWTON_ITERS,
                    self.NUM_RESIDUALS,
                    self.NUM_UNKNOWNS,
                )

            return tau_next, be_next, 0.0, convergence

        # def pull_to_ys():
        #     # https://github.com/patrick-kidger/optimistix/issues/132
        #     # Here we have safe values to avoid nan during compile time
        #     # safe_mask = lambda x, default: jnp.where(is_ep, x, default)
        #     q_tr_safe = jnp.maximum(q_tr, 1e-6)

        #     # using logarithmic critical state pressure for better numerical stability
        #     # u_p_tr=jnp.log(p_tr)

        #     def residuals(x_vec):
        #         pmulti = x_vec[0]
        #         q_next = q_tr - 3.0 * self.shear_modulus * pmulti

        #         # res_yf = (q_next - self.M_csl * p_tr) / self.bulk_modulus
        #         res_yf = (q_next - self.M_csl * (p_tr + cohesion)) / self.bulk_modulus

        #         return jnp.atleast_1d(res_yf), q_next

        #     def step_fn(carry, _):

        #         R_func = lambda x: residuals(x)[0]

        #         # Forward mode AD for jacobian
        #         J = jax.jacfwd(R_func)(carry)
        #         R = R_func(carry)

        #         dx = jnp.linalg.solve(J + jnp.eye(J.shape[0]) * 1e-12, -R)
        #         dx = dx.reshape(carry.shape)

        #         x_new = carry + dx

        #         is_bad = jnp.any(jnp.isnan(x_new)) | jnp.any(jnp.isinf(x_new))
        #         x_new = jnp.where(is_bad, carry, x_new)

        #         convergence = None
        #         if self.debug_convergence:
        #             convergence = Convergence(
        #                 residuals=R,
        #                 unknowns=x_new,
        #                 jacobians=J,
        #             )
        #         return x_new, convergence

        #     x_init = jnp.array([0.0])

        #     # solve
        #     x_final, convergence = jax.lax.scan(
        #         step_fn, x_init, None, length=5, unroll=True
        #     )

        #     _, aux = residuals(x_final)
        #     pmulti_f = x_final

        #     q_next = aux

        #     s_next = s_tr * (q_next / jnp.maximum(q_tr, 1e-12))

        #     eps_e_next = (s_next / (2.0 * self.shear_modulus)) + (p_tr / (3.0 * self.bulk_modulus))

        #     stress_principal = s_next + p_tr
        #     tau_next = (V * stress_principal) @ V.T

        #     be_next = (V * jnp.exp(-2.0 * eps_e_next)) @ V.T

        #     return tau_next, be_next, convergence

        stress_ep, be_ep, eps_v_pradhana, convergence = jax.lax.cond(
            is_tension,
            apex_projection,
            lambda: jax.lax.cond(is_ep, pull_to_ys, elastic_update),
        )

        stress_next = jnp.where(is_connected, stress_ep, jnp.zeros((3, 3)))
        be_next = jnp.where(is_connected, be_ep, jnp.eye(3))

        state_next = DruckerPragerHEState(
            be_stack=be_next,
            eps_v_pradhana_stack=eps_v_pradhana,
            convergence=convergence,
        )
        return stress_next, state_next

    def get_dt_crit(
        self, mp_state: MaterialPointState, cell_size: float, alpha: float = 0.5
    ):
        """Critical timestep for stability based on P-wave speed."""
        rho_stack = mp_state.density_stack

        c_p = jnp.sqrt(
            (self.params.bulk_modulus + (4.0 / 3.0) * self.shear_modulus) / rho_stack
        )

        vel_mag = jnp.sqrt(jnp.sum(mp_state.velocity_stack**2, axis=1) + 1e-12)
        max_speed = jnp.max(c_p + vel_mag)

        return (alpha * cell_size) / (max_speed + 1e-9)
