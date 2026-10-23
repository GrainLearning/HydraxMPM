# Copyright (c) 2024, Retiefasuarus
# SPDX-License-Identifier: BSD-3-Clause
#
# Part of HydraxMPM: https://github.com/GrainLearning/HydraxMPM

# -*- coding: utf-8 -*-

# pyright: ignore
# ruff: noqa
from typing import Tuple, Optional, Self
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array

from .constitutive_law import ConstitutiveLaw, ConstitutiveLawState
from ..material_points.material_points import MaterialPointState


def get_q_p_steady_star(params, dot_eps_q_star, v, d_k_n):
    # dot_eps_q_star = dot_eps_q_star * jnp.sqrt(3.0)

    p_v_star = params.p_v * d_k_n
    p_jammed_star = p_v_star * ((params.gamma / v) ** (1.0 / params.lam) - 1.0)

    p_unjammed_star = (dot_eps_q_star / (params.I_v * jnp.log(v / params.gamma))) ** 2

    p_guess_star = jnp.where(v < params.gamma, p_jammed_star, p_unjammed_star)

    # u_p_guess = jnp.log(p_guess_star)
    u_p_guess = jnp.log(jnp.array(10**-4))

    def residual(u_p):
        p_star = jnp.exp(u_p)

        # v_p_s = (p_v_star / (p_star + p_v_star))^lam
        v_p_s = (p_v_star / (p_star + p_v_star)) ** params.lam

        # I^p = dot_eps_q_star / sqrt(p_star)
        I_p = dot_eps_q_star / jnp.sqrt(p_star)
        v_I = jnp.exp(I_p / params.I_v)

        v_guess = params.gamma * v_p_s * v_I

        res = jnp.log(v) - jnp.log(v_guess)
        return res

    def step_fn(carry, _):
        R = residual(carry)
        J = jax.grad(residual)(carry)
        dx = -R / (J + 1e-3)
        # dx = jnp.clip(dx, -5.0, 5.0)
        x_new = carry + dx * 0.5
        convergence = Convergence(residuals=R, unknowns=x_new, jacobians=J)
        return x_new, convergence

    u_p_final, convergence = jax.lax.scan(
        step_fn, u_p_guess, None, length=20, unroll=True
    )
    p_final_star = jnp.exp(u_p_final)

    I_p = dot_eps_q_star / jnp.sqrt(p_final_star)

    M_I = 1 + I_p * (params.M_inf / params.M_csl - 1) / (params.I_M + I_p)

    q_final_star = params.M_csl * M_I * p_final_star
    return p_final_star, q_final_star, convergence


###########################################################################
#  Product functions
###########################################################################


def get_v_soft(*, params, p_s):
    """
    Compute specific volume on the Critical State Line (CSL).
    """
    return (1 + p_s / params.p_v) ** (-params.lam)


def get_v_xi(*, params, xi):
    """Compressibility specific volume correction function"""
    # v_ξ = ξ^κ
    return xi**params.kap


def get_M_ss(params, I, p):
    inert = 1 + I * (params.M_inf / params.M_csl - 1) / (params.I_M + I)
    return params.M_csl * inert


def get_M_xi(*, xi, A, B):
    """Get modified cam clay product correction function"""
    # M_ξ   = (1 - α + αξ) · √[1 - ((1 - ξ) / (1 - 2ξ₀ + ξ))²]
    #       = B · √[1 - ((1 - ξ) / A)²]
    sqrt_term = 1.0 - ((1.0 - xi) / A) ** 2
    sqrt_term = jnp.sqrt(sqrt_term)
    return B * sqrt_term


def get_v_ss(params, I, p):
    softness = (1 + p / params.p_v) ** (-params.lam)
    inertia = jnp.exp(I / params.I_v)
    return params.gamma * softness * inertia


# needed?
def get_v_R(*, params, R):
    return R ** (params.lam - params.kap)


###########################################################################
#  Elasticity
###########################################################################


def get_K(*, params, p):
    """Get pressure dependent bulk modulus"""
    K = (p + params.p_v) / params.kap
    # K = p/params.kap
    return K


def get_G(*, params, p):
    """Get shear modulus"""

    C = 3 * (1 - 2 * params.nu) / (2 * (1 + params.nu))

    K = (p + params.p_v) / params.kap

    return C * K


def get_eps_v_e(*, params, p):
    return params.kap * jnp.log1p(p / params.p_v)


def get_p_from_eps_v_e(*, params, eps_v_e):
    return params.p_v * jnp.expm1(eps_v_e / params.kap)


def get_eps_q_e_tensor(*, s, G):
    #  ε_qᵉ = s / (2G)
    return s / (2.0 * G)


def get_s_from_eps_q_e_tensor(*, eps_q_e_tensor, G):
    return 2.0 * G * eps_q_e_tensor


###########################################################################
#  Hardening / plastic strain evolution
###########################################################################


def get_eps_v_p_ri(*, params, p_s):
    # εᵥᵖ = (λ - κ) · ln(pₛ / pₕ)
    return (params.lam - params.kap) * jnp.log1p(p_s / params.p_v)


def get_p_s_from_eps_v_p_ri(*, params, eps_v_p):
    return params.p_v * jnp.expm1(eps_v_p / (params.lam - params.kap))


def get_eps_v_p_R(*, params, R):
    return -(params.lam - params.kap) * jnp.log(R / params.R_ref)


def get_R_from_eps_v_R(*, params, eps_v_p_R):
    arg = -eps_v_p_R / (params.lam - params.kap)
    return params.R_ref * jnp.exp(arg)


def get_M_I(*, params, I):
    return 1.0 + I * ((params.M_inf / params.M_csl - 1.0) / (params.I_M + I))


def get_M_r(*, params, R):
    """Potential-failure stress ratio normalized by the CSL stress ratio."""
    k = params.M_csl**2 / (12.0 * (3.0 - params.M_csl))
    return (6.0 / params.M_csl) / (jnp.sqrt(1.0 + R / k) + 1.0)


def get_eps_v_p_I(*, params, I):
    return -I / params.I_v


def get_I_from_eps_v_p_I(*, params, eps_v_p_I):
    return -params.I_v * eps_v_p_I


###########################################################################
#  State containers
###########################################################################


class Convergence(ConstitutiveLawState):
    residuals: Float[Array, "..."]
    unknowns: Float[Array, "..."]
    jacobians: Float[Array, "..."]


class ElastoPlasticInertialCurvedParams(eqx.Module):
    # Modified cam clay
    nu: float | Float[Array, ""] = 0.25
    M_csl: float | Float[Array, ""] = 1
    lam: float | Float[Array, ""] = 1
    kap: float | Float[Array, ""] = 0.5
    gamma: float | Float[Array, ""] = 1.0

    # curvature
    p_v: float | Float[Array, ""] = 0.3

    # liquifaction
    u: float | Float[Array, ""] = 0.0
    R_ref: float | Float[Array, ""] = 1.0

    # particle properties
    rho_p: float | Float[Array, ""] = 1.0
    d: float | Float[Array, ""] = 1.0

    # inertia
    M_inf: float = 1.0
    I_M: float = 1e20
    I_v: float = 1e3


class ElastoPlasticInertialCurvedState(ConstitutiveLawState):
    be_stack: Float[Array, "num_points 3 3"]
    eps_v_p_mcc_stack: Float[Array, "num_points"] = None
    eps_v_p_R_stack: Float[Array, "num_points"] = None
    eps_v_p_inert_stack: Float[Array, "num_points"] = None
    convergence: Optional[Convergence] = None


###########################################################################
#  Logic functions
###########################################################################


class ElastoPlasticInertialCurved(ConstitutiveLaw):
    NUM_NEWTON_ITERS = 10
    NUM_RESIDUALS = 4
    NUM_UNKNOWNS = 4
    debug_convergence: bool = eqx.field(static=True, default=False)
    params: ElastoPlasticInertialCurvedParams

    def __init__(
        self,
        *,
        params: ElastoPlasticInertialCurvedParams,
        debug_convergence: bool = False,
    ):
        self.params = params
        self.debug_convergence = debug_convergence

    def give_density_ref_stack(self):
        return jnp.atleast_1d(self.params.rho_p / self.params.gamma)

    def give_density_stack(
        self,
        p_stack,
        p_s_stack=None,
        R_stack=None,
        I_stack=None,
    ):

        if p_s_stack is None:
            p_s_stack = 0.5 * p_stack

        if R_stack is None:
            R_stack = jnp.ones_like(p_stack)

        if I_stack is None:
            I_stack = jnp.zeros_like(p_stack)

        v_I = jnp.exp(I_stack / self.params.I_v)

        xi_stack = p_s_stack / p_stack

        p_v_p = self.params.p_v / p_stack

        v_xi_lam = (p_v_p / (xi_stack + p_v_p)) ** self.params.lam

        v_xi_kap = ((xi_stack + p_v_p) / (1 + p_v_p)) ** self.params.kap

        v_R = R_stack ** (self.params.lam - self.params.kap)

        v = self.params.gamma * v_xi_lam * v_xi_kap * v_R * v_I

        return self.params.rho_p / v

    def create_state(
        self,
        stress_stack: Float[Array, "num_points 3 3"],
        p_s_stack: Float[Array, "num_points"] = None,
        R_stack: Float[Array, "num_points"] = None,
        I_stack: Float[Array, "num_points"] = None,
    ) -> ElastoPlasticInertialCurvedState:

        def invert_stress(tau):
            p = jnp.trace(tau) / 3.0

            s_tau = tau - p * jnp.eye(3)

            # p = jnp.maximum(p,1e-10)
            # non linear bulk and shear moduli
            G = get_G(params=self.params, p=p)

            # compute strains
            eps_v_e = get_eps_v_e(params=self.params, p=p)
            eps_q_e_tensor = s_tau / (2.0 * G)

            # Total strain tensor
            eps_total = eps_q_e_tensor + (1.0 / 3.0) * eps_v_e * jnp.eye(3)

            return jax.scipy.linalg.expm(-2.0 * eps_total), p

        be_initial, p_stack = jax.vmap(invert_stress)(stress_stack)

        if p_s_stack is None:
            p_s_stack = 0.5 * p_stack

        if R_stack is None:
            R_stack = jnp.ones_like(p_stack)

        if I_stack is None:
            I_stack = jnp.zeros_like(p_stack)

        eps_v_p_mcc_stack = get_eps_v_p_ri(params=self.params, p_s=p_s_stack)
        eps_v_p_R_stack = get_eps_v_p_R(params=self.params, R=R_stack)
        eps_v_p_inert_stack = get_eps_v_p_I(params=self.params, I=I_stack)

        convergence = None
        if self.debug_convergence:
            jacobians = jnp.zeros(
                (
                    p_stack.shape[0],
                    self.NUM_NEWTON_ITERS,
                    self.NUM_UNKNOWNS,
                    self.NUM_UNKNOWNS,
                )
            )
            residuals = jnp.zeros(
                (p_stack.shape[0], self.NUM_NEWTON_ITERS, self.NUM_RESIDUALS)
            )
            unknowns = jnp.zeros(
                (p_stack.shape[0], self.NUM_NEWTON_ITERS, self.NUM_UNKNOWNS)
            )

            convergence = Convergence(
                residuals=residuals,
                unknowns=unknowns,
                jacobians=jacobians,
            )
        # jax.debug.print("{be_initial}",be_initial=be_initial)
        return ElastoPlasticInertialCurvedState(
            be_stack=be_initial,
            eps_v_p_mcc_stack=eps_v_p_mcc_stack,
            eps_v_p_R_stack=eps_v_p_R_stack,
            eps_v_p_inert_stack=eps_v_p_inert_stack,
            convergence=convergence,
        )

    def update(
        self,
        mp_state: MaterialPointState,
        law_state: ElastoPlasticInertialCurvedState,
        dt: float | Float[Array, ""],
    ) -> Tuple[MaterialPointState, ElastoPlasticInertialCurvedState]:
        """Vectorized update."""

        (
            new_stress,
            new_be,
            new_eps_v_p_mcc_stack,
            new_eps_v_p_R_stack,
            new_eps_v_p_inert_stack,
            convergence,
        ) = jax.vmap(self._update_stress, in_axes=(0, 0, 0, 0, 0, 0, None))(
            mp_state.stress_stack,
            mp_state.F_inc_stack,
            law_state.eps_v_p_mcc_stack,
            law_state.eps_v_p_R_stack,
            law_state.eps_v_p_inert_stack,
            law_state.be_stack,
            dt,
        )

        new_law = eqx.tree_at(
            lambda l: (
                l.be_stack,
                l.eps_v_p_mcc_stack,
                l.eps_v_p_R_stack,
                l.eps_v_p_inert_stack,
                l.convergence,
            ),
            law_state,
            (
                new_be,
                new_eps_v_p_mcc_stack,
                new_eps_v_p_R_stack,
                new_eps_v_p_inert_stack,
                convergence,
            ),
        )

        new_mp = eqx.tree_at(lambda m: m.stress_stack, mp_state, (new_stress))

        return new_mp, new_law

    def _update_stress(
        self,
        stress_prev,
        F_inc,
        eps_v_p_mcc_prev,
        eps_v_p_R_prev,
        eps_v_p_inert_prev,
        be_prev,
        dt,
    ):

        def no_loading(_):
            convergence = None
            if self.debug_convergence:
                convergence = Convergence(
                    residuals=jnp.zeros((self.NUM_NEWTON_ITERS, self.NUM_RESIDUALS)),
                    unknowns=jnp.zeros((self.NUM_NEWTON_ITERS, self.NUM_UNKNOWNS)),
                    jacobians=jnp.zeros(
                        (self.NUM_NEWTON_ITERS, self.NUM_UNKNOWNS, self.NUM_UNKNOWNS)
                    ),
                )

            return (
                stress_prev,
                be_prev,
                eps_v_p_mcc_prev,
                eps_v_p_R_prev,
                eps_v_p_inert_prev,
                convergence,
            )

        def loading(_):
            return self._update_stress_loading(
                stress_prev,
                F_inc,
                eps_v_p_mcc_prev,
                eps_v_p_R_prev,
                eps_v_p_inert_prev,
                be_prev,
                dt,
            )

        is_no_loading = jnp.all(F_inc == jnp.eye(3, dtype=F_inc.dtype))

        return jax.lax.cond(is_no_loading, no_loading, loading, operand=None)

    def _update_stress_loading(
        self,
        stress_prev,
        F_inc,
        eps_v_p_mcc_prev,
        eps_v_p_R_prev,
        eps_v_p_inert_prev,
        be_prev,
        dt,
    ):

        def dummy_convergence():
            convergence = None
            if self.debug_convergence:
                convergence = Convergence(
                    residuals=jnp.zeros((self.NUM_NEWTON_ITERS, self.NUM_RESIDUALS)),
                    unknowns=jnp.zeros((self.NUM_NEWTON_ITERS, self.NUM_UNKNOWNS)),
                    jacobians=jnp.zeros(
                        (self.NUM_NEWTON_ITERS, self.NUM_UNKNOWNS, self.NUM_UNKNOWNS)
                    ),
                )
            return convergence

        # bᵉₜᵣ = F_Δ · bᵉₚᵣₑᵥ · F_Δᵀ (Trial elastic left Cauchy-Green tensor)
        be_tr = F_inc @ be_prev @ F_inc.T

        # bᵉₜᵣ → λᵢ, nᵢ (Spectral decomposition)
        eigvals, V = jnp.linalg.eigh(be_tr)
        eigvals = jnp.maximum(eigvals, 1e-25)

        # εᵉₜᵣ = -½ ln(λᵢ) (Trial Hencky strain eigenvalues)
        eps_e_tr = -0.5 * jnp.log(eigvals)

        # Continue to use bᵉ for the trial deviatoric elastic strain.
        eps_v_e_tr_be = jnp.sum(eps_e_tr)
        eps_q_e_tr = eps_e_tr - (eps_v_e_tr_be / 3.0)

        # Keep the low-pressure volumetric state out of bᵉ, whose diagonal
        # perturbation from identity can be smaller than float32 precision.
        p_prev = jnp.trace(stress_prev) / 3.0
        eps_v_e_prev = get_eps_v_e(params=self.params, p=p_prev)
        log_J_inc = jnp.linalg.slogdet(F_inc)[1]
        eps_v_e_tr = eps_v_e_prev - log_J_inc

        p_tr = get_p_from_eps_v_e(params=self.params, eps_v_e=eps_v_e_tr)

        # G_tr = get_G(params=self.params, K=K_tr)
        G_tr = get_G(params=self.params, p=p_tr)

        # sₜᵣ = 2Gₜᵣ · ε_qᵉₜᵣ
        s_tr = get_s_from_eps_q_e_tensor(eps_q_e_tensor=eps_q_e_tr, G=G_tr)

        # J₂ = 0.5 sₜᵣ : sₜᵣ
        sqrt_J2_tr = jnp.sqrt(jnp.maximum(0.5 * jnp.sum(s_tr**2), 1e-30))

        # qₜᵣ = √(3J₂)
        q_tr = jnp.sqrt(3.0) * sqrt_J2_tr

        R_prev = get_R_from_eps_v_R(params=self.params, eps_v_p_R=eps_v_p_R_prev)

        eps_v_p_prev = eps_v_p_mcc_prev + eps_v_p_R_prev

        # is_at_apex = (p_tr <= 1e-7) | ((p_tr + 1e-30) / (jnp.abs(q_tr) + 1e-30) < 1e-2)
        is_at_apex = p_tr <= 1e-30
        p_s_prev = get_p_s_from_eps_v_p_ri(
            params=self.params,
            eps_v_p=eps_v_p_mcc_prev,
        )

        pressure_resolution = jnp.finfo(p_tr.dtype).eps * self.params.p_v

        p_scale = jnp.maximum(
            jnp.maximum(jnp.abs(p_tr), jnp.abs(p_s_prev)),
            pressure_resolution,
        )
        q_tol = jnp.finfo(q_tr.dtype).eps * p_scale
        q_tr_safe = jnp.maximum(q_tr, q_tol)
        is_hydrostatic = q_tr <= q_tol

        R_scale = jnp.maximum(
            jnp.abs(R_prev),
            self.params.R_ref,
        )

        def apex_projection():
            norm_deps = jnp.sqrt(jnp.sum(eps_q_e_tr**2) + 1e-30)
            U_R = -self.params.u * jnp.log(R_prev)
            dR = U_R * norm_deps

            R_next = R_prev + dR

            eps_v_p_R_next = -(self.params.lam - self.params.kap) * jnp.log(
                R_next / self.params.R_ref
            )

            # Volumetric strain generated by subloading expansion:
            deps_v_p_next = eps_v_p_R_next - eps_v_p_R_prev

            eps_v_e_next = eps_v_e_tr - deps_v_p_next

            # Update be_next so the next step feels this new positive pressure

            be_next = jnp.exp(-2.0 * (eps_v_e_next / 3.0)) * jnp.eye(3)

            p_next = get_p_from_eps_v_e(params=self.params, eps_v_e=eps_v_e_next)
            stress_next = p_next * jnp.eye(3)

            stress_next = jnp.zeros_like(stress_next)

            be_next = jnp.eye(3)

            return (
                stress_next,
                be_next,
                eps_v_p_mcc_prev,
                eps_v_p_R_prev,
                eps_v_p_inert_prev,
                dummy_convergence(),
            )

        def pull_to_ys():

            # x = [deps_v_p_mcc, deps_v_p_R, deps_q_p, deps_v_p_inert]
            x_init = jnp.array([0.0, 0.0, 0.0, 0.0])

            K_tr = get_K(
                params=self.params,
                p=p_tr,
            )

            strain_scale = jnp.maximum(
                p_scale / K_tr,
                q_tr / (3.0 * G_tr),
            )

            strain_scale = jnp.maximum(
                strain_scale,
                jnp.finfo(p_tr.dtype).eps,
            )

            unknown_scales = jnp.array(
                [
                    strain_scale,  # deps_v_p_mcc
                    strain_scale,  # deps_v_p_R
                    strain_scale,  # deps_q_p
                    strain_scale,  # deps_v_p_inert
                ]
            )

            def residuals(sol, args):

                ########################################
                #  variables plastic volumetric strains
                ########################################

                deps_v_p_mcc, deps_v_p_R, deps_q_p, deps_v_p_inert = sol

                eps_v_p_mcc_next = eps_v_p_mcc_prev + deps_v_p_mcc

                eps_v_p_R_next = eps_v_p_R_prev + deps_v_p_R

                # deps_v_p_next = deps_v_p_mcc + deps_v_p_R
                # eps_v_p_next = eps_v_p_mcc_next + eps_v_p_R_next

                ########################################
                #  derived variables
                ########################################

                p_s_next = get_p_s_from_eps_v_p_ri(
                    params=self.params, eps_v_p=eps_v_p_mcc_next
                )

                # R_next = get_R_from_eps_v_R(
                #     params=self.params, eps_v_p_R=eps_v_p_R_next
                # )

                R_next = R_prev * jnp.exp(
                    -deps_v_p_R / (self.params.lam - self.params.kap)
                )
                # deps_v_p_next = eps_v_p_next - eps_v_p_prev

                p_s_rate = jnp.where(
                    p_s_next > 0.0,
                    p_s_next,
                    pressure_resolution,
                )
                I_rate = (
                    deps_q_p
                    * self.params.d
                    / dt
                    * jnp.sqrt(self.params.rho_p / p_s_rate)
                )

                eps_v_p_inert_next = eps_v_p_inert_prev + deps_v_p_inert
                I_next = get_I_from_eps_v_p_I(
                    params=self.params,
                    eps_v_p_I=eps_v_p_inert_next,
                )

                deps_v_p_next = deps_v_p_mcc + deps_v_p_R + deps_v_p_inert

                ########################################
                #  Pressure and deviatoric stress
                ########################################

                eps_v_e_next = eps_v_e_tr - deps_v_p_next

                p_next = get_p_from_eps_v_e(params=self.params, eps_v_e=eps_v_e_next)

                ########################################
                # Shifting pressure
                ########################################

                # yield_arg = p_next * (2.0 * p_s_next - p_next)

                # q_yield = self.params.M_csl * jnp.sqrt(jnp.maximum(yield_arg, 0.0))
                # q_next = jnp.minimum(q_tr, q_yield)

                G_next = get_G(params=self.params, p=p_next)

                q_next = q_tr - 3.0 * G_next * deps_q_p

                ########################################
                # residual quantities
                ########################################

                M_I = get_M_I(
                    params=self.params,
                    I=I_next,
                )
                # M_r = get_M_r(
                #     params=self.params,
                #     R=R_next,
                # )

                # log_R_loose = jnp.maximum(jnp.log(R_next), 0.0)
                # M_r = jnp.exp(-20.0 * log_R_loose)
                m_v = 30.0
                D_R = R_next**-m_v
                # log_R = jnp.log(R_next)
                # M_r = jnp.exp(-30.0 * log_R)

                M_ISS = self.params.M_csl * M_I

                res_yield = (
                    q_next**2 / M_ISS**2 - p_next * (2.0 * p_s_next - p_next)
                ) / p_scale**2

                ########################################
                # Plastic flow rule (NON ASSOCIATED)
                ########################################

                res_flow_general = (
                    D_R**2 * self.params.M_csl**2 * (p_next - p_s_next) * deps_q_p
                    - q_next * deps_v_p_next
                ) / (p_scale * (self.params.lam - self.params.kap))

                # The general flow residual degenerates to 0 = 0 on the
                # hydrostatic axis. Close that system by returning q to zero.
                res_flow_hydrostatic = q_next / p_scale

                res_flow = jnp.where(
                    is_hydrostatic,
                    res_flow_hydrostatic,
                    res_flow_general,
                )
                ########################################
                # Subloading parameter
                ########################################

                dR = R_next - R_prev

                norm_eps_p = jnp.sqrt(
                    jnp.maximum(
                        deps_q_p**2 + deps_v_p_next**2,
                        1e-30,
                    )
                )

                U_R = -self.params.u * jnp.log(R_next)

                dR_hashiguchi = U_R * norm_eps_p

                res_subloading = (dR - dR_hashiguchi) / R_scale

                eps_v_p_inert_rate = get_eps_v_p_I(
                    params=self.params,
                    I=I_rate,
                )
                res_inertial = (eps_v_p_inert_next - eps_v_p_inert_rate) / strain_scale

                res = jnp.array([res_yield, res_flow, res_subloading, res_inertial])

                aux = (
                    p_next,
                    p_s_next,
                    R_next,
                    q_next,
                    I_next,
                    G_next,
                )

                return res, aux

            def step_fn(carry, _):
                x = carry

                R_func = lambda v: residuals(v, None)[0]
                J = jax.jacfwd(R_func)(x)

                R = R_func(x)

                row_scales = jnp.linalg.norm(J, axis=1)
                row_scales = jnp.maximum(row_scales, 1e-22)

                J = J / row_scales[:, None]
                R = R / row_scales

                J_scaled = J * unknown_scales[None, :]

                # Solve a damped least-squares problem in scaled unknowns.
                # The direct Newton solve becomes ill-conditioned near the
                # low-pressure apex, where the yield and inertial residuals
                # have strongly different sensitivities.
                JTJ = J_scaled.T @ J_scaled
                diag_JTJ = jnp.diag(jnp.maximum(jnp.diag(JTJ), 1e-12))
                damping = 1e-5 * jnp.linalg.norm(R) + 1e-8
                dx_scaled = jnp.linalg.solve(
                    JTJ + damping * diag_JTJ,
                    -J_scaled.T @ R,
                )

                dx = unknown_scales * dx_scaled

                dx = jnp.where(jnp.all(jnp.isfinite(dx)), dx, jnp.zeros_like(dx))

                alphas = jnp.array([1.0, 0.5, 0.25, 0.125, 0.0])

                def try_alpha(alpha):
                    x_cand = x + alpha * dx

                    r_cand, aux_cand = residuals(x_cand, None)

                    p_cand, p_s_cand, R_cand, q_cand, I_cand, _ = aux_cand

                    is_finite = jnp.all(jnp.isfinite(x_cand)) & jnp.all(
                        jnp.isfinite(r_cand)
                    )

                    is_admissible = (
                        (p_cand > 0.0)
                        & (p_s_cand > 0.0)
                        & (R_cand > 0.0)
                        & (q_cand >= 0.0)
                        & (I_cand >= 0.0)
                        & (q_cand <= q_tr + q_tol)
                    )

                    norm_cand = jnp.max(jnp.abs(r_cand))

                    norm_cand = jnp.where(is_finite & is_admissible, norm_cand, jnp.inf)

                    return norm_cand, x_cand

                norms, candidates = jax.vmap(try_alpha)(alphas)
                best_idx = jnp.argmin(norms)
                x_new = candidates[best_idx]

                convergence = None
                if self.debug_convergence:
                    convergence = Convergence(
                        residuals=R,
                        unknowns=x,
                        jacobians=J,
                    )

                return x_new, convergence

            x_final, convergence = jax.lax.scan(
                step_fn, x_init, None, length=self.NUM_NEWTON_ITERS
            )
            res_final, aux = residuals(x_final, None)

            p_next, p_s_next, R_next, q_next_aux, I_next, G_next = aux

            converged = jnp.all(jnp.isfinite(res_final)) & (
                jnp.max(jnp.abs(res_final)) < 1e-5
            )

            deps_v_p_mcc, deps_v_p_R, deps_q_p, deps_v_p_inert = x_final
            eps_v_p_inert_next = eps_v_p_inert_prev + deps_v_p_inert

            q_next = q_next_aux

            eps_v_p_mcc_next = eps_v_p_mcc_prev + deps_v_p_mcc

            eps_v_p_R_next = eps_v_p_R_prev + deps_v_p_R

            # G_next = get_G(params=self.params, p=p_next)

            s_next = jnp.where(
                q_tr > q_tol,
                s_tr * q_next / q_tr_safe,
                jnp.zeros_like(s_tr),
            )

            eps_e_v_next = get_eps_v_e(params=self.params, p=p_next)
            eps_e_q_next = s_next / (2.0 * G_next)
            eps_e_next = eps_e_q_next + eps_e_v_next / 3.0

            stress_principal = s_next + p_next
            tau_next = (V * stress_principal) @ V.T

            be_next = (V * jnp.exp(-2.0 * eps_e_next)) @ V.T

            return (
                tau_next,
                be_next,
                eps_v_p_mcc_next,
                eps_v_p_R_next,
                eps_v_p_inert_next,
                convergence,
            )

        (
            stress_next,
            be_next,
            eps_v_p_mcc_next,
            eps_v_p_R_next,
            eps_v_p_inert_next,
            convergence,
        ) = jax.lax.cond(
            is_at_apex,
            apex_projection,
            pull_to_ys,
        )

        return (
            stress_next,
            be_next,
            eps_v_p_mcc_next,
            eps_v_p_R_next,
            eps_v_p_inert_next,
            convergence,
        )


_helpers = ("get_v_ss", "get_M_ss", "get_q_p_steady_star")

for _name in _helpers:
    _fn = globals().get(_name)
    if _fn is not None:
        setattr(ElastoPlasticInertialCurved, _name, staticmethod(_fn))
