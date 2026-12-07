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
    get_inertial_number,
    inv_2x2_robust,
    reconstruct_stress_from_triaxial,
)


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


def get_M_ss(params, I, p):
    inert = 1 + I * (params.M_inf / params.M_csl - 1) / (params.I_M + I)
    return params.M_csl * inert


def get_v_ss(params, I, p):
    softness = (1 + p / params.p_v) ** (-params.lam)
    inertia = jnp.exp(I / params.I_v)
    return params.gamma * softness * inertia


def get_v_soft(*, params, p_s):
    """
    Compute specific volume on the Critical State Line (CSL).
    """
    return (1 + p_s / params.p_v) ** (-params.lam)


def get_v_xi(*, params, xi):
    """Compressibility specific volume correction function"""
    # v_ξ = ξ^κ
    return xi**params.kap


def get_M_xi(*, xi, A, B):
    """Get modified cam clay product correction function"""
    # M_ξ   = (1 - α + αξ) · √[1 - ((1 - ξ) / (1 - 2ξ₀ + ξ))²]
    #       = B · √[1 - ((1 - ξ) / A)²]
    sqrt_term = 1.0 - ((1.0 - xi) / A) ** 2
    sqrt_term = jnp.sqrt(sqrt_term)
    return B * sqrt_term


def get_v_I(*, params, I_p):
    """
    Compute specific volume on the Critical State Line (CSL).
    """
    # v_I = exp(Iᵖ / Iᵥ)
    return jnp.exp(I_p / params.I_v)


def get_M_I(*, params, I_p):
    """Get inertial steady state product correction function"""
    # M_I = 1 + [(M_∞ / M_CSL - 1) / (I_M + Iᵖ)] · Iᵖ
    return 1.0 + I_p * ((params.M_inf / params.M_csl - 1.0) / (params.I_M + I_p))


# needed?
def get_v_R(*, params, R):
    return R ** (params.lam - params.kap)


###########################################################################
#  Elasticity
###########################################################################


def get_bulk_modulus(*, params, p):
    """Get pressure dependent bulk modulus"""
    bulk_modulus = (p + params.p_v) / params.kap
    # bulk_modulus = p/params.kap
    return bulk_modulus


def get_shear_modulus(*, params, p):
    """Get shear modulus"""

    C = 3 * (1 - 2 * params.poisson_ratio) / (2 * (1 + params.poisson_ratio))

    bulk_modulus = (p + params.p_v) / params.kap

    return C * bulk_modulus


def get_eps_v_e(*, params, p):
    return params.kap * jnp.log((p + params.p_v) / params.p_v)


def get_p_from_eps_v_e(*, params, eps_v_e):
    arg = eps_v_e / params.kap
    return params.p_v * jnp.exp(arg) - params.p_v


def get_eps_q_e_tensor(*, s, shear_modulus):
    #  ε_qᵉ = s / (2G)
    return s / (2.0 * shear_modulus)


def get_s_from_eps_q_e_tensor(*, eps_q_e_tensor, shear_modulus):
    return 2.0 * shear_modulus * eps_q_e_tensor


###########################################################################
#  Hardening / plastic strain evolution
###########################################################################


def get_eps_v_p_ri(*, params, p_s):
    # εᵥᵖ = (λ - κ) · ln(pₛ / pₕ)
    return (params.lam - params.kap) * jnp.log((p_s + params.p_v) / params.p_v)


def get_p_s_from_eps_v_p_ri(*, params, eps_v_p):
    arg = eps_v_p / (params.lam - params.kap)
    return params.p_v * jnp.exp(arg) - params.p_v


def get_eps_v_p_inert(*, params, I_p):
    # return -(I_p + params.I_ref) / params.I_v
    return -I_p / params.I_v


def get_I_p_from_eps_v_p_inert(*, params, eps_v_p_inert):
    # return -eps_v_p_inert * params.I_v - params.I_ref
    return -eps_v_p_inert * params.I_v


def get_eps_v_p_R(*, params, R):
    return -(params.lam - params.kap) * jnp.log(R / params.R_ref)


def get_R_from_eps_v_R(*, params, eps_v_p_R):
    arg = -eps_v_p_R / (params.lam - params.kap)
    return params.R_ref * jnp.exp(arg)


###########################################################################
#  State containers
###########################################################################


class Convergence(ConstitutiveLawState):
    residuals: Float[Array, "..."]
    unknowns: Float[Array, "..."]
    jacobians: Float[Array, "..."]


class ElastoPlasticInertialCurvedParams(MaterialParams):
    # Modified cam clay
    poisson_ratio: float | Float[Array, ""] = 0.25
    M_csl: float | Float[Array, ""] = 1
    lam: float | Float[Array, ""] = 1
    kap: float | Float[Array, ""] = 0.5
    gamma: float | Float[Array, ""] = 1.0

    # inertial steady state
    M_inf: float | Float[Array, ""] = 1.0
    I_M: float | Float[Array, ""] = 1e20
    I_v: float | Float[Array, ""] = 1e3

    # curvature
    p_v: float | Float[Array, ""] = 0.3

    # liquifaction
    u: float | Float[Array, ""] = 0.0
    R_ref: float | Float[Array, ""] = 1.0

    # particle properties
    grain_density: float | Float[Array, ""] = 1.0
    d: float | Float[Array, ""] = 1.0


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
    NUM_RESIDUALS = 3
    NUM_UNKNOWNS = 3
    debug_convergence: bool = eqx.field(static=True, default=False)
    params: ElastoPlasticInertialCurvedParams | MaterialParams

    def __init__(
        self,
        *,
        params: ElastoPlasticInertialCurvedParams | MaterialParams,
        debug_convergence: bool = False,
    ):
        self.params = params
        self.debug_convergence = debug_convergence

    def give_density_ref_stack(self):
        return jnp.atleast_1d(self.params.grain_density / self.params.gamma)

    def give_density_stack(self, p_stack, p_s_stack=None, R_stack=None, I_p_stack=None):

        if p_s_stack is None:
            p_s_stack = 0.5 * p_stack

        if R_stack is None:
            R_stack = jnp.ones_like(p_stack)

        if I_p_stack is None:
            I_p_stack = jnp.zeros_like(p_stack)

        xi_stack = p_s_stack / p_stack

        p_v_p = self.params.p_v / p_stack

        v_xi_lam = (p_v_p / (xi_stack + p_v_p)) ** self.params.lam

        v_xi_kap = ((xi_stack + p_v_p) / (1 + p_v_p)) ** self.params.kap

        v_R = R_stack ** (self.params.lam - self.params.kap)

        v = self.params.gamma * v_xi_lam * v_xi_kap * v_R

        return self.params.grain_density / v

    # def give_stress_stack(
    #     self, p_stack, p_c_stack=None, R_stack=None, q_stack=None, I_p_stack=None
    # ):
    #
    #     if p_c_stack is None:
    #         p_c_stack = p_stack
    #
    #     if R_stack is None:
    #         R_stack = jnp.ones_like(p_stack)
    #
    #     if I_p_stack is None:
    #         I_p_stack = jnp.zeros_like(p_stack)
    #
    #     if q_stack is None:
    #         q_stack = jnp.zeros_like(p_stack)
    #     else:
    #         p_s_stack = self.xi_0 * p_c_stack
    #
    #         xi_stack = p_s_stack / p_stack
    #
    #         A = get_A(params=self.params, xi=xi_stack)
    #         B = get_B(params=self.params, xi=xi_stack)
    #
    #         M_I = get_M_I(params=self.params, I_p=I_p_stack)
    #         M_xi = get_M_xi(xi=xi_stack, A=A, B=B)
    #
    #         M = self.M_csl * M_xi * M_I
    #
    #         q_calc_stack = M * p_stack
    #
    #         # check YS
    #         q_stack = jnp.where(jnp.abs(q_stack - q_calc_stack) > 0, q_stack, q_stack)
    #
    #     stress_stack = reconstruct_stress_from_triaxial(
    #         p_stack=p_stack, q_stack=q_stack
    #     )
    #     return stress_stack

    def create_state(
        self,
        stress_stack: Float[Array, "num_points 3 3"],
        p_s_stack: Float[Array, "num_points"] = None,
        R_stack: Float[Array, "num_points"] = None,
        I_p_stack: Float[Array, "num_points"] = None,
    ) -> ElastoPlasticInertialCurvedState:

        def invert_stress(tau):
            p = jnp.trace(tau) / 3.0

            s_tau = tau - p * jnp.eye(3)

            # p = jnp.maximum(p,1e-10)
            # non linear bulk and shear moduli
            shear_modulus = get_shear_modulus(params=self.params, p=p)

            # compute strains
            eps_v_e = get_eps_v_e(params=self.params, p=p)
            eps_q_e_tensor = s_tau / (2.0 * shear_modulus)

            # Total strain tensor
            eps_total = eps_q_e_tensor + (1.0 / 3.0) * eps_v_e * jnp.eye(3)

            return jax.scipy.linalg.expm(-2.0 * eps_total), p

        be_initial, p_stack = jax.vmap(invert_stress)(stress_stack)

        if p_s_stack is None:
            p_s_stack = 0.5 * p_stack

        if R_stack is None:
            R_stack = jnp.ones_like(p_stack)

        if I_p_stack is None:
            I_p_stack = jnp.ones_like(p_stack) * 1e-22

        eps_v_p_mcc_stack = get_eps_v_p_ri(params=self.params, p_s=p_s_stack)
        eps_v_p_R_stack = get_eps_v_p_R(params=self.params, R=R_stack)
        eps_v_p_inert_stack = get_eps_v_p_inert(params=self.params, I_p=I_p_stack)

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
            # new_eps_v_pradhana,
            convergence,
        ) = jax.vmap(self._update_stress, in_axes=(0, 0, 0, 0, 0, None))(
            mp_state.F_inc_stack,
            law_state.eps_v_p_mcc_stack,
            law_state.eps_v_p_R_stack,
            law_state.eps_v_p_inert_stack,
            law_state.be_stack,
            # law_state.eps_v_pradhana_stack,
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

        # εᵛᵉₜᵣ = tr(εᵉₜᵣ) (Trial volumetric elastic strain)
        eps_v_e_tr = jnp.sum(eps_e_tr)
        eps_v_e_tr = jnp.maximum(eps_v_e_tr, 0.0)
        # ε_qᵉₜᵣ = εᵉₜᵣ - ⅓ tr(εᵉₜᵣ)I (Trial deviatoric elastic strain)
        eps_q_e_tr = eps_e_tr - (eps_v_e_tr / 3.0)

        p_tr = get_p_from_eps_v_e(params=self.params, eps_v_e=eps_v_e_tr)

        # shear_modulus_tr = get_shear_modulus(params=self.params, bulk_modulus=bulk_modulus_tr)
        shear_modulus_tr = get_shear_modulus(params=self.params, p=p_tr)

        # sₜᵣ = 2Gₜᵣ · ε_qᵉₜᵣ
        s_tr = get_s_from_eps_q_e_tensor(eps_q_e_tensor=eps_q_e_tr, shear_modulus=shear_modulus_tr)

        # J₂ = 0.5 sₜᵣ : sₜᵣ
        sqrt_J2_tr = jnp.sqrt(jnp.maximum(0.5 * jnp.sum(s_tr**2), 1e-30))

        # qₜᵣ = √(3J₂)
        q_tr = jnp.sqrt(3.0) * sqrt_J2_tr

        R_prev = get_R_from_eps_v_R(params=self.params, eps_v_p_R=eps_v_p_R_prev)

        eps_v_p_prev = eps_v_p_mcc_prev + eps_v_p_R_prev + eps_v_p_inert_prev

        # is_at_apex = (p_tr <= 1e-7) | ((p_tr + 1e-30) / (jnp.abs(q_tr) + 1e-30) < 1e-2)
        is_at_apex = p_tr <= 1e-5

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
                # eps_v_p_R_next,
                eps_v_p_R_prev,
                eps_v_p_inert_prev,
                dummy_convergence(),
            )

        def pull_to_ys():

            safe_mask = lambda x, default: jnp.where(True, x, default)
            q_tr_safe = safe_mask(q_tr, 1e-25)

            # x_init = jnp.array([eps_v_p_mcc_prev, eps_v_p_R_prev])
            x_init = jnp.array([eps_v_p_mcc_prev, eps_v_p_R_prev, eps_v_p_inert_prev])

            def residuals(sol, args):

                ########################################
                #  variables plastic volumetric strains
                ########################################

                eps_v_p_mcc_next, eps_v_p_R_next, eps_v_p_inert_next = sol

                eps_v_p_next = eps_v_p_mcc_next + eps_v_p_R_next + eps_v_p_inert_next
                # eps_v_p_next = eps_v_p_mcc_next + eps_v_p_R_next

                ########################################
                #  derived variables
                ########################################

                I_p_next = get_I_p_from_eps_v_p_inert(
                    params=self.params, eps_v_p_inert=eps_v_p_inert_next
                )

                p_s_next = get_p_s_from_eps_v_p_ri(
                    params=self.params, eps_v_p=eps_v_p_mcc_next
                )

                R_next = get_R_from_eps_v_R(
                    params=self.params, eps_v_p_R=eps_v_p_R_next
                )

                deps_v_p_next = eps_v_p_next - eps_v_p_prev

                ########################################
                #  Pressure and deviatoric stress
                ########################################

                eps_v_e_next = eps_v_e_tr - deps_v_p_next

                p_next = get_p_from_eps_v_e(params=self.params, eps_v_e=eps_v_e_next)

                ########################################
                # Shifting pressure
                ########################################

                xi_0 = 0.5

                xi_next = p_s_next / p_next

                A = xi_next
                B = xi_next

                M_I = get_M_I(params=self.params, I_p=I_p_next)

                # M_xi_sqrt_term = jnp.maximum(1.0 - ((1.0 - xi_next) / A) ** 2, 1e-22)
                M_xi = jnp.sqrt(jnp.maximum(2 * xi_next - 1.0, 1e-22))

                q_yield = self.params.M_csl * M_xi * M_I * p_next

                q_next = jnp.minimum(q_tr, q_yield)

                shear_modulus_next = get_shear_modulus(params=self.params, p=p_next)
                s_next = s_tr * q_next / q_tr_safe

                ########################################
                # residual quantities
                ########################################

                deps_q_p_required = (q_tr_safe - q_next) / (3.0 * shear_modulus_next)

                deps_q_p_rate = (I_p_next * dt / self.params.d) * jnp.sqrt(
                    (p_s_next + 1e-22) / self.params.grain_density
                )

                deps_q_scale = jnp.maximum(q_tr_safe / (3.0 * shear_modulus_next), 1e-12)

                R1 = (deps_q_p_rate - deps_q_p_required) / deps_q_scale

                ########################################
                # Plastic flow rule
                ########################################

                D_mcc = (
                    (p_next)
                    * (1.0 - xi_next)
                    * (self.params.M_csl**2)
                    / (q_next + 1e-22)
                )

                deps_v_p_fr = D_mcc * deps_q_p_required

                R2 = (deps_v_p_fr - deps_v_p_next) / (self.params.lam - self.params.kap)

                ########################################
                # Subloading parameter
                ########################################

                dR = R_next - R_prev
                sqrt_inc = jnp.clip(deps_q_p_required**2 + deps_v_p_fr**2, 1e-33, None)
                norm_eps_p = jnp.sqrt(sqrt_inc)

                U_R = -self.params.u * jnp.log(R_next)

                dR_hashiguchi = U_R * norm_eps_p

                R3 = dR - dR_hashiguchi

                res = jnp.array([R1, R2, R3])
                aux = (p_next, s_next)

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

                JTJ = J.T @ J
                diag_JTJ = jnp.diag(jnp.diag(JTJ) + 1e-12)
                damping = 1e-5 * jnp.linalg.norm(R) + 1e-8
                dx = jnp.linalg.solve(JTJ + damping * diag_JTJ, -J.T @ R)

                alphas = jnp.array([1.0, 0.5, 0.25])

                def try_alpha(alpha):
                    x_cand = x + alpha * dx

                    eps_mcc_cand = jnp.maximum(x_cand[0], 1e-22)

                    eps_R_cand = x_cand[1]
                    # R strain is unconstrained
                    eps_inert_cand = x_cand[2]

                    # eps_inert_cand = jnp.minimum(
                    #     x_cand[2], 1e-22
                    # )  # inert strain is negative so it must be <= 0
                    x_cand = jnp.array([eps_mcc_cand, eps_R_cand, eps_inert_cand])
                    r_cand = R_func(x_cand)

                    norm_cand = jnp.max(jnp.abs(r_cand / row_scales))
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

            _, aux = residuals(x_final, None)

            eps_v_p_mcc_next, eps_v_p_R_next, eps_v_p_inert_next = x_final

            p_next, s_next = aux
            shear_modulus_next = get_shear_modulus(params=self.params, p=p_next)

            eps_e_v_next = get_eps_v_e(params=self.params, p=p_next)
            eps_e_v_next = jnp.maximum(eps_e_v_next, 0.0)
            eps_e_q_next = s_next / (2.0 * shear_modulus_next)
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
            # pull_to_ys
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

    # def _update_stress(
    #     self,
    #     F_inc,
    #     eps_v_p_mcc_prev,
    #     eps_v_p_R_prev,
    #     eps_v_p_inert_prev,
    #     be_prev,
    #     dt,
    # ):
    #
    #     def dummy_convergence():
    #         convergence = None
    #         if self.debug_convergence:
    #             convergence = Convergence(
    #                 residuals=jnp.zeros((self.NUM_NEWTON_ITERS, self.NUM_RESIDUALS)),
    #                 unknowns=jnp.zeros((self.NUM_NEWTON_ITERS, self.NUM_UNKNOWNS)),
    #                 jacobians=jnp.zeros(
    #                     (self.NUM_NEWTON_ITERS, self.NUM_UNKNOWNS, self.NUM_UNKNOWNS)
    #                 ),
    #             )
    #         return convergence
    #
    #     # bᵉₜᵣ = F_Δ · bᵉₚᵣₑᵥ · F_Δᵀ (Trial elastic left Cauchy-Green tensor)
    #     be_tr = F_inc @ be_prev @ F_inc.T
    #
    #     # bᵉₜᵣ → λᵢ, nᵢ (Spectral decomposition)
    #     eigvals, V = jnp.linalg.eigh(be_tr)
    #     eigvals = jnp.maximum(eigvals, 1e-25)
    #
    #     # εᵉₜᵣ = -½ ln(λᵢ) (Trial Hencky strain eigenvalues)
    #     eps_e_tr = -0.5 * jnp.log(eigvals)
    #
    #     # εᵛᵉₜᵣ = tr(εᵉₜᵣ) (Trial volumetric elastic strain)
    #     eps_v_e_tr = jnp.sum(eps_e_tr)
    #
    #     # ε_qᵉₜᵣ = εᵉₜᵣ - ⅓ tr(εᵉₜᵣ)I (Trial deviatoric elastic strain)
    #     eps_q_e_tr = eps_e_tr - (eps_v_e_tr / 3.0)
    #
    #     p_tr = get_p_from_eps_v_e(params=self.params, eps_v_e=eps_v_e_tr)
    #
    #     # Kₜᵣ = p̂ₜᵣ / κ, Gₜᵣ = [3(1 - 2ν) / 2(1 + ν)] · Kₜᵣ
    #     bulk_modulus_tr = get_bulk_modulus(params=self.params, p=p_tr)
    #
    #     # shear_modulus_tr = get_shear_modulus(params=self.params, bulk_modulus=bulk_modulus_tr)
    #     shear_modulus_tr = get_shear_modulus(params=self.params, p=p_tr)
    #
    #     # sₜᵣ = 2Gₜᵣ · ε_qᵉₜᵣ
    #     s_tr = get_s_from_eps_q_e_tensor(eps_q_e_tensor=eps_q_e_tr, shear_modulus=shear_modulus_tr)
    #
    #     # J₂ = 0.5 sₜᵣ : sₜᵣ
    #     sqrt_J2_tr = jnp.sqrt(jnp.maximum(0.5 * jnp.sum(s_tr**2), 1e-30))
    #
    #     # qₜᵣ = √(3J₂)
    #     q_tr = jnp.sqrt(3.0) * sqrt_J2_tr
    #
    #     R_prev = get_R_from_eps_v_R(params=self.params, eps_v_p_R=eps_v_p_R_prev)
    #
    #     eps_v_p_prev = eps_v_p_mcc_prev + eps_v_p_R_prev + eps_v_p_inert_prev
    #
    #     # is_at_apex = (p_tr <= 1e-7) | ((p_tr + 1e-30) / (jnp.abs(q_tr) + 1e-30) < 1e-2)
    #     is_at_apex = p_tr <= 1e-5
    #
    #     # DEBUG PRINT 1: Check trial values and apex condition
    #     # jax.debug.print(
    #     #     "[STEP TR] p_tr={p_tr:.4e}, q_tr={q_tr:.4e}, is_apex={is_apex}, R_prev={R_prev:.4e}",
    #     #     p_tr=p_tr,
    #     #     q_tr=q_tr,
    #     #     is_apex=(p_tr <= 0.0),
    #     #     R_prev=R_prev,
    #     # )
    #
    #     def apex_projection():
    #         norm_deps = jnp.sqrt(jnp.sum(eps_q_e_tr**2) + 1e-30)
    #         U_R = -self.params.u * jnp.log(R_prev)
    #         dR = U_R * norm_deps
    #
    #         R_next = R_prev + dR
    #
    #         eps_v_p_R_next = (self.params.lam - self.params.kap) * jnp.log(
    #             R_next / self.params.R_ref
    #         )
    #
    #         # Volumetric strain generated by subloading expansion:
    #         deps_v_p_next = eps_v_p_R_next - eps_v_p_R_prev
    #
    #         eps_v_e_next = eps_v_e_tr - deps_v_p_next
    #
    #         # Update be_next so the next step feels this new positive pressure
    #
    #         be_next = jnp.exp(-2.0 * (eps_v_e_next / 3.0)) * jnp.eye(3)
    #
    #         p_next = get_p_from_eps_v_e(params=self.params, eps_v_e=eps_v_e_next)
    #         stress_next = p_next * jnp.eye(3)
    #
    #         stress_next = jnp.zeros_like(stress_next)
    #
    #         be_next = jnp.eye(3)
    #
    #         return (
    #             stress_next,
    #             be_next,
    #             eps_v_p_mcc_prev,
    #             # eps_v_p_R_next,
    #             eps_v_p_R_prev,
    #             eps_v_p_inert_prev,
    #             dummy_convergence(),
    #         )
    #
    #     def pull_to_ys():
    #
    #         safe_mask = lambda x, default: jnp.where(True, x, default)
    #         q_tr_safe = safe_mask(q_tr, 1e-25)
    #
    #         x_init = jnp.array([eps_v_p_mcc_prev, eps_v_p_R_prev, eps_v_p_inert_prev])
    #
    #         def residuals(sol, args):
    #
    #             ########################################
    #             #  variables plastic volumetric strains
    #             ########################################
    #
    #             eps_v_p_mcc_next, eps_v_p_R_next, eps_v_p_inert_next = sol
    #
    #             eps_v_p_next = eps_v_p_mcc_next + eps_v_p_R_next + eps_v_p_inert_next
    #
    #             ########################################
    #             #  derived variables
    #             ########################################
    #
    #             I_p_next = get_I_p_from_eps_v_p_inert(
    #                 params=self.params, eps_v_p_inert=eps_v_p_inert_next
    #             )
    #
    #             p_s_next = get_p_s_from_eps_v_p_ri(
    #                 params=self.params, eps_v_p=eps_v_p_mcc_next
    #             )
    #
    #             R_next = get_R_from_eps_v_R(
    #                 params=self.params, eps_v_p_R=eps_v_p_R_next
    #             )
    #             deps_v_p_next = eps_v_p_next - eps_v_p_prev
    #
    #             ########################################
    #             #  Pressure and deviatoric stress
    #             ########################################
    #
    #             eps_v_e_next = eps_v_e_tr - deps_v_p_next
    #
    #             p_next = get_p_from_eps_v_e(params=self.params, eps_v_e=eps_v_e_next)
    #
    #             xi_next = p_s_next / (p_next + 1e-15)
    #
    #             A_next = get_A(params=self.params, xi=xi_next)
    #             B_next = get_B(params=self.params, xi=xi_next)
    #
    #             M_xi_sqrt_term = jnp.maximum(A_next**2 - (1.0 - xi_next) ** 2, 1e-22)
    #
    #             M_I = get_M_I(params=self.params, I_p=I_p_next)
    #
    #             q_yield = (
    #                 self.params.M_csl * B_next * M_I * jnp.sqrt(M_xi_sqrt_term) * p_next
    #             )
    #
    #             q_next = jnp.minimum(q_tr, q_yield)
    #
    #             shear_modulus_next = get_shear_modulus(params=self.params, p=p_next)
    #             s_next = s_tr * q_next / q_tr_safe
    #
    #             ########################################
    #             # residual quantities
    #             ########################################
    #
    #             deps_q_p_required = (q_tr_safe - q_next) / (3.0 * shear_modulus_next)
    #
    #             deps_q_p_rate = (I_p_next * dt / self.params.d) * jnp.sqrt(
    #                 (p_s_next + 1e-22) / self.params.grain_density
    #             )
    #
    #             deps_q_scale = jnp.maximum(q_tr_safe / (3.0 * shear_modulus_next), 1e-12)
    #
    #             R1 = (deps_q_p_rate - deps_q_p_required) / deps_q_scale
    #
    #             ########################################
    #             # Plastic flow rule
    #             ########################################
    #
    #             D_mcc = (
    #                 (p_next)
    #                 * (1.0 - xi_next)
    #                 * (B_next**2)
    #                 * (self.params.M_csl**2)
    #                 / (q_next * (A_next**2 + 1e-22))
    #             )
    #
    #             deps_v_p_fr = D_mcc * deps_q_p_required
    #
    #             R2 = (deps_v_p_fr - deps_v_p_next) / (self.params.lam - self.params.kap)
    #
    #             ########################################
    #             # Subloading parameter
    #             ########################################
    #
    #             dR = R_next - R_prev
    #             sqrt_inc = jnp.clip(deps_q_p_required**2 + deps_v_p_fr**2, 1e-33, None)
    #             norm_eps_p = jnp.sqrt(sqrt_inc)
    #
    #             U_R = -self.params.u * jnp.log(R_next)
    #
    #             dR_hashiguchi = U_R * norm_eps_p
    #
    #             R3 = dR - dR_hashiguchi
    #
    #             res = jnp.array([R1, R2, R3])
    #             aux = (p_next, s_next)
    #
    #             # DEBUG PRINT 2: Check Newton residuals and state variables
    #
    #             #     "[RES] p_next={p_next:.4e}, q_next={q_next:.4e}, xi={xi_next:.4f}, "
    #             #     "deps_q_p={deps_q_p:.4e}, deps_v_p_fr={deps_v_p_fr:.4e}, "
    #             #     "res_ys={r0:.4e}, res_vol={r1:.4e}, res_R={r2:.4e} R={R_next:.4e}",
    #             #     p_next=p_next,
    #             #     q_next=q_next,
    #             #     xi_next=xi_next,
    #             #     deps_q_p=deps_q_p_required,
    #             #     deps_v_p_fr=deps_v_p_fr,
    #             #     r0=res[0],
    #             #     r1=res[1],
    #             #     r2=res[2],
    #             #     R_next=R_next,
    #             # )
    #             # jax.debug.print()
    #             # jax.debug.breakpoint()
    #             return res, aux
    #
    #         def step_fn(carry, _):
    #             x = carry
    #
    #             R_func = lambda v: residuals(v, None)[0]
    #             J = jax.jacfwd(R_func)(x)
    #
    #             R = R_func(x)
    #
    #             row_scales = jnp.linalg.norm(J, axis=1)
    #             row_scales = jnp.maximum(row_scales, 1e-22)
    #
    #             J = J / row_scales[:, None]
    #             R = R / row_scales
    #
    #             JTJ = J.T @ J
    #             diag_JTJ = jnp.diag(jnp.diag(JTJ) + 1e-12)
    #             damping = 1e-5 * jnp.linalg.norm(R) + 1e-8
    #             dx = jnp.linalg.solve(JTJ + damping * diag_JTJ, -J.T @ R)
    #
    #             # Solve true Levenberg-Marquardt normal equations:
    #             # LHS: JTJ + damping * diag_JTJ
    #             # RHS: -J.T @ R
    #
    #             # diag_JTJ = jnp.diag(JTJ)
    #             # damping = 1e-5 * jnp.linalg.norm(R)
    #
    #             # dx = jnp.linalg.solve(J + damping * jnp.diag(diag_JTJ + 1e-12), -R)
    #
    #             alphas = jnp.array([1.0, 0.5, 0.25, 0.1, 0.01, 1e-4])
    #
    #             def try_alpha(alpha):
    #                 x_cand = x + alpha * dx
    #
    #                 eps_mcc_cand = jnp.maximum(x_cand[0], 1e-22)
    #
    #                 eps_R_cand = jnp.maximum(x_cand[1], 1e-22)
    #                 # R strain is unconstrained
    #                 # eps_inert_cand = jnp.minimum(
    #                 #     x_cand[2], 1e-22
    #                 # )  # inert strain is negative so it must be <= 0
    #                 eps_inert_cand = x_cand[2]  # inert strain is unconstrained
    #                 x_cand = jnp.array([eps_mcc_cand, eps_R_cand, eps_inert_cand])
    #                 r_cand = R_func(x_cand)
    #
    #                 norm_cand = jnp.max(jnp.abs(r_cand / row_scales))
    #                 return norm_cand, x_cand
    #
    #             norms, candidates = jax.vmap(try_alpha)(alphas)
    #             best_idx = jnp.argmin(norms)
    #             x_new = candidates[best_idx]
    #
    #             convergence = None
    #             if self.debug_convergence:
    #                 convergence = Convergence(
    #                     residuals=R,
    #                     unknowns=x,
    #                     jacobians=J,
    #                 )
    #
    #             # DEBUG PRINT 3: Check solver step size and condition
    #             # jax.debug.print(
    #             #     "[NEWTON] norm(R)={nR:.4e}, norm(dx)={ndx:.4e}, damping={d:.4e}, best_idx={bi}",
    #             #     nR=jnp.linalg.norm(R),
    #             #     ndx=jnp.linalg.norm(dx),
    #             #     d=damping,
    #             #     bi=best_idx,
    #             # )
    #
    #             return x_new, convergence
    #
    #         x_final, convergence = jax.lax.scan(
    #             step_fn, x_init, None, length=self.NUM_NEWTON_ITERS
    #         )
    #
    #         _, aux = residuals(x_final, None)
    #
    #         eps_v_p_mcc_next, eps_v_p_R_next, eps_v_p_inert_next = x_final
    #
    #         p_next, s_next = aux
    #
    #         bulk_modulus_next = get_bulk_modulus(params=self.params, p=p_next)
    #
    #         # shear_modulus_next = get_shear_modulus(params=self.params, bulk_modulus=bulk_modulus_next)
    #         shear_modulus_next = get_shear_modulus(params=self.params, p=p_next)
    #
    #         eps_e_v_next = get_eps_v_e(params=self.params, p=p_next)
    #         eps_e_q_next = s_next / (2.0 * shear_modulus_next)
    #         eps_e_next = eps_e_q_next + eps_e_v_next / 3.0
    #
    #         stress_principal = s_next + p_next
    #         tau_next = (V * stress_principal) @ V.T
    #
    #         be_next = (V * jnp.exp(-2.0 * eps_e_next)) @ V.T
    #         return (
    #             tau_next,
    #             be_next,
    #             eps_v_p_mcc_next,
    #             eps_v_p_R_next,
    #             eps_v_p_inert_next,
    #             convergence,
    #         )
    #
    #     (
    #         stress_next,
    #         be_next,
    #         eps_v_p_mcc_next,
    #         eps_v_p_R_next,
    #         eps_v_p_inert_next,
    #         convergence,
    #     ) = jax.lax.cond(
    #         is_at_apex,
    #         apex_projection,
    #         pull_to_ys,
    #         # pull_to_ys
    #     )
    #
    #     # DEBUG PRINT 4: Check if stress is advancing or zero
    #     p_final = jnp.trace(stress_next) / 3.0
    #
    #     #     "[FINAL] p_final={p:.4e}, eps_mcc={mcc:.4e}, eps_R={r:.4e}, eps_inert={inert:.4e}",
    #     #     p=p_final,
    #     #     mcc=eps_v_p_mcc_next,
    #     #     r=eps_v_p_R_next,
    #     #     inert=eps_v_p_inert_next,
    #     # )
    #
    #     return (
    #         stress_next,
    #         be_next,
    #         eps_v_p_mcc_next,
    #         eps_v_p_R_next,
    #         eps_v_p_inert_next,
    #         convergence,
    #     )
    #
    #
