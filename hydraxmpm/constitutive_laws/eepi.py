# Copyright (c) 2024, Retiefasuarus
# SPDX-License-Identifier: BSD-3-Clause
#
# Part of HydraxMPM: https://github.com/GrainLearning/HydraxMPM

# -*- coding: utf-8 -*-

"""EEPI constitutive law based on the epi_v23 study candidate.

The local solve uses ten Newton iterations and attaches an implicit tangent.
See notes/ai/2026-12-04/epi/output/epi_v23 for its measured limitations.
"""

# pyright: ignore
# ruff: noqa
from typing import Tuple
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array

from ..material_points.material_points import MaterialPointState
from .elasto_plastic_inertial_curved import (
    Convergence,
    ElastoPlasticInertialCurved as _BaseElastoPlasticInertialCurved,
    ElastoPlasticInertialCurvedParams,
    ElastoPlasticInertialCurvedState,
    get_I_p_from_eps_v_p_inert,
    get_M_I,
    get_M_ss,
    get_R_from_eps_v_R,
    get_eps_v_p_R,
    get_eps_v_p_inert,
    get_q_p_steady_star,
    get_s_from_eps_q_e_tensor,
    get_shear_modulus,
    get_v_ss,
)


def get_eps_v_e(*, params, p):
    return params.kap * jnp.log1p(p / params.p_v)


def get_p_from_eps_v_e(*, params, eps_v_e):
    return params.p_v * jnp.expm1(eps_v_e / params.kap)


def get_eps_v_p_ri(*, params, p_s):
    return (params.lam - params.kap) * jnp.log1p(p_s / params.p_v)


def get_p_s_from_eps_v_p_ri(*, params, eps_v_p):
    return params.p_v * jnp.expm1(eps_v_p / (params.lam - params.kap))


@jax.custom_jvp
def safe_eigh(A):
    A_sym = 0.5 * (A + A.T)
    return jnp.linalg.eigh(A_sym)


@safe_eigh.defjvp
def _safe_eigh_jvp(primals, tangents):
    (A,) = primals
    (dA,) = tangents
    A_sym = 0.5 * (A + A.T)
    dA_sym = 0.5 * (dA + dA.T)
    w, V = jnp.linalg.eigh(A_sym)
    Vt_dA_V = V.T @ dA_sym @ V
    dw = jnp.diag(Vt_dA_V)
    diff = w[None, :] - w[:, None]
    scale = jnp.maximum(jnp.max(jnp.abs(w)), 1.0)
    tol = (
        jnp.asarray(1e-6 if A.dtype == jnp.float32 else 1e-12, dtype=A.dtype)
        * scale
    )
    mask = jnp.abs(diff) > tol
    safe_diff = jnp.where(mask, diff, 1.0)
    F = jnp.where(mask, 1.0 / safe_diff, 0.0)
    dV = V @ (F * Vt_dA_V)
    return (w, V), (dw, dV)


class EEPI(_BaseElastoPlasticInertialCurved):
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
            shear_modulus = get_shear_modulus(params=self.params, p=p)
            eps_v_e = get_eps_v_e(params=self.params, p=p)
            eps_q_e_tensor = s_tau / (2.0 * shear_modulus)
            eps_total = eps_q_e_tensor + (1.0 / 3.0) * eps_v_e * jnp.eye(3)
            return jax.scipy.linalg.expm(-2.0 * eps_total), p

        be_initial, p_stack = jax.vmap(invert_stress)(stress_stack)
        if p_s_stack is None:
            p_s_stack = 0.5 * p_stack
        if R_stack is None:
            R_stack = jnp.ones_like(p_stack)
        if I_p_stack is None:
            tiny_init = jnp.asarray(
                1e-12 if p_stack.dtype == jnp.float32 else 1e-22, dtype=p_stack.dtype
            )
            I_p_stack = jnp.ones_like(p_stack) * tiny_init

        eps_v_p_mcc_stack = get_eps_v_p_ri(params=self.params, p_s=p_s_stack)
        eps_v_p_R_stack = get_eps_v_p_R(params=self.params, R=R_stack)
        eps_v_p_inert_stack = get_eps_v_p_inert(params=self.params, I_p=I_p_stack)

        convergence = None
        if self.debug_convergence:
            convergence = Convergence(
                residuals=jnp.zeros(
                    (p_stack.shape[0], self.NUM_NEWTON_ITERS, self.NUM_RESIDUALS)
                ),
                unknowns=jnp.zeros(
                    (p_stack.shape[0], self.NUM_NEWTON_ITERS, self.NUM_UNKNOWNS)
                ),
                jacobians=jnp.zeros(
                    (
                        p_stack.shape[0],
                        self.NUM_NEWTON_ITERS,
                        self.NUM_UNKNOWNS,
                        self.NUM_UNKNOWNS,
                    )
                ),
            )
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
        (
            new_stress,
            new_be,
            new_eps_v_p_mcc_stack,
            new_eps_v_p_R_stack,
            new_eps_v_p_inert_stack,
            convergence,
        ) = jax.vmap(self._update_stress, in_axes=(0, 0, 0, 0, 0, 0, None))(
            mp_state.F_inc_stack,
            mp_state.stress_stack,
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
        F_inc,
        stress_prev,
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

        be_tr = F_inc @ be_prev @ F_inc.T
        is_f32 = be_tr.dtype == jnp.float32
        tiny = jnp.asarray(1e-12 if is_f32 else 1e-22, dtype=be_tr.dtype)
        tiny_sq = jnp.asarray(1e-24 if is_f32 else 1e-30, dtype=be_tr.dtype)
        diag_reg = jnp.asarray(1e-8 if is_f32 else 1e-12, dtype=be_tr.dtype)

        eigvals, V = safe_eigh(be_tr)
        eigvals = jnp.maximum(eigvals, tiny)

        eps_e_tr = -0.5 * jnp.log1p(eigvals - 1.0)
        eps_q_e_tr = eps_e_tr - jnp.mean(eps_e_tr)

        H = F_inc - jnp.eye(3, dtype=F_inc.dtype)
        tr_H = jnp.trace(H)
        i2_H = 0.5 * (tr_H * tr_H - jnp.sum(H * H.T))
        logdet_F = jnp.log1p(tr_H + i2_H + jnp.linalg.det(H))
        p_prev = jnp.maximum(jnp.trace(stress_prev) / 3.0, 0.0)
        eps_v_e_prev = get_eps_v_e(params=self.params, p=p_prev)
        eps_v_e_tr = jnp.maximum(eps_v_e_prev - logdet_F, 0.0)

        p_tr = get_p_from_eps_v_e(params=self.params, eps_v_e=eps_v_e_tr)
        shear_modulus_tr = get_shear_modulus(params=self.params, p=p_tr)
        s_tr = get_s_from_eps_q_e_tensor(
            eps_q_e_tensor=eps_q_e_tr, shear_modulus=shear_modulus_tr
        )

        sqrt_J2_tr = jnp.sqrt(jnp.maximum(0.5 * jnp.sum(s_tr**2), tiny_sq))
        q_tr = jnp.sqrt(3.0) * sqrt_J2_tr

        R_prev = get_R_from_eps_v_R(params=self.params, eps_v_p_R=eps_v_p_R_prev)
        eps_v_p_prev = eps_v_p_mcc_prev + eps_v_p_R_prev + eps_v_p_inert_prev
        is_at_apex = p_tr <= 1e-9 * self.params.p_v

        def apex_projection():
            norm_deps = jnp.sqrt(jnp.sum(eps_q_e_tr**2) + tiny_sq)
            U_R = -self.params.u * jnp.log(R_prev)
            dR = U_R * norm_deps
            R_next = jnp.maximum(R_prev + dR, 1e-12)
            eps_v_p_R_next = -(self.params.lam - self.params.kap) * jnp.log(
                R_next / self.params.R_ref
            )
            deps_v_p_next = eps_v_p_R_next - eps_v_p_R_prev
            eps_v_e_next = jnp.maximum(eps_v_e_tr - deps_v_p_next, 0.0)
            be_next = jnp.exp(-2.0 * (eps_v_e_next / 3.0)) * jnp.eye(3)
            p_next = get_p_from_eps_v_e(params=self.params, eps_v_e=eps_v_e_next)
            stress_next = p_next * jnp.eye(3)
            return (
                stress_next,
                be_next,
                eps_v_p_mcc_prev,
                eps_v_p_R_next,
                eps_v_p_inert_prev,
                dummy_convergence(),
            )

        def pull_to_ys():
            q_tr_safe = jnp.where(True, q_tr, tiny)
            p_s_prev = get_p_s_from_eps_v_p_ri(
                params=self.params, eps_v_p=eps_v_p_mcc_prev
            )
            eps_q_tol = jnp.asarray(1e-6 if is_f32 else 1e-12, dtype=be_tr.dtype)
            is_hydrostatic = jnp.sqrt(jnp.sum(eps_q_e_tr**2)) <= eps_q_tol
            is_hydro_plastic = p_tr > 2.0 * p_s_prev

            x_init = jnp.array(
                [
                    eps_v_p_mcc_prev,
                    eps_v_p_R_prev,
                    jnp.minimum(eps_v_p_inert_prev, 0.0),
                ]
            )

            def residuals(sol, args):
                eps_v_p_mcc_next, eps_v_p_R_next, eps_v_p_inert_next = sol
                eps_v_p_next = eps_v_p_mcc_next + eps_v_p_R_next + eps_v_p_inert_next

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
                eps_v_e_next = eps_v_e_tr - deps_v_p_next
                p_next = get_p_from_eps_v_e(params=self.params, eps_v_e=eps_v_e_next)

                xi_next = p_s_next / jnp.maximum(p_next, tiny)
                M_I = get_M_I(params=self.params, I_p=I_p_next)
                M_xi = jnp.sqrt(jnp.maximum(2 * xi_next - 1.0, tiny))
                q_yield = self.params.M_csl * M_xi * M_I * p_next
                q_next = jnp.minimum(q_tr, q_yield)

                shear_modulus_next = get_shear_modulus(params=self.params, p=p_next)
                s_next = jnp.where(
                    is_hydrostatic, jnp.zeros_like(s_tr), s_tr * q_next / q_tr_safe
                )

                deps_q_p_required = (q_tr_safe - q_next) / (3.0 * shear_modulus_next)
                deps_q_p_rate = (I_p_next * dt / self.params.d) * jnp.sqrt(
                    (p_s_next + tiny) / self.params.grain_density
                )
                deps_q_scale = jnp.maximum(
                    q_tr_safe / (3.0 * shear_modulus_next), tiny
                )
                R1_shear = (deps_q_p_rate - deps_q_p_required) / deps_q_scale
                R1 = jnp.where(is_hydrostatic, eps_v_p_inert_next, R1_shear)

                R2_shear = (
                    p_next
                    * (1.0 - xi_next)
                    * (self.params.M_csl**2)
                    * deps_q_p_required
                    - q_next * deps_v_p_next
                ) / ((q_tr_safe + p_next) * (self.params.lam - self.params.kap))
                R2_hydro = jnp.where(
                    is_hydro_plastic,
                    2.0 * xi_next - 1.0,
                    (eps_v_p_mcc_next - eps_v_p_mcc_prev)
                    / (self.params.lam - self.params.kap),
                )
                R2 = jnp.where(is_hydrostatic, R2_hydro, R2_shear)

                dR = R_next - R_prev
                sqrt_inc = jnp.clip(deps_q_p_required**2 + deps_v_p_next**2, tiny_sq, None)
                norm_eps_p = jnp.sqrt(sqrt_inc)
                U_R = -self.params.u * jnp.log(R_next)
                dR_hashiguchi = jnp.where(
                    is_hydrostatic & (~is_hydro_plastic), 0.0, U_R * norm_eps_p
                )
                R3 = dR - dR_hashiguchi

                return jnp.array([R1, R2, R3]), (p_next, s_next)

            def step_fn(carry, _):
                x = carry
                R_func = lambda v: residuals(v, None)[0]
                J = jax.jacfwd(R_func)(x)
                R = R_func(x)

                row_scales = jnp.maximum(jnp.linalg.norm(J, axis=1), tiny)
                J = J / row_scales[:, None]
                R = R / row_scales

                JTJ = J.T @ J
                diag_JTJ = jnp.diag(jnp.diag(JTJ) + diag_reg)
                damping = 1e-5 * jnp.linalg.norm(R) + diag_reg
                dx = jnp.linalg.solve(JTJ + damping * diag_JTJ, -J.T @ R)

                alphas = jnp.array([1.0, 0.5, 0.25, 0.0])

                def try_alpha(alpha):
                    x_cand = x + alpha * dx
                    eps_mcc_cand = jnp.maximum(x_cand[0], tiny)
                    eps_R_cand = x_cand[1]
                    eps_inert_cand = jnp.minimum(x_cand[2], 0.0)
                    x_cand = jnp.array([eps_mcc_cand, eps_R_cand, eps_inert_cand])
                    r_cand = R_func(x_cand)
                    norm_cand = jnp.max(jnp.abs(r_cand / row_scales))
                    norm_cand = jnp.where(jnp.isfinite(norm_cand), norm_cand, jnp.inf)
                    return norm_cand, x_cand

                norms, candidates = jax.vmap(try_alpha)(alphas)
                best_idx = jnp.argmin(norms)
                x_new = candidates[best_idx]

                convergence = None
                if self.debug_convergence:
                    convergence = Convergence(residuals=R, unknowns=x, jacobians=J)
                return x_new, convergence

            x_final, convergence = jax.lax.scan(
                step_fn, x_init, None, length=self.NUM_NEWTON_ITERS
            )

            x_star = jax.lax.stop_gradient(x_final)
            R_func_ift = lambda v: residuals(v, None)[0]
            J_star = jax.lax.stop_gradient(jax.jacfwd(R_func_ift)(x_star))
            R_star = R_func_ift(x_star)
            row_s = jax.lax.stop_gradient(
                jnp.maximum(jnp.linalg.norm(J_star, axis=1), tiny)
            )
            J_sc = J_star / row_s[:, None]
            R_sc = R_star / row_s
            JTJ_sc = J_sc.T @ J_sc
            reg_ift = jnp.asarray(1e-10 if is_f32 else 1e-14, dtype=x_star.dtype)
            dx_ift = jnp.linalg.solve(
                JTJ_sc + reg_ift * jnp.eye(3, dtype=x_star.dtype), -J_sc.T @ R_sc
            )
            x_final = x_star + (dx_ift - jax.lax.stop_gradient(dx_ift))

            _, aux = residuals(x_final, None)
            eps_v_p_mcc_next, eps_v_p_R_next, eps_v_p_inert_next = x_final
            p_next, s_next = aux
            shear_modulus_next = get_shear_modulus(params=self.params, p=p_next)

            eps_e_v_next = jnp.maximum(
                get_eps_v_e(params=self.params, p=p_next), 0.0
            )
            eps_e_q_next = s_next / (2.0 * shear_modulus_next)
            eps_e_next = eps_e_q_next + eps_e_v_next / 3.0

            tau_next = (V * (s_next + p_next)) @ V.T
            be_next = (V * jnp.exp(-2.0 * eps_e_next)) @ V.T

            return (
                tau_next,
                be_next,
                eps_v_p_mcc_next,
                eps_v_p_R_next,
                eps_v_p_inert_next,
                convergence,
            )

        return jax.lax.cond(is_at_apex, apex_projection, pull_to_ys)


_helpers = ("get_v_ss", "get_M_ss", "get_q_p_steady_star")
for _name in _helpers:
    _fn = globals().get(_name)
    if _fn is not None:
        setattr(EEPI, _name, staticmethod(_fn))
