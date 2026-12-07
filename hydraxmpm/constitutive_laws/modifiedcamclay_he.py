# # Copyright (c) 2024, Retiefasuarus
# # SPDX-License-Identifier: BSD-3-Clause
# #
# # Part of HydraxMPM: https://github.com/GrainLearning/HydraxMPM

# # -*- coding: utf-8 -*-

# from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp

# import optimistix as optx
from typing import Optional

# Math utility functions
from ..utils.math_helpers import (
    get_dev_strain,
    get_dev_strain_stack,
    get_dev_stress,
    get_pressure,
    get_q_vm,
    get_volumetric_strain,
    get_pressure_stack,
    safe_inv_scalar_clamped,
    inv_2x2_robust,
    reconstruct_stress_from_triaxial,
    get_spin_tensor,
    get_sym_tensor,
    get_jaumann_increment,
)
from ..material_points.material_points import MaterialPointState

import warnings

from .constitutive_law import (
    ConstitutiveLawState,
    ConstitutiveLaw,
    MaterialParams,
    Convergence,
    dummy_convergence,
)

from jaxtyping import Float, Array


def yield_function(p, p_c, q, M):
    return ((q * q) / (M * M)) + p * p - p_c * p


def get_pressure_mcc(deps_e_v, kap, p_prev):
    """Compute non-linear pressure incrementally."""
    return p_prev * jnp.exp(deps_e_v / kap)


def get_nc_pressure_mcc(deps_p_v, cp, p_c_prev):
    """Compute non-linear normal consolidation pressure incrementally.

    cp = lambda - kappa
    """
    return p_c_prev * jnp.exp(deps_p_v / cp)


def get_s(deps_e_d, shear_modulus, s_prev):
    """Compute deviatoric stress incrementally."""
    return 2.0 * shear_modulus * deps_e_d + s_prev


def get_bulk_modulus(kap, p, bulk_modulus_min=None, bulk_modulus_max=None):
    """Get pressure dependent bulk modulus"""
    p = jnp.clip(p, 1.0, None)
    bulk_modulus = (1.0 / kap) * (p)
    bulk_modulus = jnp.clip(bulk_modulus, bulk_modulus_min, bulk_modulus_max)
    return bulk_modulus


def get_shear_modulus(poisson_ratio, bulk_modulus):
    """Get shear modulus"""
    shear_modulus = (3 * (1 - 2 * poisson_ratio) / (2 * (1 + poisson_ratio))) * bulk_modulus
    return shear_modulus


def get_v_ncl(p_c, p_ref_model, N, lam):
    """Critical state specific volume"""
    return N * (p_ref_model / (p_c)) ** lam


def get_v_csl(p, p_ref_model, N, lam, kap):
    """
    Compute specific volume on the Critical State Line (CSL) at pressure p.

    """
    gamma = N * jnp.power(2.0, kap - lam)
    return gamma * (p_ref_model / p) ** lam


def get_v_f_kappa(p_c, p, kap):
    """Critical state specific volume elastic state"""
    return (p_c / p) ** kap


def get_v_sl(p_c, p, p_ref_model, N, lam, kap):
    """Swelling line specific volume"""
    v_ncl = get_v_ncl(p_c, p_ref_model, N, lam)
    v_elas = get_v_f_kappa(p_c, p, kap)
    return v_ncl * v_elas


def get_qp_ys(p_c, p, M):
    return M * jnp.sqrt((p_c / p) - 1)


def get_pressure_from_eps_v_e(eps_v_e, p_initial, kap):
    return p_initial * (jnp.expm1(eps_v_e / kap) + 1.0)


def get_p_c_from_eps_v_p(eps_v_p, p_c_initial, cp):
    return p_c_initial * (jnp.expm1(eps_v_p / cp) + 1.0)


def get_eps_v_p_hr(p_c, p_c_initial, cp):
    return cp * jnp.log(p_c / p_c_initial)


def get_eps_v_e(p, p_initial, kap):
    return kap * jnp.log(p / p_initial)


def invert_stress(tau, p_ref_model, kap, poisson_ratio):

    p = jnp.trace(tau) / 3.0
    s_tau = tau - p * jnp.eye(3)

    # non linear bulk and shear moduli
    bulk_modulus = get_bulk_modulus(kap=kap, p=p)
    shear_modulus = get_shear_modulus(poisson_ratio=poisson_ratio, bulk_modulus=bulk_modulus)

    # compute strains

    eps_v_e = get_eps_v_e(p, p_ref_model, kap)

    eps_q_e_tensor = s_tau / (2.0 * shear_modulus)

    # Total strain tensor
    eps_total = eps_q_e_tensor + (1.0 / 3.0) * eps_v_e * jnp.eye(3)

    return jax.scipy.linalg.expm(-2.0 * eps_total), p


class ModifiedCamClayHEState(ConstitutiveLawState):
    be_stack: Float[Array, "num_points 3 3"]
    eps_v_p_stack: Float[Array, "num_points"]
    convergence: Optional[Convergence] = None

    def get_p_c(self, lam, kap, p_ref_model):
        return p_ref_model * jnp.exp(self.eps_v_p_stack / (lam - kap))


class ModifiedCamClayHEParams(MaterialParams):
    poisson_ratio: float | Float[Array, ""]
    M: float | Float[Array, ""]
    lam: float | Float[Array, ""]
    kap: float | Float[Array, ""]
    N: float | Float[Array, ""]
    p_ref_model: float | Float[Array, ""] = 1_000.0
    bulk_modulus_min: Optional[float | Float[Array, ""]] = None
    bulk_modulus_max: Optional[float | Float[Array, ""]] = None
    p_min_calc: float | Float[Array, ""] = 10.0
    grain_density: float | Float[Array, ""] = 2650.0


class ModifiedCamClayHE(
    ConstitutiveLaw[ModifiedCamClayHEState, ModifiedCamClayHEState]
):
    # Return mapping
    NUM_NEWTON_ITERS = 10
    NUM_RESIDUALS = 2
    NUM_UNKNOWNS = 2

    debug_convergence: bool = eqx.field(static=True, default=False)
    params: ModifiedCamClayHEParams | MaterialParams

    # Derived
    _cp: float | Float[Array, ""]  # (Lambda - Kappa)

    """
    This formulation uses bi-logarithmic space for the volumetric behaviour,

    - Purpose: Prevents numerical instability near the free surface
    where pressure approaches zero. It ensures particles in a "vacuum" state have non-zero stiffness and can re-pressurize if compressed.

    Hypo elastic but avoids issues with large elastic strains
    does not use objective stress rates

    (e.g., Hencky strains, incrementally)
    """

    def __init__(
        self,
        *,
        params: ModifiedCamClayHEParams | MaterialParams,
        debug_convergence: bool = False,
    ):
        self.params = params
        self._cp = params.lam - params.kap
        self.debug_convergence = debug_convergence

    @classmethod
    def give_N_from_density_ref_stack(cls, density_ref_stack, grain_density):
        """
        Assume all density_ref_stack corresponds to the same N,
        and compute N from density_ref_stack and grain_density.

        """
        # return float for user API
        return grain_density / density_ref_stack

    def give_density_ref_stack(self):
        return jnp.atleast_1d(self.params.grain_density / self.params.N)

    def specific_volume_from_density(self, density_stack):
        """Return dimensionless granular specific volume grain_density / rho."""
        return self.params.grain_density / jnp.maximum(density_stack, 1e-12)

    def density_from_specific_volume(self, specific_volume_stack):
        """Return bulk density from dimensionless granular specific volume."""
        return self.params.grain_density / jnp.maximum(specific_volume_stack, 1e-12)

    def density_from_pressure(self, pressure_stack, density_ref_stack, law_state=None):
        """Return density on the swelling line for the current hardening state."""
        del density_ref_stack
        if law_state is None:
            raise ValueError("ModifiedCamClayHE requires law_state for its EOS.")
        p_c_stack = law_state.get_p_c(
            self.params.lam,
            self.params.kap,
            self.params.p_ref_model,
        )
        specific_volume = get_v_sl(
            p_c_stack,
            pressure_stack,
            self.params.p_ref_model,
            self.params.N,
            self.params.lam,
            self.params.kap,
        )
        return self.density_from_specific_volume(specific_volume)

    def pressure_from_density(self, density_stack, density_ref_stack, law_state=None):
        """Return swelling-line pressure for the current hardening state."""
        del density_ref_stack
        if law_state is None:
            raise ValueError("ModifiedCamClayHE requires law_state for its EOS.")
        p_c_stack = law_state.get_p_c(
            self.params.lam,
            self.params.kap,
            self.params.p_ref_model,
        )
        v_ncl = get_v_ncl(
            p_c_stack,
            self.params.p_ref_model,
            self.params.N,
            self.params.lam,
        )
        specific_volume = self.specific_volume_from_density(density_stack)
        swelling_ratio = jnp.maximum(specific_volume / v_ncl, 1e-12)
        return p_c_stack / swelling_ratio ** (1.0 / self.params.kap)

    def give_stress_stack(self, p_stack, p_c_stack=None, q_stack=None):
        """ "
        Calculate current stress stack from p, p_c, q. If q is not provided,
        check elastic state (q=0), otherwise pull to yield surface.
        """
        if p_c_stack is None:
            p_c_stack = p_stack

        if q_stack is None:
            # Elastic state, q=0
            q_stack = jnp.zeros_like(p_stack)
        else:
            q_p_stack = get_qp_ys(p_c_stack, p_stack, self.params.M)

            q_calc_stack = q_p_stack * p_stack

            # check YS
            q_stack = jnp.where(
                jnp.abs(q_stack - q_calc_stack) > 0, q_calc_stack, q_stack
            )

        stress_stack = reconstruct_stress_from_triaxial(
            p_stack=p_stack, q_stack=q_stack
        )
        return stress_stack

    def create_state_from_stress(
        self,
        stress_stack: Float[Array, "num_points 3 3"],
        p_c_stack: Float[Array, "num_points"] | None = None,
    ) -> ModifiedCamClayHEState:
        """Initialize internal variables directly from a stress stack."""
        be_initial, p_stack = jax.vmap(invert_stress, in_axes=(0, None, None, None))(
            stress_stack,
            self.params.p_ref_model,
            self.params.kap,
            self.params.poisson_ratio,
        )

        # normally consolidated state by default
        if p_c_stack is None:
            p_c_stack = p_stack

        eps_v_p_stack = get_eps_v_p_hr(p_c_stack, self.params.p_ref_model, self._cp)

        convergence = dummy_convergence(
            self.debug_convergence,
            self.NUM_NEWTON_ITERS,
            self.NUM_RESIDUALS,
            self.NUM_UNKNOWNS,
        )

        return ModifiedCamClayHEState(
            be_stack=be_initial,
            eps_v_p_stack=eps_v_p_stack,
            convergence=convergence,
        )

    def create_state(
        self,
        mp_state: MaterialPointState,
        initial: ModifiedCamClayHEState | None = None,
    ) -> ModifiedCamClayHEState:
        """Create state from material-point stress and density.

        A complete state supplied through ``initial`` is used unchanged.
        Otherwise, ``p_c`` is derived from the material-point pressure and
        density (specific volume) by inverting the swelling line.
        """
        if initial is not None:
            return initial

        be_initial, p_stack = jax.vmap(invert_stress, in_axes=(0, None, None, None))(
            mp_state.stress_stack,
            self.params.p_ref_model,
            self.params.kap,
            self.params.poisson_ratio,
        )

        specific_volume_stack = self.specific_volume_from_density(
            mp_state.density_stack
        )

        numerator = self.params.N * (self.params.p_ref_model**self.params.lam)
        denominator = specific_volume_stack * (p_stack**self.params.kap)
        exponent = 1.0 / (self.params.lam - self.params.kap)
        p_c_stack = (numerator / denominator) ** exponent

        eps_v_p_stack = get_eps_v_p_hr(p_c_stack, self.params.p_ref_model, self._cp)

        convergence = dummy_convergence(
            self.debug_convergence,
            self.NUM_NEWTON_ITERS,
            self.NUM_RESIDUALS,
            self.NUM_UNKNOWNS,
        )

        return ModifiedCamClayHEState(
            be_stack=be_initial,
            eps_v_p_stack=eps_v_p_stack,
            convergence=convergence,
        )

    def _update_stress(
        self,
        F_inc: Float[Array, "3 3"],
        stress_prev: Float[Array, "3 3"],
        density: float | Float[Array, ""],
        density_ref: float | Float[Array, ""],
        state_prev: ModifiedCamClayHEState,
        dt: float | Float[Array, ""],
    ) -> tuple[Float[Array, "3 3"], ModifiedCamClayHEState]:
        del stress_prev, density, density_ref, dt

        be_prev = state_prev.be_stack
        eps_v_p_prev = state_prev.eps_v_p_stack

        # Elastic predictor
        be_tr = F_inc @ be_prev @ F_inc.T

        eigvals, V = jnp.linalg.eigh(be_tr)
        eigvals = jnp.maximum(eigvals, 1e-12)

        # Hencky Strain (Compression Positive)
        eps_e_tr = -0.5 * jnp.log(eigvals)
        eps_e_v_tr = jnp.sum(eps_e_tr)
        eps_e_q_tr = eps_e_tr - (eps_e_v_tr / 3.0)

        eps_e_v_tr = jnp.maximum(eps_e_v_tr, 0.0)

        p_tr = get_pressure_from_eps_v_e(
            eps_e_v_tr, self.params.p_ref_model, self.params.kap
        )

        bulk_modulus_tr = get_bulk_modulus(self.params.kap, p_tr, self.params.bulk_modulus_min, self.params.bulk_modulus_max)
        shear_modulus_tr = get_shear_modulus(self.params.poisson_ratio, bulk_modulus_tr)

        s_tr = 2.0 * shear_modulus_tr * eps_e_q_tr
        sqrt_J2_tr = jnp.sqrt(jnp.maximum(0.5 * jnp.sum(s_tr**2), 1e-12))
        q_tr = jnp.sqrt(3.0) * sqrt_J2_tr

        p_c_tr = get_p_c_from_eps_v_p(eps_v_p_prev, self.params.p_ref_model, self._cp)

        yf = yield_function(p_tr, p_c_tr, q_tr, self.params.M)
        is_ep = yf > 0.0

        def elastic_update():
            s_next = s_tr * (q_tr / jnp.maximum(q_tr, 1e-12))
            stress_principal = s_next + p_tr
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
            return tau_next, be_next, eps_v_p_prev, convergence

        def pull_to_ys():
            # https://github.com/patrick-kidger/optimistix/issues/132
            # Here we have safe values to avoid nan during compile time
            safe_mask = lambda x, default: jnp.where(is_ep, x, default)
            q_tr_safe = safe_mask(q_tr, 1e-6)
            u_p_c_prev = jnp.log(safe_mask(p_c_tr, self.params.p_min_calc))

            def residuals(sol, args):
                pmulti, u_p_c = sol
                p_c_next = jnp.exp(u_p_c)

                eps_p_v_hr = get_eps_v_p_hr(
                    p_c_next, self.params.p_ref_model, self._cp
                )

                deps_p_v_hr = eps_p_v_hr - eps_v_p_prev

                p_next = get_pressure_from_eps_v_e(
                    eps_e_v_tr - deps_p_v_hr, self.params.p_ref_model, self.params.kap
                )

                bulk_modulus_next = get_bulk_modulus(
                    self.params.kap, p_next, self.params.bulk_modulus_min, self.params.bulk_modulus_max
                )

                shear_modulus_next = get_shear_modulus(self.params.poisson_ratio, bulk_modulus_next)

                factor = 1 / (1 + 6.0 * shear_modulus_next * pmulti)

                s_next = s_tr * factor

                q_next = q_tr_safe * factor

                deps_v_p_fr = (
                    pmulti * (2.0 * p_next - p_c_next) * self.params.M**2
                )

                yf_next = yield_function(p_next, p_c_next, q_next, self.params.M)

                # maybe volumetric strains need rescaling for the residuals?
                # ... from tests, tests show that the residuals are very small,
                #  so maybe not necessary
                deps_scale = 1.0

                yf_scale = bulk_modulus_tr
                R = jnp.array(
                    [yf_next / yf_scale, (deps_v_p_fr - deps_p_v_hr) / deps_scale]
                )

                aux = (p_next, s_next, shear_modulus_next, bulk_modulus_next, eps_p_v_hr)

                return R, aux

            # Newton-Raphson solver for the 2x2 system
            # replacing optimistix root finder...
            def step_fn(carry, _):
                x = carry

                R_func = lambda v: residuals(v, None)[0]

                # Using forward-mode AD for Jacobian (fast for 2x2)
                J = jax.jacfwd(R_func)(x)
                R = R_func(x)

                # inversion in helper file, safe for AD
                inv_J = inv_2x2_robust(J)

                dx = -(inv_J @ R)

                # Damping (0.8 is safer... could be a parameter?)
                x_new = x + 0.8 * dx

                # --- NAN GUARD ---
                # If Jacobian was singular or update exploded, dx might be NaN.
                # In that case, ignore the update (x_new = x).
                is_bad = jnp.any(jnp.isnan(x_new)) | jnp.any(jnp.isinf(x_new))
                x_new = jnp.where(is_bad, x, x_new)

                # Prevent negative plastic multiplier i
                x_new = x_new.at[0].set(jnp.maximum(x_new[0], 0.0))
                x_new = x_new.at[1].set(jnp.maximum(x_new[1], 0.0))
                convergence = None
                if self.debug_convergence:
                    convergence = Convergence(
                        residuals=R,
                        unknowns=x,
                        jacobians=J,
                    )
                return x_new, convergence

            x_init = jnp.array([0.0, u_p_c_prev])

            # JAX unrolls the loops here
            x_final, convergence = jax.lax.scan(
                step_fn, x_init, None, length=self.NUM_NEWTON_ITERS
            )

            pmulti_curr, u_p_c_final = x_final[0], x_final[1]

            _, aux = residuals(x_final, None)

            p_next, s_next, shear_modulus_next, bulk_modulus_next, eps_p_v_hr = aux

            eps_e_v_next = get_eps_v_e(p_next, self.params.p_ref_model, self.params.kap)

            bulk_modulus_next = get_bulk_modulus(
                self.params.kap, p_next, self.params.bulk_modulus_min, self.params.bulk_modulus_max
            )
            shear_modulus_next = get_shear_modulus(self.params.poisson_ratio, bulk_modulus_next)
            eps_e_q_next = s_next / (2.0 * shear_modulus_next)

            eps_e_next = eps_e_q_next + eps_e_v_next / 3.0

            stress_principal = s_next + p_next

            tau_next = (V * stress_principal) @ V.T

            be_next = (V * jnp.exp(-2.0 * eps_e_next)) @ V.T

            return tau_next, be_next, eps_p_v_hr, convergence

        # We treat it as disconnected at low pressures
        stress_next, be_next, eps_v_p_next, convergence = jax.lax.cond(
            p_tr > 0.0,
            lambda: jax.lax.cond(is_ep, pull_to_ys, elastic_update),
            lambda: (
                jnp.zeros((3, 3)),
                jnp.eye(3),
                eps_v_p_prev,
                dummy_convergence(
                    self.debug_convergence,
                    self.NUM_NEWTON_ITERS,
                    self.NUM_RESIDUALS,
                    self.NUM_UNKNOWNS,
                ),
            ),
        )

        state_next = ModifiedCamClayHEState(
            be_stack=be_next,
            eps_v_p_stack=eps_v_p_next,
            convergence=convergence,
        )

        return stress_next, state_next

    def get_dt_crit(
        self, mp_state: MaterialPointState, cell_size: float, alpha: float = 0.5
    ) -> Float[Array, ""]:
        density = mp_state.mass_stack / mp_state.volume_stack
        p = jnp.maximum(mp_state.pressure_stack, self.params.p_min_calc)
        bulk_modulus = get_bulk_modulus(self.params.kap, p, self.params.bulk_modulus_min, self.params.bulk_modulus_max)
        shear_modulus = get_shear_modulus(self.params.poisson_ratio, bulk_modulus)

        c_p = jnp.sqrt((bulk_modulus + (4.0 / 3.0) * shear_modulus) / density)
        vel_mag = jnp.linalg.norm(mp_state.velocity_stack, axis=1)
        max_speed = jnp.max(c_p + vel_mag)

        return (alpha * cell_size) / (max_speed + 1e-9)


# This code makes available helper functions on the class for user-facing API
_helpers = (
    "yield_function",
    "get_pressure_mcc",
    "get_nc_pressure_mcc",
    "get_s",
    "get_bulk_modulus",
    "get_shear_modulus",
    "get_v_ncl",
    "get_v_f_kappa",
    "get_v_sl",
    "get_qp_ys",
    "get_v_csl",
)

for _name in _helpers:
    _fn = globals().get(_name)
    if _fn is not None:
        setattr(ModifiedCamClayHE, _name, staticmethod(_fn))
