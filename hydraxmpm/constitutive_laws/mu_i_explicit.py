# Copyright (c) 2024, Retiefasuarus
# SPDX-License-Identifier: BSD-3-Clause
#
# Part of HydraxMPM: https://github.com/GrainLearning/HydraxMPM

# -*- coding: utf-8 -*-

"""Implementation of µ(I) rheology with selectable static regularization."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from .constitutive_law import ConstitutiveLawState, ConstitutiveLaw
from ..material_points.material_points import MaterialPointState

from jaxtyping import Float, Array
from typing import Tuple, Optional, Literal

StaticRegularizationType = Literal["exp", "sr"]


def _static_regularization_exp(shear_rate, regularization_rate):
    """Return ``(1-exp(-gamma/rate))/gamma`` and its zero-rate limit.

    The shear-rate invariant is nonnegative. The condition below evaluates the
    regular expression for positive rates and supplies its analytical
    ``1 / regularization_rate`` limit exactly at zero; it is not a sign test for
    a signed shear component.
    """
    shear_rate_safe = jnp.maximum(shear_rate, jnp.finfo(shear_rate.dtype).tiny)
    return jnp.where(
        shear_rate > 0.0,
        -jnp.expm1(-shear_rate / regularization_rate) / shear_rate_safe,
        1.0 / regularization_rate,
    )


def _static_regularization_sr(shear_rate, alpha):
    """Return ``1 / sqrt(shear_rate**2 + alpha**2)``."""
    return 1.0 / jnp.sqrt(shear_rate**2 + alpha**2)


def _static_regularization_ratio(
    shear_rate,
    regularization_type: StaticRegularizationType,
    alpha,
    regularization_rate,
):
    """Dispatch static-viscosity regularization used in eta_static."""
    if regularization_type == "exp":
        return _static_regularization_exp(shear_rate, regularization_rate)
    if regularization_type == "sr":
        return _static_regularization_sr(shear_rate, alpha)
    raise ValueError("static_regularization must be one of {'exp', 'sr'}")


def _apply_viscosity_cfl(viscosity, density, dt, cell_size, viscosity_cfl):
    """Cap viscosity at the explicit diffusion limit for the current discretization."""
    dt_safe = jnp.maximum(dt, jnp.finfo(jnp.asarray(dt).dtype).tiny)
    viscosity_limit = viscosity_cfl * density * cell_size**2 / dt_safe
    return jnp.minimum(viscosity, viscosity_limit)


class MuIExplicitState(ConstitutiveLawState):
    """State for Mu(I) rheology.

    Stores the reference density to compute pressure via a linear Equation of State.
    """

    pass


class MuIExplicit(ConstitutiveLaw):
    """
    Weakly-compressible µ(I) Rheology for dense granular flows.

    Based on:
    Jop et al. (2006) "A constitutive law for dense granular flows."

    Features:
    - Hencky-log Equation of State (Bulk Modulus), Kirchhoff-stress output.
    - Selectable exponential or square-root regularization of the static term.
    - Tension cutoff (cohesionless).
    - Explicit viscosity-CFL cap, matching the incompressible MuI_IC variant.

    ``static_regularization='exp'`` applies the exponential form
    ``(1 - exp(-shear_rate / regularization_rate)) / shear_rate``, following
    Franci and Cremonesi (2019), "3D regularized μ(I)-rheology...". The
    ``'sr'`` option applies the square-root form
    ``1 / sqrt(shear_rate**2 + alpha**2)`` and reproduces this class's
    previous (pre-port) behavior exactly.
    """

    # Material Constants
    mu_s: float | Float[Array, ""]  # Static friction coefficient
    mu_d: float | Float[Array, ""]  # Dynamic friction coefficient
    I_0: float | Float[Array, ""]  # Inertial number constant
    K: float | Float[Array, ""]  # Bulk Modulus
    rho_p: float | Float[Array, ""]  # Particle grain density
    d_p: float | Float[Array, ""]  # Mean particle diameter

    # Regularization parameters
    alpha: float | Float[Array, ""]
    regularization_rate: float | Float[Array, ""]
    static_regularization: StaticRegularizationType = eqx.field(static=True)

    # Viscosity-CFL parameters
    cell_size: float | Float[Array, ""]
    viscosity_cfl: float | Float[Array, ""]

    # Stability parameters
    p_min_calc: float | Float[Array, ""] = 0.0

    debug_convergence: bool = eqx.field(static=True, default=False)

    def __init__(
        self,
        *,
        mu_s: float | Float[Array, ""],
        mu_d: float | Float[Array, ""],
        I_0: float | Float[Array, ""],
        d_p: float | Float[Array, ""],
        cell_size: float | Float[Array, ""] = 1.0,
        K: float | Float[Array, ""] = 1.0e6,
        rho_p: float | Float[Array, ""] = 2650.0,
        alpha: float | Float[Array, ""] = 74.0,
        regularization_rate: float | Float[Array, ""] = 28.0,
        static_regularization: StaticRegularizationType = "sr",
        p_min_calc: float | Float[Array, ""] = 0.0,
        viscosity_cfl: float | Float[Array, ""] = 0.125,
        debug_convergence: bool = True,
    ):
        """
        Initialize the µ(I) Rheology model.

        Args:
            mu_s: Static friction coefficient.
            mu_d: Dynamic friction coefficient.
            I_0: Reference Inertial number (material constant).
            d_p: Particle diameter (needed for Inertial number calculation).
            cell_size: Grid spacing, used by the viscosity-CFL cap.
            K: Bulk Modulus for pressure calculation.
            rho_p: Density of the grains (not the bulk).
            alpha: Parameter for the square-root (``'sr'``) regularization.
            regularization_rate: Rate for the exponential (``'exp'``)
                regularization.
            static_regularization: Static-term regularization model: ``'exp'``
                for the exponential form or ``'sr'`` for the square-root form
                (the original, pre-port behavior).
            p_min_calc: Minimum pressure used in denominator calculations for stability.
            viscosity_cfl: Explicit viscosity-CFL cap coefficient.
        """
        self.mu_s = mu_s
        self.mu_d = mu_d
        self.I_0 = I_0
        self.d_p = d_p
        self.K = K
        self.rho_p = rho_p
        self.cell_size = cell_size
        self.viscosity_cfl = viscosity_cfl

        if alpha <= 0.0:
            raise ValueError("alpha must be positive")
        if regularization_rate <= 0.0:
            raise ValueError("regularization_rate must be positive")
        if static_regularization not in ("exp", "sr"):
            raise ValueError("static_regularization must be one of {'exp', 'sr'}")
        self.alpha = alpha
        self.regularization_rate = regularization_rate
        self.static_regularization = static_regularization

        self.p_min_calc = p_min_calc

        self.debug_convergence = debug_convergence

    def create_state(
        self, mp_state: Optional[MaterialPointState] = None
    ) -> MuIExplicitState:
        return MuIExplicitState()

    def give_v_ref_stack(self, density_ref_stack):
        """Calculate reference specific volume v_ref = rho_p / rho_ref."""
        return self.rho_p / density_ref_stack

    def give_density_stack(
        self,
        p_stack,
        density_ref_stack,
    ):
        """Get reference density given current pressure
        and density
        """

        # specific volume at reference pressure

        v_ref = self.give_v_ref_stack(density_ref_stack)

        # specific volume at current pressure
        v = v_ref * jnp.exp(-p_stack / self.K)

        return self.rho_p / v

    def _update_stress(self, F_inc, rho, density_ref, dt):

        # velocity gradient
        # Compression is positive
        L = (jnp.eye(3) - F_inc) / dt

        deps_dt = 0.5 * (L + L.T)

        deps_v = jnp.trace(deps_dt)

        deps_dev = deps_dt - (deps_v / 3.0) * jnp.eye(3)

        dot_gamma = jnp.sqrt(jnp.maximum(2.0 * jnp.sum(deps_dev * deps_dev), 1e-16))

        # Hencky EOS: p = K * log(rho/density_ref)
        p = self.K * jnp.log(jnp.maximum(rho / density_ref, 1e-17))

        J = density_ref / jnp.maximum(rho, 1e-9)

        def connected_update():

            p_safe = jnp.maximum(p, self.p_min_calc)

            ratio = _static_regularization_ratio(
                dot_gamma,
                self.static_regularization,
                self.alpha,
                self.regularization_rate,
            )
            eta_s = self.mu_s * p_safe * ratio

            delta_mu = self.mu_d - self.mu_s

            # #  pressure confinement term
            pconf = self.I_0 * jnp.sqrt(p_safe / self.rho_p)

            eta_d = (self.d_p * p_safe * delta_mu) / (
                pconf + self.d_p * dot_gamma + 1e-12
            )

            eta_total = _apply_viscosity_cfl(
                eta_s + eta_d, rho, dt, self.cell_size, self.viscosity_cfl
            )

            stress = p_safe * jnp.eye(3) + 2.0 * eta_total * deps_dev
            # convert to Kirchhoff stress
            return J * stress

        is_tension = p < 1e-12

        stress_next = jax.lax.cond(
            is_tension, lambda: jnp.zeros((3, 3)), connected_update
        )

        return stress_next

    def update(
        self,
        mp_state: MaterialPointState,
        law_state: MuIExplicitState,
        dt: float | Float[Array, ""],
    ) -> Tuple[MaterialPointState, MuIExplicitState]:

        new_stress_stack = jax.vmap(self._update_stress, in_axes=(0, 0, 0, None))(
            mp_state.F_inc_stack, mp_state.density_stack, mp_state.density_ref_stack, dt
        )

        new_mp = eqx.tree_at(lambda s: s.stress_stack, mp_state, new_stress_stack)

        return new_mp, law_state

    def get_dt_crit(
        self, mp_state, cell_size: float, alpha: float = 0.5
    ) -> Float[Array, ""]:
        """Critical timestep based on Bulk Modulus wave speed."""

        def particle_wave_speed(rho):
            # c = sqrt(K / rho)
            return jnp.sqrt(self.K / rho)

        rho_stack = mp_state.mass_stack / mp_state.volume_stack
        c_stack = jax.vmap(particle_wave_speed)(rho_stack)

        vel_mag_stack = jnp.linalg.norm(mp_state.velocity_stack, axis=1)

        max_wave_speed = jnp.max(c_stack + vel_mag_stack)

        return (alpha * cell_size) / (max_wave_speed + 1e-9)
