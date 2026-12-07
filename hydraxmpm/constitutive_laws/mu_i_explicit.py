# Copyright (c) 2024, Retiefasuarus
# SPDX-License-Identifier: BSD-3-Clause

"""Weakly compressible explicit mu(I) rheology with a logarithmic pressure EOS."""

from __future__ import annotations

from typing import Optional

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from ..material_points.material_points import MaterialPointState
from .constitutive_law import ConstitutiveLaw, ConstitutiveLawState, MaterialParams
from .mu_i_incompressible import (
    StaticRegularizationType,
    _apply_viscosity_cfl,
    _static_regularization_ratio,
)


class MuIExplicitParams(MaterialParams):
    mu_s: float | Float[Array, ""]
    mu_d: float | Float[Array, ""]
    I_0: float | Float[Array, ""]
    grain_diameter: float | Float[Array, ""]
    cell_size: float | Float[Array, ""]
    bulk_modulus: float | Float[Array, ""] = 1.0e6
    grain_density: float | Float[Array, ""] = 2650.0
    alpha: float | Float[Array, ""] = 74.0
    regularization_rate: float | Float[Array, ""] = 28.0
    static_regularization: StaticRegularizationType = eqx.field(static=True, default="sr")
    p_min_calc: float | Float[Array, ""] = 0.0
    viscosity_cfl: float | Float[Array, ""] = 0.125


class MuIExplicitState(ConstitutiveLawState):
    pass


class MuIExplicit(ConstitutiveLaw[MuIExplicitState, None]):
    """Compression-positive mu(I) stress with a Hencky-log pressure EOS."""

    params: MuIExplicitParams | MaterialParams
    debug_convergence: bool = eqx.field(static=True, default=False)

    def __init__(
        self,
        *,
        params: MuIExplicitParams | MaterialParams,
        debug_convergence: bool = False,
    ):
        if params.alpha <= 0.0:
            raise ValueError("alpha must be positive")
        if params.regularization_rate <= 0.0:
            raise ValueError("regularization_rate must be positive")
        if params.static_regularization not in ("exp", "sr"):
            raise ValueError("static_regularization must be one of {'exp', 'sr'}")
        self.params = params
        self.debug_convergence = debug_convergence

    def create_state(
        self,
        mp_state: Optional[MaterialPointState] = None,
        initial: None = None,
    ) -> MuIExplicitState:
        del mp_state, initial
        return MuIExplicitState()

    def pressure_from_density(self, density_stack, density_ref_stack, law_state=None):
        """Return compression-positive pressure from the logarithmic EOS."""
        del law_state
        ratio = jnp.maximum(density_stack / density_ref_stack, 1e-17)
        return self.params.bulk_modulus * jnp.log(ratio)

    def density_from_pressure(self, pressure_stack, density_ref_stack, law_state=None):
        """Invert the logarithmic EOS for bulk density."""
        del law_state
        return density_ref_stack * jnp.exp(pressure_stack / self.params.bulk_modulus)

    def give_v_ref_stack(self, density_ref_stack):
        """Return reference specific volume, retained for existing callers."""
        return self.params.grain_density / density_ref_stack

    def give_density_stack(self, p_stack, density_ref_stack):
        """Return density at the supplied pressure, retained for existing callers."""
        return self.density_from_pressure(p_stack, density_ref_stack)

    def _update_stress(
        self,
        F_inc: Float[Array, "3 3"],
        stress_prev: Float[Array, "3 3"],
        density: Float[Array, ""],
        density_ref: Float[Array, ""],
        state_prev: MuIExplicitState,
        dt: float | Float[Array, ""],
    ) -> tuple[Float[Array, "3 3"], MuIExplicitState]:
        del stress_prev
        prm = self.params
        L = (jnp.eye(3) - F_inc) / dt
        D = 0.5 * (L + L.T)
        Ddev = D - (jnp.trace(D) / 3.0) * jnp.eye(3)
        gamma = jnp.sqrt(jnp.maximum(2.0 * jnp.sum(Ddev * Ddev), 1e-16))
        p = self.pressure_from_density(density, density_ref)
        p_safe = jnp.maximum(p, prm.p_min_calc)
        ratio = _static_regularization_ratio(
            gamma, prm.static_regularization, prm.alpha, prm.regularization_rate
        )
        eta_s = prm.mu_s * p_safe * ratio
        pconf = prm.I_0 * jnp.sqrt(p_safe / prm.grain_density)
        eta_d = prm.grain_diameter * p_safe * (prm.mu_d - prm.mu_s) / (
            pconf + prm.grain_diameter * gamma + 1e-12
        )
        eta = _apply_viscosity_cfl(
            eta_s + eta_d, density, dt, prm.cell_size, prm.viscosity_cfl
        )
        stress = p_safe * jnp.eye(3) + 2.0 * eta * Ddev
        J = density_ref / jnp.maximum(density, 1e-9)
        return jnp.where(p < 1e-12, jnp.zeros((3, 3)), J * stress), state_prev

    def get_dt_crit(
        self,
        mp_state: MaterialPointState,
        cell_size: float,
        alpha: float = 0.5,
    ) -> Float[Array, ""]:
        """Estimate the acoustic timestep from the bulk modulus."""
        density = mp_state.mass_stack / mp_state.volume_stack
        wave_speed = jnp.sqrt(self.params.bulk_modulus / density)
        speed = jnp.linalg.norm(mp_state.velocity_stack, axis=1)
        return alpha * cell_size / (jnp.max(wave_speed + speed) + 1e-9)
