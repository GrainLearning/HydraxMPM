# Copyright (c) 2024, Retiefasuarus
# SPDX-License-Identifier: BSD-3-Clause
#
# Part of HydraxMPM: https://github.com/GrainLearning/HydraxMPM

# -*- coding: utf-8 -*-

"""Constitutive model for a nearly incompressible Newtonian fluid."""

import equinox as eqx
import jax
import jax.numpy as jnp

from .constitutive_law import ConstitutiveLawState
from .constitutive_law import ConstitutiveLaw
from .constitutive_law import MaterialParams

from ..material_points.material_points import MaterialPointState

from jaxtyping import Float, Array

from typing import Any, Tuple, Optional


class NewtonFluidState(ConstitutiveLawState):
    pass


class NewtonFluidParams(MaterialParams):
    bulk_modulus: float | Float[Array, ""] = 2e6  # Bulk modulus
    viscosity: float | Float[Array, ""] = 1e-3
    beta: float | Float[Array, ""] = 7.0  # EOS exponent


class NewtonFluid(ConstitutiveLaw[NewtonFluidState, None]):
    """Nearly incompressible Newtonian fluid."""

    params: NewtonFluidParams | MaterialParams
    debug_convergence: bool = eqx.field(static=True, default=False)

    def __init__(
        self,
        *,
        params: NewtonFluidParams | MaterialParams,
        debug_convergence: bool = False,
    ):
        """Initialize the nearly incompressible Newtonian fluid material."""
        self.params = params
        self.debug_convergence = debug_convergence

    def create_state(
        self,
        mp_state: Optional[MaterialPointState] = None,
        initial: None = None,
    ) -> NewtonFluidState:
        del mp_state, initial
        return NewtonFluidState()

    def density_from_pressure(self, pressure_stack, density_ref_stack, law_state=None):
        """Return density for the power-law Tait-Murnaghan EOS."""
        del law_state
        ratio_inv = jnp.maximum(pressure_stack / self.params.bulk_modulus + 1.0, 1e-9)
        return density_ref_stack * (ratio_inv ** (1.0 / self.params.beta))

    def pressure_from_density(self, density_stack, density_ref_stack, law_state=None):
        """Return pressure for the power-law Tait-Murnaghan EOS."""
        del law_state
        ratio = jnp.maximum(density_stack / density_ref_stack, 1e-6)
        return self.params.bulk_modulus * (ratio**self.params.beta - 1.0)

    def _update_stress(
        self,
        F_inc: Float[Array, "3 3"],
        stress_prev: Float[Array, "3 3"],
        density: float | Float[Array, ""],
        density_ref: float | Float[Array, ""],
        state_prev: NewtonFluidState,
        dt: float | Float[Array, ""],
    ) -> Tuple[Float[Array, "3 3"], NewtonFluidState]:
        """Calculates Cauchy stress for a single material point."""
        del stress_prev

        # Strain rate symmetric part of velocity gradient L
        L = (jnp.eye(3) - F_inc) / dt

        deps_dt = 0.5 * (L + L.T)

        deps_v = jnp.trace(deps_dt)

        deps_dev = deps_dt - (deps_v / 3.0) * jnp.eye(3)

        # EOS
        ratio = density / density_ref
        ratio = jnp.maximum(ratio, 1e-6)  # Stability
        p = self.params.bulk_modulus * (ratio**self.params.beta - 1.0)

        # clip negative pressure to disallow tension
        p = jnp.maximum(p, 0.0)

        # Cauchy stress calculation
        stress = p * jnp.eye(3) + (2.0 * self.params.viscosity * deps_dev)
        J = density_ref / jnp.maximum(density, 1e-9)

        return J * stress, state_prev

    def get_dt_crit(
        self, mp_state, cell_size: float, alpha: float = 0.5
    ) -> Float[Array, ""]:
        """Calculates CFL limit based on sound speed."""

        def particle_c(density):
            return jnp.sqrt(self.params.bulk_modulus * self.params.beta / density)

        density = mp_state.mass_stack / mp_state.volume_stack
        c_sound = jax.vmap(particle_c)(density)

        # Particle Velocity
        vel_mag = jnp.linalg.norm(mp_state.velocity_stack, axis=1)

        # Max signal speed
        max_signal = jnp.max(c_sound + vel_mag)

        # Avoid div zero
        return (alpha * cell_size) / (max_signal + 1e-9)
