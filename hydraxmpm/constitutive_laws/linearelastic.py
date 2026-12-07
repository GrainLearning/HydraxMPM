# Copyright (c) 2024, Retiefasuarus
# SPDX-License-Identifier: BSD-3-Clause
#
# Part of HydraxMPM: https://github.com/GrainLearning/HydraxMPM

# -*- coding: utf-8 -*-

import equinox as eqx
import jax.numpy as jnp

from .constitutive_law import ConstitutiveLawState
from .constitutive_law import ConstitutiveLaw
from .constitutive_law import MaterialParams

from ..material_points.material_points import MaterialPointState

from jaxtyping import Float, Array

from ..utils.math_helpers import (
    get_sym_tensor,
    get_spin_tensor,
    get_jaumann_increment,
)


class LinearElasticState(ConstitutiveLawState):
    """
    State for Linear Elasticity.

    We store 'stress_ref' here.
    In an incremental formulation, this usually represents the Initial Stress (sigma_0)
    (e.g., geostatic stress) that the material started with.
    """

    stress_ref_stack: Float[Array, "num_points 3 3"]
    pass


class LinearElasticParams(MaterialParams):
    bulk_modulus: float | Float[Array, ""]
    poisson_ratio: float | Float[Array, ""]


class LinearElasticLaw(ConstitutiveLaw[LinearElasticState, None]):
    """Isotropic linear elastic material solved in incremental form.

    Attributes:
        E: Young's modulus.
        params: Bulk modulus and Poisson's ratio.
        shear_modulus: Shear modulus.
        lam: Lame modulus.
    """

    params: LinearElasticParams | MaterialParams
    E: float | Float[Array, ""]
    shear_modulus: float | Float[Array, ""]
    lam: float | Float[Array, ""]

    debug_convergence: bool = eqx.field(static=True, default=False)

    def __init__(self, *, params: LinearElasticParams | MaterialParams):
        """Initialize the isotropic linear elastic material."""

        self.params = params
        self.E = 3.0 * params.bulk_modulus * (1.0 - 2.0 * params.poisson_ratio)
        self.shear_modulus = self.E / (2.0 * (1.0 + params.poisson_ratio))
        self.lam = params.bulk_modulus - (2.0 / 3.0) * self.shear_modulus

    def create_state(
        self,
        mp_state: MaterialPointState,
        initial: None = None,
    ) -> LinearElasticState:
        """Create the constitutive law state."""
        del initial
        return self.create_state_from_stress(mp_state.stress_stack)

    def create_state_from_stress(
        self,
        stress_stack: Float[Array, "num_points 3 3"],
    ) -> LinearElasticState:
        """Initialize internal variables directly from a stress stack."""
        return LinearElasticState(stress_ref_stack=stress_stack)

    def _update_stress(
        self,
        F_inc: Float[Array, "3 3"],
        stress_prev: Float[Array, "3 3"],
        density: float | Float[Array, ""],
        density_ref: float | Float[Array, ""],
        state_prev: LinearElasticState,
        dt: float | Float[Array, ""],
    ) -> tuple[Float[Array, "3 3"], LinearElasticState]:

        L = (jnp.eye(3) - F_inc) / dt
        D = get_sym_tensor(L)
        W = get_spin_tensor(L)
        deps = D * dt

        stress_prev_rot = get_jaumann_increment(stress_prev, W, dt)

        stress_next = (
            stress_prev_rot
            + self.lam * jnp.trace(deps) * jnp.eye(3)
            + 2.0 * self.shear_modulus * deps
        )

        J = density_ref / jnp.maximum(density, 1e-9)
        return J * stress_next, state_prev

    def get_dt_crit(
        self,
        material_points_state: MaterialPointState,
        cell_size: float,
        alpha: float = 0.5,
    ) -> Float[Array, ""]:
        """
        CFL condition based on P-wave speed.
        v_p = sqrt( (bulk_modulus + 4/3G) / rho )
        """
        rho = material_points_state.mass_stack / material_points_state.volume_stack

        # Dilational wave speed
        # constrained modulus M = bulk_modulus + 4/3G
        M = self.params.bulk_modulus + (4.0 / 3.0) * self.shear_modulus
        c_dil = jnp.sqrt(M / rho)

        # Particle velocity
        vel_mag = jnp.linalg.norm(material_points_state.velocity_stack, axis=1)

        max_signal_speed = jnp.max(c_dil + vel_mag)

        return (alpha * cell_size) / (max_signal_speed + 1e-9)
