# Copyright (c) 2024, Retiefasuarus
# SPDX-License-Identifier: BSD-3-Clause
#
# Part of HydraxMPM: https://github.com/GrainLearning/HydraxMPM

# -*- coding: utf-8 -*-

from typing import Generic, Optional, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from ..material_points.material_points import MaterialPointState


class Convergence(eqx.Module):
    residuals: Float[Array, "..."]
    unknowns: Float[Array, "..."]
    jacobians: Float[Array, "..."]


class ConstitutiveLawState(eqx.Module):
    """Base PyTree for particle-wise constitutive internal variables."""

    pass


class ConstitutiveParams(eqx.Module):
    """Base PyTree for a constitutive law's material parameters."""

    pass


class MaterialParams(ConstitutiveParams):
    """Base PyTree for a model's physical material parameters.

    Does not declare ``poisson_ratio``/``grain_density`` itself: not every model is an
    isotropic elastic solid with one Poisson's ratio, and not every model
    has a grain density. Each model declares the fields it actually uses.
    """

    pass


StateT = TypeVar("StateT", bound=ConstitutiveLawState)
InitialT = TypeVar("InitialT")


def dummy_convergence(
    debug_convergence: bool,
    NUM_NEWTON_ITERS: int,
    NUM_RESIDUALS: int,
    NUM_UNKNOWNS: int,
) -> Optional[Convergence]:

    if not debug_convergence:
        return None

    convergence = Convergence(
        residuals=jnp.zeros((NUM_NEWTON_ITERS, NUM_RESIDUALS)),
        unknowns=jnp.zeros((NUM_NEWTON_ITERS, NUM_UNKNOWNS)),
        jacobians=jnp.zeros((NUM_NEWTON_ITERS, NUM_UNKNOWNS, NUM_UNKNOWNS)),
    )
    return convergence


class ConstitutiveLaw(eqx.Module, Generic[StateT, InitialT]):
    """Base class for local and coupled constitutive laws."""

    debug_convergence: bool = eqx.field(static=True)

    def create_state(
        self,
        mp_state: MaterialPointState,
        initial: InitialT | None = None,
    ) -> StateT:
        """Create the stacked constitutive state for all material points."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement `create_state()`."
        )

    def density_from_pressure(
        self,
        pressure_stack: Float[Array, "num_points"],
        density_ref_stack: Float[Array, "num_points"],
        law_state: StateT | None = None,
    ) -> Float[Array, "num_points"]:
        """Return density from pressure and optional constitutive state."""
        raise NotImplementedError(
            f"{type(self).__name__} does not define a pressure-density relation."
        )

    def pressure_from_density(
        self,
        density_stack: Float[Array, "num_points"],
        density_ref_stack: Float[Array, "num_points"],
        law_state: StateT | None = None,
    ) -> Float[Array, "num_points"]:
        """Return pressure from density and optional constitutive state."""
        raise NotImplementedError(
            f"{type(self).__name__} does not define a density-pressure relation."
        )

    def specific_volume_from_density(
        self,
        density_stack: Float[Array, "num_points"],
    ) -> Float[Array, "num_points"]:
        """Return the model-specific volume measure from bulk density."""
        raise NotImplementedError(
            f"{type(self).__name__} does not define a specific-volume relation."
        )

    def density_from_specific_volume(
        self,
        specific_volume_stack: Float[Array, "num_points"],
    ) -> Float[Array, "num_points"]:
        """Return bulk density from the model-specific volume measure."""
        raise NotImplementedError(
            f"{type(self).__name__} does not define a specific-volume relation."
        )

    def _update_stress(
        self,
        F_inc: Float[Array, "3 3"],
        stress_prev: Float[Array, "3 3"],
        density: Float[Array, ""],
        density_ref: Float[Array, ""],
        state_prev: StateT,
        dt: float | Float[Array, ""],
    ) -> tuple[Float[Array, "3 3"], StateT]:
        """Integrate one material point and return its stress and state."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement `_update_stress()` "
            "or override `update()`."
        )

    def update(
        self,
        mp_state: MaterialPointState,
        law_state: StateT,
        dt: float | Float[Array, ""],
    ) -> tuple[MaterialPointState, StateT]:
        """Apply a local constitutive update independently to each point."""
        new_stress_stack, new_law_state = jax.vmap(
            self._update_stress,
            in_axes=(0, 0, 0, 0, 0, None),
        )(
            mp_state.F_inc_stack,
            mp_state.stress_stack,
            mp_state.density_stack,
            mp_state.density_ref_stack,
            law_state,
            dt,
        )

        new_mp_state = eqx.tree_at(
            lambda state: state.stress_stack,
            mp_state,
            new_stress_stack,
        )

        return new_mp_state, new_law_state

    def get_dt_crit(
        self,
        mp_state: MaterialPointState,
        cell_size: float,
        alpha: float = 0.5,
    ) -> Float[Array, ""]:
        """Return the critical stable timestep for this constitutive law."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement `get_dt_crit()`."
        )
