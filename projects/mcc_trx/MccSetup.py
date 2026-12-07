"""Construct the MCC law and one triaxial element-test state."""

from dataclasses import dataclass
from typing import Literal

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import hydraxmpm as hdx

from SimParams import SimParams


@dataclass(frozen=True)
class BuiltSimulation:
    law: hdx.ModifiedCamClay
    test: hdx.TriaxialTest
    mp_state: hdx.MaterialPointState
    law_state: object


class MccSetup:
    def __init__(self, params: SimParams, mode: Literal["drained", "undrained"]):
        self.params = params
        self.mode = mode

    def build(self) -> BuiltSimulation:
        params = self.params
        material = params.material
        law = hdx.ModifiedCamClay(
            params=hdx.ModifiedCamClayParams(
                poisson_ratio=material.poisson_ratio,
                M=material.M,
                lam=material.lam,
                kap=material.kap,
                N=material.N,
                p_ref_model=material.p_ref_model,
                grain_density=material.grain_density,
            )
        )
        law_state, stress_0, density_0 = law.create_state_from_ocr(
            p_stack=jnp.asarray([params.confine]), ocr_stack=params.ocr
        )
        volume_0 = jnp.ones_like(density_0)
        mp_state = hdx.MaterialPointState.create(
            stress_stack=stress_0,
            volume_stack=volume_0,
            volume_ref_stack=volume_0,
            mass_stack=density_0 * volume_0,
            store_F=True,
        )
        test = hdx.TriaxialTest(
            solver=hdx.ElementTestDriver(law),
            confine=params.confine,
            is_undrained=self.mode == "undrained",
            axial_rate=params.axial_rate,
            num_steps=params.num_steps,
            dt=params.dt,
            stress_control_measure="cauchy",
        )
        return BuiltSimulation(law, test, mp_state, law_state)
