"""Physical inputs for the single-point Modified Cam Clay benchmark."""

from dataclasses import dataclass
from math import isfinite
from typing import Annotated

import tyro


@dataclass(frozen=True)
class ConstitutiveParams:
    # Modified Cam Clay
    grain_density: float = 2650.0
    poisson_ratio: float = 0.3
    M: Annotated[float, tyro.conf.arg(name="m")] = 0.9
    lam: float = 0.2
    kap: float = 0.05
    N: Annotated[float, tyro.conf.arg(name="n")] = 2.0
    p_ref_model: float = 1000.0

    def __post_init__(self) -> None:
        for name in ("grain_density", "M", "lam", "kap", "N", "p_ref_model"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not isfinite(self.poisson_ratio) or not 0 <= self.poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must lie in [0, 0.5)")
        if self.lam <= self.kap:
            raise ValueError("lam must exceed kap")
