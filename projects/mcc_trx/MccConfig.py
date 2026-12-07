"""Shared settings for the Modified Cam Clay triaxial benchmark."""

import json
import os
from pathlib import Path

BASE_PATH = Path(__file__).resolve().parent
_config_path = os.environ.get("MCC_TRX_CONFIG")
_saved = json.loads(Path(_config_path).read_text()) if _config_path else {}
_params = _saved.get("params", {})
_material = _params.get("material", {})
DATA_PATH = Path(os.environ.get("MCC_TRX_DATA", BASE_PATH / "benchmark_data"))
FIGURE_PATH = Path(os.environ.get("MCC_TRX_FIGURES", BASE_PATH / "figures"))

# Loading and initial state (SI units).
CONFINE = _params.get("confine", 10_000.0)  # Pa
AXIAL_RATE = _params.get("axial_rate", 0.02)  # s^-1, compression positive
NUM_STEPS = _params.get("num_steps", 10_000)
DT = _params.get("dt", 0.01)  # s
OCR = _params.get("ocr", 1.0)
SENSITIVITY_AXIAL_STRAINS = tuple(_params.get("sensitivity_axial_strains", (0.01, 0.05, 0.10, 0.20)))
SENSITIVITY_PROBE_SCALE = _params.get("sensitivity_probe_scale", 1.0e-3)

# Modified Cam Clay parameters.
NU = _material.get("poisson_ratio", 0.3)
M = _material.get("M", 0.9)
LAM = _material.get("lam", 0.2)
KAP = _material.get("kap", 0.05)
N = _material.get("N", 2.0)
P_REF = _material.get("p_ref_model", 1_000.0)  # Pa
p_ref_model = P_REF  # ModifiedCamClay's p_ref_model constructor kwarg
RHO_P = _material.get("grain_density", 2_650.0)  # kg/m^3


def axial_strain_samples():
    """Return the initial state followed by every applied strain increment."""
    import numpy as np

    increment = AXIAL_RATE * DT
    return np.arange(NUM_STEPS + 1, dtype=float) * increment
