"""Write run inputs, progress, and paths for an MCC triaxial benchmark."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from MccNumerical import TriaxialResult
from SimParams import SimParams

CSV_HEADER = (
    "axial_strain,radial_strain,axial_increment,radial_increment,"
    "pressure_Pa,q_Pa,volumetric_strain,specific_volume,pc_Pa,"
    "stress_xx_Pa,stress_yy_Pa,stress_zz_Pa,"
    "eps_e_xx,eps_e_yy,eps_e_zz,"
    "ad_dp_daxial_Pa,ad_dp_dradial_Pa,ad_dq_daxial_Pa,ad_dq_dradial_Pa"
)


class MccWriter:
    def __init__(self, params: SimParams, run_dir: Path):
        self.params = params
        self.run_dir = Path(run_dir)

    def write_config(self) -> None:
        data = {"params": asdict(self.params), "build": {"mode": self.params.mode}}
        (self.run_dir / "config.json").write_text(json.dumps(data, indent=2) + "\n")

    def write_manifest(self, *, status: str, stage: str) -> None:
        data = {
            "schema_version": 1,
            "status": status,
            "stage": stage,
            "last_step": self.params.num_steps if stage != "initial" else 0,
            "last_time": self.params.total_time if stage != "initial" else 0.0,
            "files": [f"benchmark_data/mcc_numerical_{self.params.mode}.csv"],
        }
        (self.run_dir / "manifest.json").write_text(json.dumps(data, indent=2) + "\n")

    def write(self, result: TriaxialResult) -> Path:
        axial_strain = np.asarray(result.axial_strain)
        radial_strain = np.asarray(result.radial_strain)
        J = np.asarray(
            result.mp_trajectory.volume_stack
            / result.mp_trajectory.volume_ref_stack
        )
        stress = np.asarray(result.mp_trajectory.stress_stack) / J[:, None, None]
        elastic_strain = np.asarray(result.law_trajectory.eps_e_stack)
        output = np.column_stack(
            (
                axial_strain,
                radial_strain,
                np.diff(axial_strain, prepend=axial_strain[0]),
                np.diff(radial_strain, prepend=radial_strain[0]),
                np.asarray(result.pressure),
                np.asarray(result.q),
                np.asarray(result.volumetric_strain),
                np.asarray(result.specific_volume),
                np.asarray(result.preconsolidation_pressure),
                stress[:, 0, 0],
                stress[:, 1, 1],
                stress[:, 2, 2],
                elastic_strain[:, 0, 0],
                elastic_strain[:, 1, 1],
                elastic_strain[:, 2, 2],
                np.asarray(result.stress_strain_tangent).reshape(-1, 4),
            )
        )
        data_dir = self.run_dir / "benchmark_data"
        data_dir.mkdir(parents=True, exist_ok=True)
        path = data_dir / f"mcc_numerical_{self.params.mode}.csv"
        np.savetxt(path, output, delimiter=",", header=CSV_HEADER, comments="")
        return path
