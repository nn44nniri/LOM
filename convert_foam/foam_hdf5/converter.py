from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np

from .discovery import ScenarioDiscovery
from .ingestor import ScenarioIngestor
from .utils import progress_bar


@dataclass
class ConverterConfig:
    root_dir: str
    out_h5: str
    include_boundary: bool = True
    recursive: bool = False


class OpenFoamBatchConverter:
    """Main orchestration class."""

    def __init__(self, config: ConverterConfig):
        self.config = config
        self.discovery = ScenarioDiscovery()
        self.ingestor = ScenarioIngestor(include_boundary=config.include_boundary)

    @staticmethod
    def _write_state_index(h5: h5py.File, rows: List[Dict[str, str]]) -> None:
        g = h5.require_group("state_index")
        for k in list(g.keys()):
            del g[k]

        cols = [
            "scenario_name",
            "scenario_id",
            "inlet_wind_speed",
            "fan_rpm",
            "outside_temperature",
            "outside_relative_humidity",
            "greenhouse_geometry",
            "solver",
            "turbulence_model",
            "scenario_path",
        ]

        data = [[r.get(c, "") for c in cols] for r in rows]
        dt = h5py.string_dtype("utf-8")
        g.create_dataset("columns", data=np.asarray(cols, dtype=dt))
        g.create_dataset("data", data=np.asarray(data, dtype=dt))
        g.attrs["description"] = "One row per scenario with annotation metadata."

    @staticmethod
    def _write_global_catalog(h5: h5py.File, scenario_names: List[str]) -> None:
        g = h5.require_group("global_catalog")
        for k in list(g.keys()):
            del g[k]
        dt = h5py.string_dtype("utf-8")
        g.create_dataset("scenarios", data=np.asarray(sorted(scenario_names), dtype=dt))

    def run(self) -> None:
        root = Path(self.config.root_dir).resolve()
        if not root.exists():
            raise FileNotFoundError(f"Root path not found: {root}")

        scenarios = self.discovery.discover(root, recursive=self.config.recursive)
        if not scenarios:
            raise RuntimeError(
                f"No valid scenario folders found in {root}\n"
                f"Expected each scenario to contain metadata.json and VTK/."
            )

        rows: List[Dict[str, str]] = []
        done_names: List[str] = []

        with h5py.File(self.config.out_h5, "a") as h5:
            h5.attrs["schema_version"] = "foamToVTK_hdf5_v2_batch"
            h5.attrs["generator"] = "OpenFoamBatchConverter"
            h5.attrs["root_dir"] = str(root)

            total = len(scenarios)
            print(f"[INFO] Found {total} scenario(s). Starting conversion...")

            for idx, sdir in enumerate(scenarios, start=1):
                progress_bar(idx - 1, total, prefix="Scenarios ")

                def scenario_progress(msg: str) -> None:
                    print(f"\rScenarios [{idx}/{total}] {sdir.name} | {msg}", end="", flush=True)

                try:
                    row = self.ingestor.ingest(h5, sdir, progress_cb=scenario_progress)
                    rows.append(row)
                    done_names.append(sdir.name)
                    print(f"\r[OK] Ingested: {sdir.name}{' ' * 40}")
                except Exception as e:
                    print(f"\r[ERROR] {sdir.name}: {e}{' ' * 20}")

                progress_bar(idx, total, prefix="Scenarios ")

            print("[INFO] Writing indexes...")
            self._write_state_index(h5, rows)
            self._write_global_catalog(h5, done_names)

        print(f"\n[DONE] HDF5 written to: {self.config.out_h5}")
        print(f"[DONE] Scenarios ingested: {len(done_names)} / {len(scenarios)}")
