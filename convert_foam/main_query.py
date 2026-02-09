#!/usr/bin/env python3
from __future__ import annotations

from foam_hdf5 import ScenarioQueryService, QueryConfig

# -----------------------------
# User query annotation (given)
# -----------------------------
QUERY = {
    "scenario_id": "S0001",
    "inlet_wind_speed": 1.8,
    "fan_rpm": 900,
    "outside_temperature": 305.15,
    "outside_relative_humidity": 0.62,
    "greenhouse_geometry": "30x8x4 m",
    "solver": "buoyantPimpleFoam",
    "turbulence_model": "kOmegaSST",
    "mesh_cells": 1250000,
}


def main() -> None:
    config = QueryConfig(
        h5_path="/media/p1/OpenFoam/datasets/greenhouse_all.h5",
        tol=1e-6,
    )
    service = ScenarioQueryService(config)

    payloads = service.query(QUERY)

    if not payloads:
        print("[INFO] No scenario matched the given annotation.")
        return

    names = [p["scenario_name"] for p in payloads]
    print(f"[INFO] Matched scenario(s): {names}")

    for payload in payloads:
        print("\n" + "=" * 80)
        print(f"Scenario: {payload['scenario_name']}")
        print(f"Metadata keys: {list(payload['metadata'].keys())[:12]} ...")
        print("Mesh info:", payload["mesh_info"])
        print("Times count:", payload["times_count"])
        print("Times head:", payload["times_head"])
        print("Fields preview:", payload["fields_preview"])


if __name__ == "__main__":
    main()
