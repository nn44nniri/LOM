#!/usr/bin/env python3
from __future__ import annotations

import argparse
import h5py

from foam_hdf5 import (
    ScenarioQueryService,
    QueryConfig,
    ScenarioViewerService,
    ViewerConfig,
)

# User query annotation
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


def parse_args():
    p = argparse.ArgumentParser(description="View HDF5 VTK time-series as scrollable 3D graph.")
    p.add_argument("--path", required=True, help="Path to HDF5 file")
    p.add_argument("--field", required=True, help="Field name, e.g. T, p, U")
    p.add_argument("--scope", choices=["auto", "point", "cell"], default="auto")
    p.add_argument("--vector-mode", choices=["magnitude", "x", "y", "z"], default="magnitude")
    p.add_argument("--output", default="vtk_timeseries_3d_scroll.html")
    p.add_argument("--max-points", type=int, default=120000)
    p.add_argument(
        "--resolution-scale",
        type=float,
        default=1.0,
        help="Display sampling ratio in (0,1]. Example: 0.5 means 50%% of available points per frame."
    )
    return p.parse_args()


def main():
    args = parse_args()

    if not (0.0 < args.resolution_scale <= 1.0):
        raise ValueError("--resolution-scale must be in (0, 1]. Example: 0.5")

    query_service = ScenarioQueryService(QueryConfig(h5_path=args.path, tol=1e-6))
    viewer_service = ScenarioViewerService(
        ViewerConfig(max_points=args.max_points, resolution_scale=args.resolution_scale)
    )

    # Reuse external query library (no duplicated matching code)
    payloads = query_service.query(QUERY)
    if not payloads:
        print("[INFO] No scenario matched the given annotation.")
        return

    scenario_name = payloads[0]["scenario_name"]
    print(f"[INFO] Matched scenario: {scenario_name}")

    with h5py.File(args.path, "r") as h5:
        fig = viewer_service.build_figure(
            h5=h5,
            scenario_name=scenario_name,
            field=args.field,
            scope=args.scope,
            vector_mode=args.vector_mode,
        )

    fig.write_html(args.output, include_plotlyjs="cdn", auto_open=True)
    print(f"[DONE] Interactive 3D time graph saved to: {args.output}")


if __name__ == "__main__":
    main()


'''
python viewer_main.py \
  --path /media/p1/OpenFoam/datasets/greenhouse_all.h5 \
  --field T \
  --scope auto \
  --resolution-scale 0.5

  
python viewer_main.py \
  --path /media/p1/OpenFoam/datasets/greenhouse_all.h5 \
  --field U \
  --vector-mode magnitude \
  --resolution-scale 0.25

'''