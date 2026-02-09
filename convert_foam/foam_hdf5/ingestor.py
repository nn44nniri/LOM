from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable

import h5py
import numpy as np
import pyvista as pv

from .utils import (
    safe_name,
    json_to_attrs,
    create_or_replace_dataset,
    extract_time_from_dirname,
    read_mesh_fields,
)


class ScenarioIngestor:
    """Ingest one scenario folder into HDF5."""

    REQUIRED_META_DEFAULTS = {
        "scenario_id": "",
        "inlet_wind_speed": "",
        "fan_rpm": "",
        "outside_temperature": "",
        "outside_relative_humidity": "",
        "greenhouse_geometry": "",
        "solver": "",
        "turbulence_model": "",
    }

    def __init__(self, include_boundary: bool = True):
        self.include_boundary = include_boundary

    def ingest(
        self,
        h5: h5py.File,
        scenario_path: Path,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, str]:
        scenario_name = scenario_path.name
        vtk_root = scenario_path / "VTK"
        meta_path = scenario_path / "metadata.json"

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        # Fill defaults
        for k, default_val in self.REQUIRED_META_DEFAULTS.items():
            if k == "scenario_id":
                meta.setdefault(k, scenario_name)
            else:
                meta.setdefault(k, default_val)

        # Find time folders
        time_dirs = [
            p for p in vtk_root.iterdir()
            if p.is_dir() and p.name.startswith(scenario_name + "_")
        ]
        if not time_dirs:
            raise RuntimeError(f"No time folders found in: {vtk_root}")

        time_dirs = sorted(time_dirs, key=lambda d: extract_time_from_dirname(d.name, scenario_name))

        g_sc = h5.require_group(f"scenarios/{safe_name(scenario_name)}")
        json_to_attrs(g_sc, meta)

        g_state = g_sc.require_group("state")
        json_to_attrs(g_state, {
            "scenario_id": meta.get("scenario_id"),
            "inlet_wind_speed": meta.get("inlet_wind_speed"),
            "fan_rpm": meta.get("fan_rpm"),
            "outside_temperature": meta.get("outside_temperature"),
            "outside_relative_humidity": meta.get("outside_relative_humidity"),
            "greenhouse_geometry": meta.get("greenhouse_geometry"),
            "solver": meta.get("solver"),
            "turbulence_model": meta.get("turbulence_model"),
        })

        g_mesh = g_sc.require_group("mesh")
        g_time = g_sc.require_group("time")

        all_times: List[float] = []
        boundary_parts_seen = set()
        mesh_written = False

        total_times = len(time_dirs)
        for i, td in enumerate(time_dirs, start=1):
            if progress_cb:
                progress_cb(f"  time-step {i}/{total_times}: {td.name}")

            t = extract_time_from_dirname(td.name, scenario_name)
            all_times.append(t)

            internal_vtu = td / "internal.vtu"
            if not internal_vtu.exists():
                print(f"[WARN] {scenario_name}: missing {internal_vtu}, skipping this time")
                continue

            internal_mesh = pv.read(str(internal_vtu))
            pfields, cfields = read_mesh_fields(internal_mesh)

            tgrp = g_time.require_group(f"t_{t:012.5f}")
            tgrp.attrs["time_value"] = t
            tgrp.attrs["source_dir"] = str(td)
            tgrp.attrs["internal_vtu"] = str(internal_vtu)
            tgrp.attrs["n_points"] = int(internal_mesh.n_points)
            tgrp.attrs["n_cells"] = int(internal_mesh.n_cells)

            # Write mesh once
            if not mesh_written:
                create_or_replace_dataset(g_mesh, "points", np.asarray(internal_mesh.points, dtype=np.float32))
                if hasattr(internal_mesh, "cells") and internal_mesh.cells is not None:
                    create_or_replace_dataset(g_mesh, "cells", np.asarray(internal_mesh.cells))
                if hasattr(internal_mesh, "celltypes") and internal_mesh.celltypes is not None:
                    create_or_replace_dataset(g_mesh, "celltypes", np.asarray(internal_mesh.celltypes))
                mesh_written = True

            gp = tgrp.require_group("internal/point_fields")
            gc = tgrp.require_group("internal/cell_fields")

            for k in list(gp.keys()):
                del gp[k]
            for k in list(gc.keys()):
                del gc[k]

            for fname, arr in pfields.items():
                arr = arr.astype(np.float32, copy=False) if np.issubdtype(arr.dtype, np.number) else arr
                create_or_replace_dataset(gp, fname, arr)

            for fname, arr in cfields.items():
                arr = arr.astype(np.float32, copy=False) if np.issubdtype(arr.dtype, np.number) else arr
                create_or_replace_dataset(gc, fname, arr)

            # Optional boundary
            if self.include_boundary:
                bdir = td / "boundary"
                if bdir.exists():
                    gb = tgrp.require_group("boundary")
                    vtp_files = sorted(bdir.glob("*.vtp"))
                    for j, vtp in enumerate(vtp_files, start=1):
                        if progress_cb and len(vtp_files) > 0:
                            progress_cb(f"    boundary {j}/{len(vtp_files)}: {vtp.name}")

                        patch = safe_name(vtp.stem)
                        boundary_parts_seen.add(patch)

                        pmesh = pv.read(str(vtp))
                        ppfields, pcfields = read_mesh_fields(pmesh)

                        pg = gb.require_group(patch)
                        pg.attrs["source_vtp"] = str(vtp)
                        pg.attrs["n_points"] = int(pmesh.n_points)
                        pg.attrs["n_cells"] = int(pmesh.n_cells)

                        create_or_replace_dataset(pg, "points", np.asarray(pmesh.points, dtype=np.float32))
                        if hasattr(pmesh, "faces") and pmesh.faces is not None:
                            create_or_replace_dataset(pg, "faces", np.asarray(pmesh.faces))

                        ppg = pg.require_group("point_fields")
                        pcg = pg.require_group("cell_fields")
                        for k in list(ppg.keys()):
                            del ppg[k]
                        for k in list(pcg.keys()):
                            del pcg[k]

                        for fname, arr in ppfields.items():
                            arr = arr.astype(np.float32, copy=False) if np.issubdtype(arr.dtype, np.number) else arr
                            create_or_replace_dataset(ppg, fname, arr)

                        for fname, arr in pcfields.items():
                            arr = arr.astype(np.float32, copy=False) if np.issubdtype(arr.dtype, np.number) else arr
                            create_or_replace_dataset(pcg, fname, arr)

        # Scenario catalog
        g_cat = g_sc.require_group("catalog")
        if "times" in g_cat:
            del g_cat["times"]
        g_cat.create_dataset("times", data=np.asarray(sorted(all_times), dtype=np.float64))
        dt = h5py.string_dtype("utf-8")
        if "boundary_parts" in g_cat:
            del g_cat["boundary_parts"]
        g_cat.create_dataset("boundary_parts", data=np.asarray(sorted(boundary_parts_seen), dtype=dt))

        # State index row
        row = {
            "scenario_name": scenario_name,
            "scenario_id": str(meta.get("scenario_id", "")),
            "inlet_wind_speed": str(meta.get("inlet_wind_speed", "")),
            "fan_rpm": str(meta.get("fan_rpm", "")),
            "outside_temperature": str(meta.get("outside_temperature", "")),
            "outside_relative_humidity": str(meta.get("outside_relative_humidity", "")),
            "greenhouse_geometry": str(meta.get("greenhouse_geometry", "")),
            "solver": str(meta.get("solver", "")),
            "turbulence_model": str(meta.get("turbulence_model", "")),
            "scenario_path": str(scenario_path),
        }
        return row
