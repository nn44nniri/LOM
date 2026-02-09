from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, List

import h5py
import numpy as np

from .query_utils import decode_value, match_value


@dataclass
class QueryConfig:
    h5_path: str
    tol: float = 1e-6


class ScenarioQueryService:
    """
    Query matched scenarios from HDF5 and read payload summaries.
    """

    def __init__(self, config: QueryConfig):
        self.config = config

    def find_scenarios_by_annotation(self, h5: h5py.File, query: Dict[str, Any]) -> List[str]:
        """
        Returns scenario_name list matching query fields available in /state_index.
        mesh_cells is handled later from scenario attrs.
        """
        if "state_index" not in h5:
            raise KeyError("Missing /state_index in HDF5.")

        cols = [decode_value(c) for c in h5["state_index"]["columns"][()]]
        data = h5["state_index"]["data"][()]
        data = [[decode_value(v) for v in row] for row in data]

        col_idx = {c: i for i, c in enumerate(cols)}
        if "scenario_name" not in col_idx:
            raise KeyError("state_index must contain 'scenario_name' column.")

        keys_in_index = [k for k in query.keys() if k in col_idx and k != "mesh_cells"]

        matched = []
        for row in data:
            ok = True
            for k in keys_in_index:
                hv = row[col_idx[k]]
                qv = query[k]
                if not match_value(hv, qv, tol=self.config.tol):
                    ok = False
                    break
            if ok:
                matched.append(row[col_idx["scenario_name"]])

        return matched

    def filter_by_mesh_cells_attr(self, h5: h5py.File, scenario_names: List[str], mesh_cells: Any) -> List[str]:
        """
        mesh_cells is not in state_index, so filter using scenario attrs.
        """
        out = []
        for sname in scenario_names:
            gpath = f"scenarios/{sname}"
            if gpath not in h5:
                continue
            g = h5[gpath]
            if "mesh_cells" not in g.attrs:
                continue
            hv = decode_value(g.attrs["mesh_cells"])
            if match_value(str(hv), mesh_cells, tol=self.config.tol):
                out.append(sname)
        return out

    def read_scenario_payload(self, h5: h5py.File, scenario_name: str) -> Dict[str, Any]:
        """
        Read useful payload from matched scenario.
        """
        g = h5[f"scenarios/{scenario_name}"]

        # scenario attrs
        meta = {k: decode_value(v) for k, v in g.attrs.items()}

        # mesh info
        mesh = g["mesh"]
        mesh_info = {
            "points_shape": tuple(mesh["points"].shape) if "points" in mesh else None,
            "cells_shape": tuple(mesh["cells"].shape) if "cells" in mesh else None,
            "celltypes_shape": tuple(mesh["celltypes"].shape) if "celltypes" in mesh else None,
        }

        # times
        times_ds = g["catalog"]["times"][()] if "catalog" in g and "times" in g["catalog"] else np.array([])
        times = times_ds.tolist()

        # field names from first time step
        time_group = g["time"]
        time_keys = sorted(list(time_group.keys()))
        sample = {}
        if time_keys:
            t0 = time_keys[0]
            tgrp = time_group[t0]

            pfields, cfields = [], []
            if "internal" in tgrp:
                if "point_fields" in tgrp["internal"]:
                    pfields = list(tgrp["internal"]["point_fields"].keys())
                if "cell_fields" in tgrp["internal"]:
                    cfields = list(tgrp["internal"]["cell_fields"].keys())

            sample = {
                "sample_time_group": t0,
                "point_fields": pfields,
                "cell_fields": cfields,
            }

            sample_data = {}
            if pfields:
                arr = tgrp["internal"]["point_fields"][pfields[0]][:]
                sample_data[f"point_fields/{pfields[0]}"] = {
                    "shape": tuple(arr.shape),
                    "dtype": str(arr.dtype),
                    "min": float(np.nanmin(arr)) if np.issubdtype(arr.dtype, np.number) else None,
                    "max": float(np.nanmax(arr)) if np.issubdtype(arr.dtype, np.number) else None,
                }
            if cfields:
                arr = tgrp["internal"]["cell_fields"][cfields[0]][:]
                sample_data[f"cell_fields/{cfields[0]}"] = {
                    "shape": tuple(arr.shape),
                    "dtype": str(arr.dtype),
                    "min": float(np.nanmin(arr)) if np.issubdtype(arr.dtype, np.number) else None,
                    "max": float(np.nanmax(arr)) if np.issubdtype(arr.dtype, np.number) else None,
                }
            sample["sample_dataset_info"] = sample_data

        return {
            "scenario_name": scenario_name,
            "metadata": meta,
            "mesh_info": mesh_info,
            "times_count": len(times),
            "times_head": times[:10],
            "fields_preview": sample,
        }

    def query(self, annotation_query: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Main public method: match + optional mesh_cells filter + payload read.
        """
        with h5py.File(self.config.h5_path, "r") as h5:
            candidates = self.find_scenarios_by_annotation(h5, annotation_query)

            if "mesh_cells" in annotation_query:
                candidates = self.filter_by_mesh_cells_attr(h5, candidates, annotation_query["mesh_cells"])

            if not candidates:
                return []

            return [self.read_scenario_payload(h5, s) for s in candidates]
