from __future__ import annotations
import json
import re
from typing import Dict, Any, Tuple

import h5py
import numpy as np
import pyvista as pv


def progress_bar(current: int, total: int, prefix: str = "", width: int = 30) -> None:
    """Simple console progress bar with percentage."""
    total = max(total, 1)
    current = min(max(current, 0), total)
    frac = current / total
    filled = int(width * frac)
    bar = "#" * filled + "-" * (width - filled)
    print(f"\r{prefix}[{bar}] {current}/{total} ({frac*100:5.1f}%)", end="", flush=True)
    if current >= total:
        print()


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-\.]", "_", str(name))


def create_or_replace_dataset(parent: h5py.Group, name: str, arr: np.ndarray) -> None:
    name = safe_name(name)
    if name in parent:
        del parent[name]

    arr = np.asarray(arr)

    if arr.ndim == 1:
        chunks = (min(arr.shape[0], 100_000),)
    elif arr.ndim == 2:
        chunks = (min(arr.shape[0], 50_000), arr.shape[1])
    else:
        chunks = True

    parent.create_dataset(
        name=name,
        data=arr,
        compression="gzip",
        shuffle=True,
        chunks=chunks,
    )


def json_to_attrs(h5obj: h5py.Group, meta: Dict[str, Any]) -> None:
    for k, v in meta.items():
        key = safe_name(k)
        if isinstance(v, (dict, list)):
            h5obj.attrs[key] = json.dumps(v, ensure_ascii=False)
        elif v is None:
            h5obj.attrs[key] = "null"
        else:
            h5obj.attrs[key] = v


def extract_time_from_dirname(dirname: str, scenario_name: str) -> float:
    prefix = scenario_name + "_"
    if not dirname.startswith(prefix):
        raise ValueError(f"Folder '{dirname}' does not match prefix '{prefix}'")
    return float(dirname[len(prefix):])


def read_mesh_fields(mesh: pv.DataSet) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    point_fields = {k: np.asarray(mesh.point_data[k]) for k in mesh.point_data.keys()}
    cell_fields = {k: np.asarray(mesh.cell_data[k]) for k in mesh.cell_data.keys()}
    return point_fields, cell_fields
