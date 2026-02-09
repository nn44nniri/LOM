from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import h5py
import numpy as np
import plotly.graph_objects as go


@dataclass
class ViewerConfig:
    max_points: int = 120_000
    resolution_scale: float = 1.0  # (0, 1]


class ScenarioViewerService:
    def __init__(self, config: ViewerConfig):
        if not (0.0 < config.resolution_scale <= 1.0):
            raise ValueError("resolution_scale must be in (0, 1]. Example: 0.5")
        self.config = config

    @staticmethod
    def _sorted_time_keys(g_time: h5py.Group) -> List[str]:
        keys = list(g_time.keys())
        return sorted(keys, key=lambda k: float(g_time[k].attrs.get("time_value", np.inf)))

    @staticmethod
    def _sample_idx(n: int, target_points: int) -> np.ndarray:
        if n <= target_points:
            return np.arange(n, dtype=np.int64)
        return np.linspace(0, n - 1, target_points, dtype=np.int64)

    @staticmethod
    def _get_fields(tgrp: h5py.Group) -> Tuple[List[str], List[str]]:
        pfields, cfields = [], []
        if "internal" in tgrp:
            if "point_fields" in tgrp["internal"]:
                pfields = list(tgrp["internal"]["point_fields"].keys())
            if "cell_fields" in tgrp["internal"]:
                cfields = list(tgrp["internal"]["cell_fields"].keys())
        return pfields, cfields

    @classmethod
    def _resolve_scope_and_field(cls, tgrp: h5py.Group, field: str, scope: str) -> Tuple[str, str]:
        pfields, cfields = cls._get_fields(tgrp)

        if scope == "point":
            if field not in pfields:
                raise KeyError(f"Field '{field}' not found in point_fields. Available: {pfields}")
            return "point", field

        if scope == "cell":
            if field not in cfields:
                raise KeyError(f"Field '{field}' not found in cell_fields. Available: {cfields}")
            return "cell", field

        # auto
        if field in pfields:
            return "point", field
        if field in cfields:
            return "cell", field

        raise KeyError(f"Field '{field}' not found. point_fields={pfields}, cell_fields={cfields}")

    @staticmethod
    def _to_scalar(arr: np.ndarray, vector_mode: str = "magnitude") -> np.ndarray:
        arr = np.asarray(arr)

        if arr.ndim == 1:
            return arr.astype(np.float64, copy=False)

        if arr.ndim == 2:
            if arr.shape[1] == 1:
                return arr[:, 0].astype(np.float64, copy=False)

            if vector_mode == "magnitude":
                return np.linalg.norm(arr, axis=1).astype(np.float64, copy=False)

            comp_map = {"x": 0, "y": 1, "z": 2}
            if vector_mode not in comp_map:
                raise ValueError(f"Invalid vector_mode={vector_mode}")

            idx = comp_map[vector_mode]
            if idx >= arr.shape[1]:
                raise ValueError(
                    f"vector_mode='{vector_mode}' requested but field has only {arr.shape[1]} component(s)"
                )
            return arr[:, idx].astype(np.float64, copy=False)

        raise ValueError(f"Unsupported field shape for scalar conversion: {arr.shape}")

    def build_figure(
        self,
        h5: h5py.File,
        scenario_name: str,
        field: str,
        scope: str = "auto",
        vector_mode: str = "magnitude",
    ) -> go.Figure:
        g = h5[f"scenarios/{scenario_name}"]
        points = g["mesh"]["points"][:]  # (N, 3)
        g_time = g["time"]
        tkeys = self._sorted_time_keys(g_time)

        if not tkeys:
            raise RuntimeError(f"No time groups found for scenario: {scenario_name}")

        resolved_scope, field_name = self._resolve_scope_and_field(g_time[tkeys[0]], field, scope)

        frames = []
        global_min, global_max = np.inf, -np.inf

        # Pre-pass for stable colorbar
        for tk in tkeys:
            tgrp = g_time[tk]
            raw = (
                tgrp["internal"]["point_fields"][field_name][:]
                if resolved_scope == "point"
                else tgrp["internal"]["cell_fields"][field_name][:]
            )
            vals = self._to_scalar(raw, vector_mode=vector_mode)
            if vals.size == 0:
                continue
            global_min = min(global_min, float(np.nanmin(vals)))
            global_max = max(global_max, float(np.nanmax(vals)))

        if not np.isfinite(global_min) or not np.isfinite(global_max):
            global_min, global_max = 0.0, 1.0

        for i, tk in enumerate(tkeys):
            tgrp = g_time[tk]
            tval = float(tgrp.attrs.get("time_value", i))

            raw = (
                tgrp["internal"]["point_fields"][field_name][:]
                if resolved_scope == "point"
                else tgrp["internal"]["cell_fields"][field_name][:]
            )

            vals = self._to_scalar(raw, vector_mode=vector_mode)
            n = min(points.shape[0], vals.shape[0])
            xyz = points[:n, :]
            vv = vals[:n]

            target_points = int(n * self.config.resolution_scale)
            target_points = max(1, target_points)
            target_points = min(target_points, self.config.max_points)

            idx = self._sample_idx(n, target_points)
            x, y, z, c = xyz[idx, 0], xyz[idx, 1], xyz[idx, 2], vv[idx]

            frame = go.Frame(
                name=f"{tval}",
                data=[
                    go.Scatter3d(
                        x=x, y=y, z=z,
                        mode="markers",
                        marker=dict(
                            size=2,
                            color=c,
                            colorbar=dict(title=f"{field_name} ({vector_mode})"),
                            cmin=global_min,
                            cmax=global_max,
                            showscale=True,
                        ),
                        text=[f"time={tval:.5f}<br>{field_name}={float(v):.6g}" for v in c],
                        hovertemplate="%{text}<extra></extra>",
                    )
                ],
            )
            frames.append(frame)

        if not frames:
            raise RuntimeError("No frames were generated. Check field and data availability.")

        steps = [
            dict(
                method="animate",
                label=f"{float(fr.name):.3f}",
                args=[[fr.name], {
                    "mode": "immediate",
                    "frame": {"duration": 0, "redraw": True},
                    "transition": {"duration": 0},
                }],
            )
            for fr in frames
        ]

        fig = go.Figure(
            data=frames[0].data,
            frames=frames,
            layout=go.Layout(
                title=(
                    f"3D Time-Series | Scenario={scenario_name} | Field={field_name} | "
                    f"scope={resolved_scope} | vector_mode={vector_mode} | "
                    f"resolution_scale={self.config.resolution_scale}"
                ),
                scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z", aspectmode="data"),
                updatemenus=[dict(
                    type="buttons",
                    showactive=False,
                    x=0.01, y=1.08,
                    direction="left",
                    buttons=[
                        dict(
                            label="▶ Play",
                            method="animate",
                            args=[None, {
                                "frame": {"duration": 250, "redraw": True},
                                "transition": {"duration": 0},
                                "fromcurrent": True,
                            }],
                        ),
                        dict(
                            label="⏸ Pause",
                            method="animate",
                            args=[[None], {
                                "frame": {"duration": 0, "redraw": False},
                                "transition": {"duration": 0},
                                "mode": "immediate",
                            }],
                        ),
                    ],
                )],
                sliders=[dict(
                    active=0,
                    currentvalue={"prefix": "Time: "},
                    pad={"t": 40},
                    steps=steps,
                )],
                margin=dict(l=0, r=0, b=0, t=70),
            ),
        )
        return fig
