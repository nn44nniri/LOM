from __future__ import annotations
from pathlib import Path
from typing import List


class ScenarioDiscovery:
    """Find scenario folders that contain metadata.json and VTK/."""

    @staticmethod
    def is_valid_scenario_dir(path: Path) -> bool:
        return (
            path.is_dir()
            and (path / "VTK").is_dir()
            and (path / "metadata.json").is_file()
        )

    @staticmethod
    def discover(root_dir: Path, recursive: bool = False) -> List[Path]:
        if recursive:
            candidates = [p for p in root_dir.rglob("*") if p.is_dir()]
        else:
            candidates = [p for p in root_dir.iterdir() if p.is_dir()]

        scenarios = [p for p in candidates if ScenarioDiscovery.is_valid_scenario_dir(p)]
        scenarios = sorted(set(scenarios), key=lambda p: (len(p.parts), str(p)))
        return scenarios
