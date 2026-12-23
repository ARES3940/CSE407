"""Intel RAPL energy meter with graceful LXC CPU-time fallback."""
from __future__ import annotations

import os
import resource
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psutil

from dark_data_lab.config import EnergyConfig


@dataclass
class EnergyReading:
    phase_name: str
    measurement_mode: str
    wall_time_s: float
    cpu_time_s: float
    energy_joules: float
    peak_rss_mb: float

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def read_rapl_energy_uj(rapl_path: Path) -> int | None:
    """Read Intel RAPL microjoules counter if present and readable."""
    try:
        if not rapl_path.is_file() or not os.access(rapl_path, os.R_OK):
            return None
        return int(rapl_path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def read_rapl_max_range_uj(max_range_path: Path) -> int:
    try:
        return int(max_range_path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return 2**32


def rapl_delta_joules(start_uj: int, end_uj: int, max_range_uj: int) -> float:
    """Compute energy delta in Joules, handling counter wrap-around."""
    if end_uj >= start_uj:
        delta_uj = end_uj - start_uj
    else:
        delta_uj = (max_range_uj - start_uj) + end_uj
    return float(delta_uj) * 1e-6


class EnergyMeter:
    """Context manager measuring wall time, CPU time, peak RSS, and energy (Joules)."""

    def __init__(
        self,
        energy_cfg: EnergyConfig,
        *,
        phase_name: str = "unnamed",
        external_energy_joules: float | None = None,
        external_mode: str | None = None,
    ) -> None:
        self.cfg = energy_cfg
        self.phase_name = phase_name
        self._external_joules = external_energy_joules
        self._external_mode = external_mode
        self._proc = psutil.Process()
        self._wall_start = 0.0
        self._cpu_start = 0.0
        self._rapl_start: int | None = None
        self._max_range_uj = 2**32
        self.reading: EnergyReading | None = None

    def __enter__(self) -> "EnergyMeter":
        self._wall_start = time.perf_counter()
        ct = self._proc.cpu_times()
        self._cpu_start = float(ct.user + ct.system)
        self._rapl_start = read_rapl_energy_uj(self.cfg.rapl_path)
        if self._rapl_start is not None:
            self._max_range_uj = read_rapl_max_range_uj(self.cfg.rapl_max_range_path)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        wall_s = max(0.0, time.perf_counter() - self._wall_start)
        ct = self._proc.cpu_times()
        cpu_s = max(0.0, float(ct.user + ct.system) - self._cpu_start)

        if self._external_joules is not None:
            joules = max(0.0, float(self._external_joules))
            mode = self._external_mode or "intel_rapl_host_bracket"
        elif self._rapl_start is not None:
            rapl_end = read_rapl_energy_uj(self.cfg.rapl_path)
            if rapl_end is not None:
                joules = rapl_delta_joules(self._rapl_start, rapl_end, self._max_range_uj)
                mode = "intel_rapl"
            else:
                joules = cpu_s * self.cfg.cpu_tdp_watts_per_core
                mode = "cpu_tdp_fallback"
        else:
            joules = cpu_s * self.cfg.cpu_tdp_watts_per_core
            mode = "cpu_tdp_fallback"

        # Linux ru_maxrss is in KiB.
        try:
            peak_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
        except Exception:
            peak_rss_mb = float(self._proc.memory_info().rss) / (1024.0 * 1024.0)

        self.reading = EnergyReading(
            phase_name=self.phase_name,
            measurement_mode=mode,
            wall_time_s=wall_s,
            cpu_time_s=cpu_s,
            energy_joules=joules,
            peak_rss_mb=peak_rss_mb,
        )
