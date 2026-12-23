"""Measured braking tuning from floor test runs.

Computes conservative effective deceleration from measured stopping distances
at low speed (0.2-0.5 m/s) and updates SafetyConfig.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from src.safety.controller import SafetyConfig


@dataclass
class FloorBrakingSample:
    initial_v_mps: float
    measured_stop_dist_m: float
    measured_latency_s: float


def tune_safety_config(samples: List[FloorBrakingSample], margin_m: float = 0.15) -> SafetyConfig:
    """Compute conservative decel and latency from floor test samples."""
    if not samples:
        return SafetyConfig(margin_m=margin_m)

    max_latency = max(s.measured_latency_s for s in samples)
    decels = []
    for s in samples:
        braking_dist = max(0.02, s.measured_stop_dist_m - s.initial_v_mps * s.measured_latency_s)
        decels.append((s.initial_v_mps ** 2) / (2.0 * braking_dist))

    # Conservative: use 85% of minimum measured deceleration
    conservative_decel = max(0.5, min(decels) * 0.85)
    return SafetyConfig(
        latency_s=max_latency,
        decel_mps2=conservative_decel,
        margin_m=margin_m,
    )
