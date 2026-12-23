"""Structured JSONL telemetry logger and summary formatter."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import List

from src.safety.controller import ControlOutput
from src.sensors.fusion import FusedState


class TelemetryLogger:
    def __init__(self) -> None:
        self.records: List[dict] = []

    def log(self, fused: FusedState, out: ControlOutput, user_v: float) -> None:
        self.records.append({
            "ts_ms": fused.timestamp_ms,
            "state": out.state.value,
            "user_v": round(user_v, 3),
            "v_cmd": round(out.v_cmd, 3),
            "min_obs_m": round(fused.min_obstacle_m, 3),
            "dropoff": fused.dropoff_detected,
            "d_stop_m": round(out.stopping_distance_m, 3),
            "brake": out.brake_active,
            "fault": out.fault_reason,
        })

    def save_jsonl(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for r in self.records:
                f.write(json.dumps(r) + "\n")
