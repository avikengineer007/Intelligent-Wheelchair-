"""HIL bench test runner for wheels-off-the-ground verification.

Physical ESP32-S3 hardware execution is UNVERIFIED until run on bench.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from src.safety.controller import AssistiveBrakingController, SafetyState
from src.sensors.fusion import FusedState


@dataclass
class HILCheckResult:
    name: str
    passed: bool
    detail: str


def run_hil_bench_sequence(ctrl: AssistiveBrakingController) -> List[HILCheckResult]:
    results: List[HILCheckResult] = []

    # 1. Boot state: motors disabled (v_cmd == 0 when user_v == 0)
    clear_fused = FusedState(0, 3.0, False, 0.0, 0.0, 12.0, True)
    out_boot = ctrl.step(clear_fused, user_v=0.0, user_omega=0.0)
    results.append(HILCheckResult("boot_motors_disabled", out_boot.v_cmd == 0.0, f"v_cmd={out_boot.v_cmd}"))

    # 2. Obstacle at 0.20 m -> STOP + brake_active
    obs_fused = FusedState(20, 0.20, False, 0.4, 0.0, 12.0, True)
    out_obs = ctrl.step(obs_fused, user_v=0.4, user_omega=0.0)
    results.append(HILCheckResult(
        "obstacle_braking",
        out_obs.state == SafetyState.STOP and out_obs.brake_active and out_obs.v_cmd == 0.0,
        f"state={out_obs.state.value}, brake={out_obs.brake_active}",
    ))

    # 3. Fault -> FAULT latched
    fault_fused = FusedState(40, 2.0, False, 0.0, 0.0, 9.5, False, "low_battery")
    out_fault = ctrl.step(fault_fused, user_v=0.4, user_omega=0.0)
    results.append(HILCheckResult(
        "fault_latched_stop",
        out_fault.state == SafetyState.FAULT and out_fault.v_cmd == 0.0,
        f"state={out_fault.state.value}, reason={out_fault.fault_reason}",
    ))

    return results
