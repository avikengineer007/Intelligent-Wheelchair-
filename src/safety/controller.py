"""Deterministic assistive braking controller.

Implements:
- Stopping distance: v * latency + v^2 / (2 * decel) + margin
- 5-state machine: CLEAR, WARN, SLOW, STOP, FAULT
- Jerk-limited deceleration in WARN/SLOW
- Assistive-only cap: output speed never exceeds user command
- Deliberate, speed-limited, logged manual override
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from src.sensors.fusion import FusedState


class SafetyState(str, Enum):
    CLEAR = "CLEAR"
    WARN = "WARN"
    SLOW = "SLOW"
    STOP = "STOP"
    FAULT = "FAULT"


@dataclass
class SafetyConfig:
    latency_s: float = 0.06
    decel_mps2: float = 1.5
    margin_m: float = 0.15
    warn_factor: float = 1.8
    max_jerk_mps3: float = 3.0
    override_max_speed_mps: float = 0.15
    dt_s: float = 0.02


@dataclass
class ControlOutput:
    state: SafetyState
    v_cmd: float
    omega_cmd: float
    brake_active: bool
    stopping_distance_m: float
    ttc_s: float
    warning_active: bool
    fault_reason: Optional[str] = None


class AssistiveBrakingController:
    """Deterministic safety controller for differential-drive wheelchair."""

    def __init__(self, cfg: Optional[SafetyConfig] = None) -> None:
        self.cfg = cfg or SafetyConfig()
        self.state = SafetyState.CLEAR
        self._last_v_cmd = 0.0
        self._last_decel = 0.0
        self.override_log: List[str] = []

    def compute_stopping_distance(self, v: float) -> float:
        v_pos = max(0.0, v)
        return (
            v_pos * self.cfg.latency_s
            + (v_pos ** 2) / (2.0 * self.cfg.decel_mps2)
            + self.cfg.margin_m
        )

    def _jerk_limited_v(self, target_v: float, current_v: float) -> float:
        if target_v >= current_v:
            self._last_decel = 0.0
            return target_v
        desired_decel = min(self.cfg.decel_mps2, (current_v - target_v) / self.cfg.dt_s)
        max_decel_step = self.cfg.max_jerk_mps3 * self.cfg.dt_s
        decel = min(desired_decel, self._last_decel + max_decel_step)
        self._last_decel = decel
        return max(target_v, current_v - decel * self.cfg.dt_s)

    def step(
        self,
        fused: FusedState,
        user_v: float,
        user_omega: float,
        override_held: bool = False,
        reset_fault: bool = False,
    ) -> ControlOutput:
        # 1. Fault handling (latched until deliberate reset_fault)
        if not fused.healthy:
            self.state = SafetyState.FAULT
            self._last_v_cmd = 0.0
            return ControlOutput(
                state=SafetyState.FAULT,
                v_cmd=0.0,
                omega_cmd=0.0,
                brake_active=True,
                stopping_distance_m=0.0,
                ttc_s=0.0,
                warning_active=True,
                fault_reason=fused.fault_reason,
            )

        if self.state == SafetyState.FAULT and not reset_fault:
            return ControlOutput(
                state=SafetyState.FAULT,
                v_cmd=0.0,
                omega_cmd=0.0,
                brake_active=True,
                stopping_distance_m=0.0,
                ttc_s=0.0,
                warning_active=True,
                fault_reason="fault_latched",
            )

        # 2. Manual override (deliberate, speed-limited, logged)
        if override_held:
            v_cap = min(max(0.0, user_v), self.cfg.override_max_speed_mps)
            self.override_log.append(f"ts={fused.timestamp_ms} override_v={v_cap:.2f}")
            self.state = SafetyState.WARN
            self._last_v_cmd = v_cap
            return ControlOutput(
                state=SafetyState.WARN,
                v_cmd=v_cap,
                omega_cmd=user_omega,
                brake_active=False,
                stopping_distance_m=self.compute_stopping_distance(v_cap),
                ttc_s=float("inf"),
                warning_active=True,
            )

        # 3. Drop-off -> immediate STOP
        v_eff = max(fused.velocity_mps, max(0.0, user_v))
        d_stop = self.compute_stopping_distance(v_eff)
        ttc = fused.min_obstacle_m / max(v_eff, 1e-3)

        if fused.dropoff_detected or fused.min_obstacle_m <= d_stop:
            self.state = SafetyState.STOP
            self._last_v_cmd = 0.0
            return ControlOutput(
                state=SafetyState.STOP,
                v_cmd=0.0,
                omega_cmd=0.0,
                brake_active=True,
                stopping_distance_m=d_stop,
                ttc_s=ttc,
                warning_active=True,
            )

        # 4. SLOW / WARN / CLEAR
        user_v_pos = max(0.0, user_v)
        if fused.min_obstacle_m <= d_stop * 1.35:
            self.state = SafetyState.SLOW
            ratio = (fused.min_obstacle_m - d_stop) / max(0.35 * d_stop, 1e-3)
            target_v = min(user_v_pos, max(0.08, user_v_pos * ratio))
            v_out = min(user_v_pos, self._jerk_limited_v(target_v, self._last_v_cmd))
            warn = True
        elif fused.min_obstacle_m <= d_stop * self.cfg.warn_factor:
            self.state = SafetyState.WARN
            v_out = min(user_v_pos, self._jerk_limited_v(user_v_pos * 0.85, self._last_v_cmd))
            warn = True
        else:
            self.state = SafetyState.CLEAR
            v_out = user_v_pos
            self._last_decel = 0.0
            warn = False

        # Assistive-only invariant: never exceed user command
        v_out = min(v_out, user_v_pos)
        self._last_v_cmd = v_out

        return ControlOutput(
            state=self.state,
            v_cmd=v_out,
            omega_cmd=user_omega,
            brake_active=(v_out == 0.0 and user_v_pos > 0.0),
            stopping_distance_m=d_stop,
            ttc_s=ttc,
            warning_active=warn,
        )
