"""Sensor calibration, staleness rejection, and conservative fusion.

No Kalman filter is used: on a 0.5 m/s indoor robot, 50 Hz encoder + IMU
measurements are direct and low-noise, and deterministic min-range fusion
avoids filter lag when a sudden obstacle or drop-off appears.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.sim.world import SimSensorFrame


@dataclass
class CalibrationConfig:
    tof_down_baseline_m: float = 0.12
    dropoff_delta_m: float = 0.12
    imu_omega_bias: float = 0.0
    encoder_scale: float = 1.0
    max_stale_ms: int = 100
    min_battery_v: float = 10.5


@dataclass
class FusedState:
    timestamp_ms: int
    min_obstacle_m: float
    dropoff_detected: bool
    velocity_mps: float
    omega_rps: float
    battery_v: float
    healthy: bool
    fault_reason: Optional[str] = None


class SensorFusion:
    """Validates timestamps, applies calibration, and fuses sensor readings conservatively."""

    def __init__(self, cal: Optional[CalibrationConfig] = None) -> None:
        self.cal = cal or CalibrationConfig()

    def fuse(self, frame: SimSensorFrame, now_ms: int) -> FusedState:
        if not frame.link_ok:
            return FusedState(now_ms, 0.0, False, 0.0, 0.0, frame.battery_v, False, "link_loss")

        if (now_ms - frame.timestamp_ms) > self.cal.max_stale_ms:
            return FusedState(now_ms, 0.0, False, 0.0, 0.0, frame.battery_v, False, "stale_data")

        if frame.battery_v < self.cal.min_battery_v:
            return FusedState(now_ms, 0.0, False, 0.0, 0.0, frame.battery_v, False, "low_battery")

        if (
            frame.lidar_min_m is None
            or frame.tof_front_m is None
            or frame.ultrasonic_m is None
            or frame.tof_down_m is None
            or frame.encoder_v is None
            or frame.imu_omega is None
        ):
            return FusedState(now_ms, 0.0, False, 0.0, 0.0, frame.battery_v, False, "sensor_dropout")

        min_obs = min(frame.lidar_min_m, frame.tof_front_m, frame.ultrasonic_m)
        dropoff = frame.tof_down_m > (self.cal.tof_down_baseline_m + self.cal.dropoff_delta_m)
        vel = frame.encoder_v * self.cal.encoder_scale
        omega = frame.imu_omega - self.cal.imu_omega_bias

        return FusedState(
            timestamp_ms=now_ms,
            min_obstacle_m=min_obs,
            dropoff_detected=dropoff,
            velocity_mps=vel,
            omega_rps=omega,
            battery_v=frame.battery_v,
            healthy=True,
            fault_reason=None,
        )
