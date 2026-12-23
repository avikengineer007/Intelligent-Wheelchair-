"""2D Simulator for differential-drive wheelchair prototype.

Supports static/moving circular obstacles, drop-offs (stairs),
sensor models (2D LiDAR, Front ToF, Ultrasonic, Downward ToF, Encoders, IMU),
and deterministic fault injection.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class FaultType(str, Enum):
    NONE = "none"
    STALE = "stale"
    DROPOUT = "dropout"
    SPIKE = "spike"
    LOW_BATTERY = "low_battery"
    LINK_LOSS = "link_loss"


@dataclass
class Obstacle:
    x: float
    y: float
    radius: float
    vx: float = 0.0
    vy: float = 0.0
    is_glass: bool = False  # LiDAR/ToF may miss glass; ultrasonic detects it

    def step(self, dt: float) -> None:
        self.x += self.vx * dt
        self.y += self.vy * dt


@dataclass
class DropOff:
    """Axis-aligned rectangular drop-off / stair zone."""
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def contains(self, x: float, y: float) -> bool:
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max


@dataclass
class RobotState:
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0  # rad
    v: float = 0.0      # m/s
    omega: float = 0.0  # rad/s
    battery_v: float = 12.0
    radius: float = 0.18


@dataclass
class SimSensorFrame:
    timestamp_ms: int
    lidar_min_m: Optional[float]
    tof_front_m: Optional[float]
    ultrasonic_m: Optional[float]
    tof_down_m: Optional[float]  # nominal floor ~0.12 m; >0.25 m => drop-off
    encoder_v: Optional[float]
    imu_omega: Optional[float]
    battery_v: float
    link_ok: bool = True


class Simulator:
    """Deterministic 2D physics and sensor simulator."""

    NOMINAL_FLOOR_DIST_M = 0.12
    DROPOFF_DIST_M = 0.80

    def __init__(self, seed: int = 42, dt: float = 0.02) -> None:
        self.rng = random.Random(seed)
        self.dt = dt
        self.time_ms = 0
        self.robot = RobotState()
        self.obstacles: List[Obstacle] = []
        self.dropoffs: List[DropOff] = []
        self.faults: Dict[str, FaultType] = {}
        self._last_frame: Optional[SimSensorFrame] = None

    def inject_fault(self, channel: str, fault: FaultType) -> None:
        self.faults[channel] = fault

    def clear_faults(self) -> None:
        self.faults.clear()

    def step_physics(self, v_cmd: float, omega_cmd: float, max_decel: float = 1.5) -> None:
        """Advance robot and obstacles by dt with simple acceleration/deceleration limits."""
        dv = v_cmd - self.robot.v
        max_dv = max_decel * self.dt
        if abs(dv) > max_dv:
            self.robot.v += math.copysign(max_dv, dv)
        else:
            self.robot.v = v_cmd

        self.robot.omega = omega_cmd
        self.robot.x += self.robot.v * math.cos(self.robot.theta) * self.dt
        self.robot.y += self.robot.v * math.sin(self.robot.theta) * self.dt
        self.robot.theta += self.robot.omega * self.dt

        for obs in self.obstacles:
            obs.step(self.dt)

        self.time_ms += int(round(self.dt * 1000))

    def _ray_obstacle_dist(self, fov_half_rad: float, allow_glass: bool) -> float:
        """Return closest surface distance to robot within +/- fov_half_rad in front."""
        best = 4.0
        for obs in self.obstacles:
            if obs.is_glass and not allow_glass:
                continue
            dx = obs.x - self.robot.x
            dy = obs.y - self.robot.y
            dist_center = math.hypot(dx, dy)
            ang = math.atan2(dy, dx) - self.robot.theta
            ang = (ang + math.pi) % (2 * math.pi) - math.pi
            if abs(ang) <= fov_half_rad:
                surface_dist = max(0.0, dist_center - obs.radius - self.robot.radius)
                if surface_dist < best:
                    best = surface_dist
        return best

    def _check_dropoff(self) -> float:
        """Downward ToF looks 0.22 m ahead of robot center."""
        probe_x = self.robot.x + (self.robot.radius + 0.04) * math.cos(self.robot.theta)
        probe_y = self.robot.y + (self.robot.radius + 0.04) * math.sin(self.robot.theta)
        for d in self.dropoffs:
            if d.contains(probe_x, probe_y):
                return self.DROPOFF_DIST_M
        return self.NOMINAL_FLOOR_DIST_M

    def read_sensors(self) -> SimSensorFrame:
        """Generate sensor frame with optional injected faults."""
        if self.faults.get("system") == FaultType.LOW_BATTERY:
            self.robot.battery_v = 9.5

        link_ok = self.faults.get("link") != FaultType.LINK_LOSS

        lidar = self._ray_obstacle_dist(math.radians(60), allow_glass=False)
        tof_front = self._ray_obstacle_dist(math.radians(15), allow_glass=False)
        ultrasonic = self._ray_obstacle_dist(math.radians(20), allow_glass=True)
        tof_down = self._check_dropoff()
        enc_v = self.robot.v
        imu_omega = self.robot.omega

        def apply_fault(name: str, val: Optional[float], ts: int) -> Tuple[Optional[float], int]:
            f = self.faults.get(name, FaultType.NONE)
            if f == FaultType.DROPOUT:
                return None, ts
            if f == FaultType.SPIKE:
                return 0.01, ts
            if f == FaultType.STALE and self._last_frame is not None:
                return getattr(self._last_frame, name), self._last_frame.timestamp_ms
            return val, ts

        ts = self.time_ms
        lidar, ts_l = apply_fault("lidar_min_m", lidar, ts)
        tof_front, _ = apply_fault("tof_front_m", tof_front, ts)
        ultrasonic, _ = apply_fault("ultrasonic_m", ultrasonic, ts)
        tof_down, _ = apply_fault("tof_down_m", tof_down, ts)
        enc_v, _ = apply_fault("encoder_v", enc_v, ts)
        imu_omega, _ = apply_fault("imu_omega", imu_omega, ts)

        frame = SimSensorFrame(
            timestamp_ms=ts_l if self.faults.get("lidar_min_m") == FaultType.STALE else ts,
            lidar_min_m=lidar,
            tof_front_m=tof_front,
            ultrasonic_m=ultrasonic,
            tof_down_m=tof_down,
            encoder_v=enc_v,
            imu_omega=imu_omega,
            battery_v=self.robot.battery_v,
            link_ok=link_ok,
        )
        self._last_frame = frame
        return frame

    def check_collision(self) -> bool:
        for obs in self.obstacles:
            if math.hypot(obs.x - self.robot.x, obs.y - self.robot.y) < (obs.radius + self.robot.radius):
                return True
        return False

    def check_fell_off(self) -> bool:
        for d in self.dropoffs:
            if d.contains(self.robot.x, self.robot.y):
                return True
        return False
