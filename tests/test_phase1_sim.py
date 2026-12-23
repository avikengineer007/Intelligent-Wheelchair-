"""Phase 1 tests: Simulator physics, moving obstacles, drop-offs, and fault injection."""
from src.sim.world import DropOff, FaultType, Obstacle, Simulator


def test_moving_obstacle_approach():
    sim = Simulator(seed=1, dt=0.05)
    sim.obstacles.append(Obstacle(x=2.0, y=0.0, radius=0.2, vx=-0.5, vy=0.0))
    d0 = sim.read_sensors().lidar_min_m
    for _ in range(10):
        sim.step_physics(v_cmd=0.0, omega_cmd=0.0)
    d1 = sim.read_sensors().lidar_min_m
    assert d0 is not None and d1 is not None
    assert d1 < d0


def test_dropoff_detection():
    sim = Simulator(seed=2, dt=0.05)
    sim.dropoffs.append(DropOff(x_min=0.20, y_min=-0.5, x_max=1.0, y_max=0.5))
    frame = sim.read_sensors()
    assert frame.tof_down_m is not None
    assert frame.tof_down_m > 0.25


def test_glass_obstacle_ultrasonic_backup():
    sim = Simulator(seed=3, dt=0.05)
    sim.obstacles.append(Obstacle(x=1.0, y=0.0, radius=0.2, is_glass=True))
    frame = sim.read_sensors()
    assert frame.lidar_min_m == 4.0
    assert frame.ultrasonic_m is not None and frame.ultrasonic_m < 1.0


def test_fault_injection_dropout_and_low_battery():
    sim = Simulator(seed=4, dt=0.05)
    sim.inject_fault("lidar_min_m", FaultType.DROPOUT)
    sim.inject_fault("system", FaultType.LOW_BATTERY)
    sim.inject_fault("link", FaultType.LINK_LOSS)
    frame = sim.read_sensors()
    assert frame.lidar_min_m is None
    assert frame.battery_v < 10.0
    assert frame.link_ok is False
