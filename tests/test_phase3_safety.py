"""Phase 3 tests: Unit, property, and acceptance-target trials (200 obstacles, 50 drop-offs, faults)."""
import random
import time

from src.safety.controller import AssistiveBrakingController, SafetyConfig, SafetyState
from src.sensors.fusion import SensorFusion
from src.sim.world import DropOff, FaultType, Obstacle, Simulator


def test_assistive_only_never_exceeds_user_speed():
    ctrl = AssistiveBrakingController()
    fusion = SensorFusion()
    sim = Simulator(seed=10)
    for user_v in [0.0, 0.1, 0.3, 0.5]:
        fused = fusion.fuse(sim.read_sensors(), sim.time_ms)
        out = ctrl.step(fused, user_v=user_v, user_omega=0.0)
        assert out.v_cmd <= user_v


def test_200_obstacle_trials_zero_collisions():
    rng = random.Random(123)
    collisions = 0
    latencies_ms = []

    for i in range(200):
        sim = Simulator(seed=i, dt=0.02)
        fusion = SensorFusion()
        ctrl = AssistiveBrakingController(SafetyConfig(dt_s=0.02))
        speed = rng.uniform(0.15, 0.50)
        is_glass = (i % 5 == 0)
        obs_vx = rng.uniform(-0.3, 0.0) if (i % 3 == 0) else 0.0
        obs_dist = rng.uniform(1.2, 2.5)
        sim.obstacles.append(Obstacle(x=obs_dist, y=0.0, radius=0.2, vx=obs_vx, is_glass=is_glass))

        for _ in range(150):
            t0 = time.perf_counter()
            frame = sim.read_sensors()
            fused = fusion.fuse(frame, sim.time_ms)
            out = ctrl.step(fused, user_v=speed, user_omega=0.0)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            sim.step_physics(out.v_cmd, out.omega_cmd)
            if sim.check_collision():
                collisions += 1
                break
            if out.state == SafetyState.STOP and sim.robot.v < 1e-3:
                break

    latencies_ms.sort()
    p95 = latencies_ms[int(0.95 * len(latencies_ms))]
    assert collisions == 0, f"Had {collisions} collisions in 200 trials"
    assert p95 < 100.0, f"p95 latency {p95:.2f} ms >= 100 ms"


def test_50_dropoff_trials_all_stopped():
    rng = random.Random(456)
    fell = 0
    for i in range(50):
        sim = Simulator(seed=1000 + i, dt=0.02)
        fusion = SensorFusion()
        ctrl = AssistiveBrakingController(SafetyConfig(dt_s=0.02))
        speed = rng.uniform(0.15, 0.50)
        edge_x = rng.uniform(0.8, 1.8)
        sim.dropoffs.append(DropOff(x_min=edge_x, y_min=-1.0, x_max=edge_x + 1.0, y_max=1.0))

        for _ in range(150):
            fused = fusion.fuse(sim.read_sensors(), sim.time_ms)
            out = ctrl.step(fused, user_v=speed, user_omega=0.0)
            sim.step_physics(out.v_cmd, out.omega_cmd)
            if sim.check_fell_off():
                fell += 1
                break

    assert fell == 0, f"Fell off in {fell}/50 trials"


def test_false_stops_below_5_percent():
    false_stops = 0
    trials = 40
    for i in range(trials):
        sim = Simulator(seed=2000 + i, dt=0.02)
        fusion = SensorFusion()
        ctrl = AssistiveBrakingController()
        sim.obstacles.append(Obstacle(x=3.5, y=0.0, radius=0.2))  # far obstacle
        fused = fusion.fuse(sim.read_sensors(), sim.time_ms)
        out = ctrl.step(fused, user_v=0.4, user_omega=0.0)
        if out.state in (SafetyState.STOP, SafetyState.FAULT):
            false_stops += 1
    assert (false_stops / trials) < 0.05


def test_all_injected_faults_end_in_safe_stop():
    for channel, fault in [
        ("lidar_min_m", FaultType.DROPOUT),
        ("tof_down_m", FaultType.DROPOUT),
        ("system", FaultType.LOW_BATTERY),
        ("link", FaultType.LINK_LOSS),
    ]:
        sim = Simulator(seed=99, dt=0.02)
        fusion = SensorFusion()
        ctrl = AssistiveBrakingController()
        sim.inject_fault(channel, fault)
        fused = fusion.fuse(sim.read_sensors(), sim.time_ms)
        out = ctrl.step(fused, user_v=0.5, user_omega=0.0)
        assert out.state == SafetyState.FAULT
        assert out.v_cmd == 0.0
        assert out.brake_active is True
