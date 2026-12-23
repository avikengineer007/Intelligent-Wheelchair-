"""End-to-end demo script for Intelligent Wheelchair Assistive Braking."""
from src.dashboard.logger import TelemetryLogger
from src.safety.controller import AssistiveBrakingController, SafetyState
from src.sensors.fusion import SensorFusion
from src.sim.world import DropOff, Obstacle, Simulator


def run_demo() -> TelemetryLogger:
    sim = Simulator(seed=42, dt=0.02)
    sim.obstacles.append(Obstacle(x=1.5, y=0.0, radius=0.2))
    fusion = SensorFusion()
    ctrl = AssistiveBrakingController()
    logger = TelemetryLogger()

    for _ in range(200):
        fused = fusion.fuse(sim.read_sensors(), sim.time_ms)
        out = ctrl.step(fused, user_v=0.45, user_omega=0.0)
        logger.log(fused, out, user_v=0.45)
        sim.step_physics(out.v_cmd, out.omega_cmd)
        if out.state == SafetyState.STOP and sim.robot.v < 1e-3:
            break

    return logger


if __name__ == "__main__":
    log = run_demo()
    print(f"Demo finished in {len(log.records)} steps; final state={log.records[-1]['state']}")
