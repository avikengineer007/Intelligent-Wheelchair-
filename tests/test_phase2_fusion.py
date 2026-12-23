"""Phase 2 tests: Calibration, staleness rejection, and conservative fusion."""
from src.sensors.fusion import CalibrationConfig, SensorFusion
from src.sim.world import SimSensorFrame


def _good_frame(ts: int = 1000) -> SimSensorFrame:
    return SimSensorFrame(
        timestamp_ms=ts,
        lidar_min_m=2.0,
        tof_front_m=1.8,
        ultrasonic_m=1.9,
        tof_down_m=0.12,
        encoder_v=0.4,
        imu_omega=0.1,
        battery_v=12.0,
        link_ok=True,
    )


def test_conservative_min_range_fusion():
    fusion = SensorFusion()
    frame = _good_frame(1000)
    frame.lidar_min_m = 3.0
    frame.ultrasonic_m = 0.45  # e.g., glass detected by ultrasonic only
    fused = fusion.fuse(frame, now_ms=1020)
    assert fused.healthy is True
    assert fused.min_obstacle_m == 0.45


def test_stale_data_rejected():
    fusion = SensorFusion(CalibrationConfig(max_stale_ms=100))
    fused = fusion.fuse(_good_frame(1000), now_ms=1150)
    assert fused.healthy is False
    assert fused.fault_reason == "stale_data"


def test_dropoff_and_low_battery():
    fusion = SensorFusion()
    f1 = _good_frame(1000)
    f1.tof_down_m = 0.50
    assert fusion.fuse(f1, 1000).dropoff_detected is True

    f2 = _good_frame(1000)
    f2.battery_v = 9.8
    res = fusion.fuse(f2, 1000)
    assert res.healthy is False
    assert res.fault_reason == "low_battery"
