"""Phase 5 tests: Floor braking tuning."""
from src.tuning.braking_tuner import FloorBrakingSample, tune_safety_config


def test_tune_safety_config_conservative():
    samples = [
        FloorBrakingSample(initial_v_mps=0.3, measured_stop_dist_m=0.06, measured_latency_s=0.05),
        FloorBrakingSample(initial_v_mps=0.5, measured_stop_dist_m=0.14, measured_latency_s=0.07),
    ]
    cfg = tune_safety_config(samples)
    assert cfg.latency_s == 0.07
    assert cfg.decel_mps2 > 0.5
    assert cfg.margin_m == 0.15
