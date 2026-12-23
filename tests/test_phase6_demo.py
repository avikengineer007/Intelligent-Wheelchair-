"""Phase 6 tests: Telemetry logger and end-to-end demo."""
from demo import run_demo


def test_demo_stops_safely():
    log = run_demo()
    assert len(log.records) > 0
    assert log.records[-1]["state"] == "STOP"
    assert log.records[-1]["v_cmd"] == 0.0
