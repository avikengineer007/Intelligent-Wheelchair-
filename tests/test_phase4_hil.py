"""Phase 4 tests: HIL bench sequence verification."""
from src.hil.hil_runner import run_hil_bench_sequence
from src.safety.controller import AssistiveBrakingController


def test_hil_bench_sequence_passes():
    ctrl = AssistiveBrakingController()
    results = run_hil_bench_sequence(ctrl)
    assert all(r.passed for r in results), [r for r in results if not r.passed]
