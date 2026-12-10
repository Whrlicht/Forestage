import json

from agentmem_exp.analyze import calculate_prefill_step_phase_metrics
from agentmem_exp.visualize_results import (
    _plot_step_phase_percentiles,
    _plot_step_phase_timeline,
)
from vllm.v1.metrics.monitoring import MonitoringRecorder


def _recorded_monitoring():
    recorder = MonitoringRecorder()
    recorder.request_stats["r1"] = {
        "request_id": "r1",
        "job_id": "j1",
        "agent_round": 1,
        "queued_time": 0.2,
        "prefill_time": 0.8,
    }
    recorder.record_step_phases(
        step_id=7,
        request_ids=["r1"],
        idle_ms=1.0,
        scheduler_ms=2.0,
        execute_ms=20.0,
        update_ms=3.0,
        num_scheduled_tokens=128,
        num_running=1,
        num_waiting=2,
        worker_timing={
            "worker_prepare_ms": 4.0,
            "worker_before_kv_ms": 1.0,
            "foreground_kv_ms": 5.0,
            "model_host_ms": 2.0,
            "model_npu_ms": 8.0,
            "kv_save_wait_ms": 0.5,
            "kv_finish_ms": 0.5,
            "worker_postprocess_ms": 6.0,
            "worker_total_ms": 19.0,
        })
    return recorder


def test_step_phase_recorder_links_first_request_step():
    recorder = _recorded_monitoring()
    row = recorder.step_phase_log[0]
    assert row["foreground_prepare_ms"] == 9.0
    assert row["engine_execute_unattributed_ms"] == 1.0
    request = recorder.request_stats["r1"]["prefill_phase_breakdown"]
    assert request["step_id"] == 7
    assert request["foreground_kv_ms"] == 5.0


def test_phase_analysis_and_charts_consume_new_schema(tmp_path):
    recorder = _recorded_monitoring()
    monitoring = {
        "request_stats": recorder.request_stats,
        "step_phase_log": recorder.step_phase_log,
    }
    metrics = calculate_prefill_step_phase_metrics(monitoring)
    assert metrics["step_count"] == 1
    assert metrics["phase_distributions_ms"]["foreground_kv_ms"][
        "p50"] == 5.0
    assert metrics["request_first_step_distributions"][
        "scheduled_to_model_ms"]["p50"] == 9.0
    assert _plot_step_phase_timeline(metrics, tmp_path / "timeline.png")
    assert _plot_step_phase_percentiles(metrics, tmp_path / "percentiles.png")
    assert (tmp_path / "timeline.png").stat().st_size > 0
    assert (tmp_path / "percentiles.png").stat().st_size > 0


def test_dump_joins_engine_phases_with_api_request_stats(tmp_path):
    engine = MonitoringRecorder()
    engine.set_output_dir(str(tmp_path))
    engine.record_step_phases(
        step_id=3, request_ids=["r1"], idle_ms=0, scheduler_ms=2,
        execute_ms=10, update_ms=1, num_scheduled_tokens=32,
        num_running=1, num_waiting=0,
        worker_timing={"foreground_kv_ms": 4, "worker_total_ms": 9})
    engine.dump()

    api = MonitoringRecorder()
    api.set_output_dir(str(tmp_path))
    api.request_stats["r1"] = {"request_id": "r1", "prefill_time": 0.01}
    api.dump()

    with (tmp_path / "monitoring_timestamps").open() as f:
        merged = json.load(f)
    phase = merged["request_stats"]["r1"]["prefill_phase_breakdown"]
    assert phase["step_id"] == 3
    assert phase["foreground_kv_ms"] == 4
