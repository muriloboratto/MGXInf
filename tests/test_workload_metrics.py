from dataclasses import replace
import json
import time

import pytest

from mgxinf.config import WorkloadConfig
from mgxinf.core import Generation
from mgxinf.metrics import sample_statistics, token_latencies
from mgxinf.runner import run_benchmark
from mgxinf.workload import build_workload


def test_synthetic_workload_is_repeatable_and_uses_exact_token_ids():
    config = WorkloadConfig(
        input_length=12,
        min_input_length=4,
        output_length=8,
        min_output_length=2,
        num_requests=16,
        token_id_min=10,
        token_id_max=20,
    )
    requests = build_workload(config)
    assert requests == build_workload(config)
    assert requests != build_workload(replace(config, seed=config.seed + 1))
    assert len({len(request.prompt) for request in requests}) > 1
    assert all(4 <= len(request.prompt) <= 12 for request in requests)
    assert all(10 <= token <= 20 for request in requests for token in request.prompt)
    assert all(2 <= request.max_tokens <= 8 for request in requests)


def test_open_loop_schedules_are_reproducible_and_preserve_payloads():
    config = WorkloadConfig(num_requests=6)
    uniform = build_workload(replace(config, arrival="uniform", request_rate=4))
    assert [request.arrival_offset_s for request in uniform] == [0, 0.25, 0.5, 0.75, 1, 1.25]
    bursts = build_workload(replace(config, arrival="bursty", request_rate=4))
    assert [request.arrival_offset_s for request in bursts] == [0, 0, 0, 0, 1, 1]
    poisson_config = replace(config, arrival="poisson", request_rate=4)
    poisson = build_workload(poisson_config)
    assert poisson == build_workload(poisson_config)
    assert all(a.arrival_offset_s < b.arrival_offset_s for a, b in zip(poisson, poisson[1:]))
    assert [request.prompt for request in uniform] == [request.prompt for request in poisson]


def test_trace_accepts_text_or_ids_and_validates_order(tmp_path):
    trace = tmp_path / "requests.jsonl"
    records = [
        {"id": "text", "prompt": "example", "arrival_offset_s": 1},
        {"id": "tokens", "prompt_token_ids": [1, 2], "max_tokens": 4, "arrival_offset_s": 2},
    ]
    trace.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    config = WorkloadConfig(trace=trace, arrival="trace", output_length=3, num_requests=1)
    text, tokens = build_workload(config)
    assert (text.prompt, text.max_tokens, text.arrival_offset_s) == ("example", 3, 1)
    assert (tokens.prompt, tokens.max_tokens, tokens.arrival_offset_s) == ((1, 2), 4, 2)

    records[1]["arrival_offset_s"] = 0
    trace.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    with pytest.raises(ValueError, match=r"requests.jsonl:2:.*nondecreasing"):
        build_workload(config)


def test_token_timings_require_stream_evidence_and_report_grouped_observations():
    generation = Generation(8, 5, ((12.0, 1), (13.0, 2), (14.0, 1), (15.0, 1)))
    metrics = token_latencies(generation, arrived_at=11.0)
    assert metrics == {"ttft_ms": 1000, "tpot_ms": 750, "itl_ms": [1000], "timed_output_tokens": 5}
    assert token_latencies(replace(generation, output_tokens=6), 11)["tpot_ms"] is None
    assert token_latencies(replace(generation, token_chunks=()), 11)["ttft_ms"] is None
    assert sample_statistics([1, 2, 3])["p95"] == pytest.approx(2.9)
    assert sample_statistics([1])["ci95_mean_low"] is None


class TestEngine:
    __test__ = False

    def __init__(self, *, fail_id=None, with_usage=True):
        self.requests = []
        self.fail_id = fail_id
        self.with_usage = with_usage

    def generate(self, request):
        self.requests.append(request)
        if request.id == self.fail_id:
            raise RuntimeError("request failed")
        first_at = time.perf_counter()
        return Generation(
            prompt_tokens=len(request.prompt) if self.with_usage else None,
            output_tokens=1 if self.with_usage else None,
            token_chunks=((first_at, 1),),
            finish_reason="stop",
            timing_source="test",
        )


def test_runner_separates_warmup_repeats_and_records_actual_token_counts():
    config = WorkloadConfig(input_length=4, output_length=3, num_requests=2, warmup=1, repeats=2)
    engine = TestEngine()
    result = run_benchmark(engine, config, requests=build_workload(config))
    assert len(engine.requests) == 6
    assert result["warmup_s"] > 0
    assert result["summary"]["successful_requests"] == 4
    assert result["summary"]["num_requests"] == 4
    assert result["summary"]["input_tokens"] == 16
    assert result["summary"]["output_tokens"] == 4
    assert [repeat["repeat"] for repeat in result["repeats"]] == [1, 2]
    assert all(row["requested_max_tokens"] == 3 and row["output_tokens"] == 1 for row in result["requests"])
    assert all(row["queue_delay_ms"] == 0 and "prompt" not in row for row in result["requests"])
    assert result["summary"]["goodput_requests_s"] is None
    json.dumps(result, allow_nan=False)


def test_runner_reports_partial_failure_without_inventing_usage():
    config = WorkloadConfig(num_requests=2, warmup=0, slo_ttft_ms=30_000)
    result = run_benchmark(TestEngine(fail_id="0", with_usage=False), config)
    summary = result["summary"]
    assert summary["status"] == "partial_failure"
    assert summary["failed_requests"] == 1
    assert summary["input_tokens"] is None
    assert summary["output_tokens"] is None
    assert summary["request_throughput_requests_s"] > 0
    assert summary["slo_attainment_pct"] == 50
    assert result["requests"][0]["error"] == "RuntimeError: request failed"


def test_open_loop_arrival_deadlines_are_preserved_in_measurements():
    config = WorkloadConfig(num_requests=2, warmup=0, arrival="uniform", request_rate=100)
    result = run_benchmark(TestEngine(), config)
    first, second = result["requests"]
    assert first["arrival_offset_s"] == 0
    assert second["arrival_offset_s"] == pytest.approx(0.01)
    assert second["dispatch_offset_s"] >= second["arrival_offset_s"]
    assert second["e2e_ms"] == pytest.approx(second["service_ms"] + second["queue_delay_ms"])
