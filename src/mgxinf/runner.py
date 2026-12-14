"""Run warmup and measured repetitions against an initialized engine."""

from concurrent.futures import ThreadPoolExecutor
import time
from typing import TYPE_CHECKING

from .config import WorkloadConfig
from .core import Request
from .metrics import slo_met, summarize, token_latencies
from .workload import build_workload

if TYPE_CHECKING:
    from .engines.base import InferenceEngine


def _measure_request(
    engine: "InferenceEngine",
    request: Request,
    config: WorkloadConfig,
    started_at: float,
    repeat: int,
) -> dict:
    dispatched_at = time.perf_counter()
    arrived_at = dispatched_at
    if config.arrival != "closed":
        arrived_at = started_at + request.arrival_offset_s
    row = {
        "repeat": repeat,
        "request_id": request.id,
        "requested_prompt_tokens": len(request.prompt) if isinstance(request.prompt, tuple) else None,
        "requested_max_tokens": request.max_tokens,
        "arrival_offset_s": arrived_at - started_at,
        "dispatch_offset_s": dispatched_at - started_at,
        "queue_delay_ms": (dispatched_at - arrived_at) * 1000,
        "prompt_tokens": None,
        "output_tokens": None,
        "timed_output_tokens": None,
        "ttft_ms": None,
        "tpot_ms": None,
        "itl_ms": [],
        "finish_reason": None,
        "timing_source": None,
        "error": None,
    }
    try:
        generation = engine.generate(request)
    except Exception as exc:
        completed_at = time.perf_counter()
        row["error"] = f"{type(exc).__name__}: {exc}"
    else:
        completed_at = time.perf_counter()
        row.update(
            prompt_tokens=generation.prompt_tokens,
            output_tokens=generation.output_tokens,
            timing_source=generation.timing_source,
            finish_reason=generation.finish_reason,
            **token_latencies(generation, arrived_at),
        )
    row["completion_offset_s"] = completed_at - started_at
    row["e2e_ms"] = (completed_at - arrived_at) * 1000
    row["service_ms"] = (completed_at - dispatched_at) * 1000
    row["slo_met"] = slo_met(row, config)
    return row


def _run_repeat(
    engine: "InferenceEngine",
    requests: tuple[Request, ...],
    config: WorkloadConfig,
    pool: ThreadPoolExecutor,
    repeat: int,
) -> tuple[list[dict], float]:
    started_at = time.perf_counter()
    futures = []
    for request in requests:
        if config.arrival != "closed":
            scheduled_at = started_at + request.arrival_offset_s
            delay = scheduled_at - time.perf_counter()
            while delay > 0:
                time.sleep(delay)
                delay = scheduled_at - time.perf_counter()
        futures.append(pool.submit(_measure_request, engine, request, config, started_at, repeat))
    rows = [future.result() for future in futures]
    duration_s = max(row["completion_offset_s"] for row in rows)
    return rows, duration_s


def run_benchmark(
    engine: "InferenceEngine",
    config: WorkloadConfig,
    *,
    requests: tuple[Request, ...] | None = None,
) -> dict:
    """Measure requests with an already-ready engine and return serializable results."""
    workload = requests if requests is not None else build_workload(config)
    if not workload or config.concurrency <= 0 or config.repeats <= 0 or config.warmup < 0:
        raise ValueError("benchmark needs requests, positive concurrency and repeats, and nonnegative warmup")

    warmup_s = 0.0
    request_rows = []
    repetitions = []
    with ThreadPoolExecutor(max_workers=min(config.concurrency, len(workload))) as pool:
        warmup_start = time.perf_counter()
        for repeat in range(config.warmup):
            rows, _ = _run_repeat(engine, workload, config, pool, repeat + 1)
            failure = next((row["error"] for row in rows if row["error"] is not None), None)
            if failure is not None:
                raise RuntimeError(f"warmup repetition {repeat + 1} failed: {failure}")
        if config.warmup:
            warmup_s = time.perf_counter() - warmup_start

        for repeat in range(1, config.repeats + 1):
            rows, duration_s = _run_repeat(engine, workload, config, pool, repeat)
            repetitions.append({"repeat": repeat, **summarize(rows, duration_s)})
            request_rows.extend(rows)

    summary = summarize(request_rows, sum(repeat["duration_s"] for repeat in repetitions))
    return {"summary": summary, "repeats": repetitions, "requests": request_rows, "warmup_s": warmup_s}
