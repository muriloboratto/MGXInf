"""Compute client-side metrics from recorded token and request evidence."""

from itertools import pairwise
import math
import statistics

from .config import WorkloadConfig
from .core import Generation


def _milliseconds(seconds: float) -> float:
    return seconds * 1000.0


def token_latencies(generation: Generation, arrived_at: float) -> dict:
    chunks = generation.token_chunks
    ttft_ms = _milliseconds(chunks[0][0] - arrived_at) if chunks else None
    timed_tokens = sum(count for _, count in chunks)
    tpot_ms = None
    if len(chunks) >= 2 and timed_tokens == generation.output_tokens:
        first, first_count = chunks[0]
        last, last_count = chunks[-1]
        if first_count == last_count == 1:
            tpot_ms = _milliseconds(last - first) / (timed_tokens - 1)
    itl_ms = [
        _milliseconds(next_time - previous_time)
        for (previous_time, previous_count), (next_time, next_count) in pairwise(chunks)
        if previous_count == next_count == 1
    ]
    return {"ttft_ms": ttft_ms, "tpot_ms": tpot_ms, "itl_ms": itl_ms, "timed_output_tokens": timed_tokens}


def slo_met(request: dict, config: WorkloadConfig) -> bool | None:
    limits = {
        "ttft_ms": config.slo_ttft_ms,
        "tpot_ms": config.slo_tpot_ms,
        "e2e_ms": config.slo_e2e_ms,
    }
    observed = [(request[key], limit) for key, limit in limits.items() if limit is not None]
    if not observed:
        return None
    if request["error"] or any(value is not None and value > limit for value, limit in observed):
        return False
    if any(value is None for value, _ in observed):
        return None
    return True


def _percentile(values: list[float], quantile: float) -> float:
    index = (len(values) - 1) * quantile
    low = math.floor(index)
    high = math.ceil(index)
    return values[low] + (values[high] - values[low]) * (index - low)


def sample_statistics(values: list[float]) -> dict:
    ordered = sorted(values)
    count = len(ordered)
    result = dict.fromkeys(("min", "max", "mean", "median", "stdev", "p50", "p90", "p95", "p99",
                            "ci95_mean_low", "ci95_mean_high"))
    result["count"] = count
    if not count:
        return result

    mean = statistics.fmean(ordered)
    result.update(min=ordered[0], max=ordered[-1], mean=mean, median=statistics.median(ordered))
    for percentile in (50, 90, 95, 99):
        result[f"p{percentile}"] = _percentile(ordered, percentile / 100)
    if count >= 2:
        stdev = statistics.stdev(ordered)
        half_width = statistics.NormalDist().inv_cdf(0.975) * stdev / math.sqrt(count)
        result.update(stdev=stdev, ci95_mean_low=max(0.0, mean - half_width), ci95_mean_high=mean + half_width)
    return result


def _observed_total(requests: list[dict], field: str) -> int | None:
    counts = [request[field] for request in requests]
    if any(count is None for count in counts):
        return None
    return sum(counts)


def _rate(count: int | None, duration_s: float) -> float | None:
    if count is None or duration_s <= 0:
        return None
    return count / duration_s


def summarize(requests: list[dict], duration_s: float) -> dict:
    successful = [request for request in requests if request["error"] is None]
    success_count = len(successful)
    failed_count = len(requests) - success_count
    status = "ok"
    if failed_count:
        status = "partial_failure" if success_count else "failed"

    input_tokens = _observed_total(successful, "prompt_tokens")
    output_tokens = _observed_total(successful, "output_tokens")
    total_tokens = input_tokens + output_tokens if input_tokens is not None and output_tokens is not None else None
    slo_known_count = sum(request["slo_met"] is not None for request in requests)
    slo_passed = None
    if requests and slo_known_count == len(requests):
        slo_passed = sum(request["slo_met"] is True for request in requests)
    result = {
        "status": status,
        "duration_s": duration_s,
        "num_requests": len(requests),
        "successful_requests": success_count,
        "failed_requests": failed_count,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "input_throughput_tokens_s": _rate(input_tokens, duration_s),
        "output_throughput_tokens_s": _rate(output_tokens, duration_s),
        "total_throughput_tokens_s": _rate(total_tokens, duration_s),
        "request_throughput_requests_s": _rate(success_count, duration_s),
        "goodput_requests_s": _rate(slo_passed, duration_s),
        "slo_evaluated_requests": slo_known_count,
        "slo_attainment_pct": 100 * slo_passed / len(requests) if slo_passed is not None else None,
        "itl_ms": sample_statistics([value for request in successful for value in request["itl_ms"]]),
    }
    for field in ("ttft_ms", "tpot_ms", "e2e_ms", "queue_delay_ms"):
        result[field] = sample_statistics([request[field] for request in successful if request[field] is not None])
    return result
