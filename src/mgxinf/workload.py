"""Build repeatable request payloads and arrival schedules."""

from dataclasses import replace
import json
import math
import random

from .config import WorkloadConfig
from .core import Request


def _trace_requests(config: WorkloadConfig) -> tuple[Request, ...]:
    if config.trace is None:
        raise ValueError("trace arrivals require a JSONL trace")

    requests: list[Request] = []
    ids: set[str] = set()
    with config.trace.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("each line must be an object")
                requests.append(_trace_request(record, len(requests), config, requests, ids))
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"{config.trace}:{line_number}: {exc}") from exc
    if not requests:
        raise ValueError(f"trace contains no requests: {config.trace}")
    return tuple(requests)


def _trace_request(
    record: dict,
    index: int,
    config: WorkloadConfig,
    previous: list[Request],
    ids: set[str],
) -> Request:
    request_id = record.get("id", str(index))
    if not isinstance(request_id, str) or not request_id or request_id in ids:
        raise ValueError("request id must be a unique nonempty string")
    has_text = "prompt" in record
    if has_text == ("prompt_token_ids" in record):
        raise ValueError("provide exactly one of prompt and prompt_token_ids")
    prompt: str | tuple[int, ...]
    if has_text:
        prompt = record["prompt"]
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be a nonempty string")
    else:
        tokens = record["prompt_token_ids"]
        if not isinstance(tokens, list) or not tokens or any(
            type(token) is not int or token < 0 for token in tokens
        ):
            raise ValueError("prompt_token_ids must be a nonempty list of nonnegative integers")
        prompt = tuple(tokens)
    max_tokens = record.get("max_tokens", config.output_length)
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")

    offset = 0.0
    if config.arrival == "trace":
        offset = record.get("arrival_offset_s")
        if type(offset) not in (int, float) or not math.isfinite(offset) or offset < 0:
            raise ValueError("arrival_offset_s must be a finite nonnegative number")
        if previous and offset < previous[-1].arrival_offset_s:
            raise ValueError("arrival_offset_s must be in nondecreasing order")
    ids.add(request_id)
    return Request(request_id, prompt, max_tokens, float(offset))


def _arrivals(config: WorkloadConfig, count: int) -> list[float]:
    if config.arrival == "closed":
        return [0.0] * count
    rate = config.request_rate
    if rate is None or not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"{config.arrival} arrivals require a finite positive request rate")
    if config.arrival == "uniform":
        return [index / rate for index in range(count)]
    if config.arrival == "bursty":
        burst_size = 4
        return [(index // burst_size) * burst_size / rate for index in range(count)]
    if config.arrival == "poisson":
        rng = random.Random(f"arrival:{config.seed}")
        offsets = [0.0]
        for _ in range(count - 1):
            offsets.append(offsets[-1] + rng.expovariate(rate))
        return offsets
    raise ValueError(f"unsupported arrival mode: {config.arrival}")


def _synthetic_requests(config: WorkloadConfig) -> tuple[Request, ...]:
    input_min = config.input_length if config.min_input_length is None else config.min_input_length
    output_min = config.output_length if config.min_output_length is None else config.min_output_length
    if not 0 < input_min <= config.input_length or not 0 < output_min <= config.output_length:
        raise ValueError("workload length bounds must be positive and ordered")
    if not 0 <= config.token_id_min <= config.token_id_max:
        raise ValueError("token id bounds must be nonnegative and ordered")
    if config.num_requests <= 0:
        raise ValueError("num_requests must be positive")

    lengths = random.Random(f"length:{config.seed}")
    tokens = random.Random(f"token:{config.seed}")
    requests = []
    for index in range(config.num_requests):
        input_length = lengths.randint(input_min, config.input_length)
        output_length = lengths.randint(output_min, config.output_length)
        prompt = tuple(tokens.randint(config.token_id_min, config.token_id_max) for _ in range(input_length))
        requests.append(Request(str(index), prompt, output_length))
    return tuple(requests)


def build_workload(config: WorkloadConfig) -> tuple[Request, ...]:
    """Return token-exact synthetic requests or all records from a JSONL trace."""
    if config.trace is not None or config.arrival == "trace":
        requests = _trace_requests(config)
    else:
        requests = _synthetic_requests(config)
    if config.arrival in {"closed", "trace"}:
        return requests
    offsets = _arrivals(config, len(requests))
    if not all(math.isfinite(offset) for offset in offsets):
        raise ValueError("request rate produced nonfinite arrival offsets")
    return tuple(
        replace(request, arrival_offset_s=offset)
        for request, offset in zip(requests, offsets, strict=True)
    )
