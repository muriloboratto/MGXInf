"""Benchmark configuration and input validation."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class EngineConfig:
    model: str
    engine: str = "vllm"
    parallelism: str = "SINGLE"
    tensor_parallel_size: int = 1
    gpus: int = 1
    nodes: int = 1
    precision: str = "auto"
    endpoint: str | None = None
    served_model: str | None = None
    host: str = "127.0.0.1"
    port: int = 8000
    startup_timeout: float = 300
    request_timeout: float = 120
    gpu_memory_utilization: float = 0.9
    max_model_len: int | None = None
    enforce_eager: bool = False
    token_accounting: str = "AUTO"

    def __post_init__(self):
        if not isinstance(self.model, str) or not self.model.strip() or self.model.startswith("-"):
            raise ValueError("model must be a model identifier or checkpoint path")
        if any(type(size) is not int or size < 1 for size in (self.tensor_parallel_size, self.gpus, self.nodes)):
            raise ValueError("tensor parallel size, GPUs, and nodes must be positive integers")
        if self.parallelism == "SINGLE" and (self.tensor_parallel_size != 1 or self.gpus != 1):
            raise ValueError("SINGLE requires one GPU and tensor parallel size 1")
        if self.parallelism == "TP" and (self.tensor_parallel_size < 2 or self.gpus != self.tensor_parallel_size):
            raise ValueError("TP requires a GPU count equal to tensor parallel size (at least 2)")
        positive("startup timeout", self.startup_timeout)
        positive("request timeout", self.request_timeout)
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("port must be an integer in the range 1–65535")
        if not 0 < self.gpu_memory_utilization <= 1:
            raise ValueError("GPU memory utilization must be in the range (0, 1]")
        if self.max_model_len is not None and (type(self.max_model_len) is not int or self.max_model_len < 1):
            raise ValueError("maximum model length must be a positive integer")
        if self.token_accounting not in {"AUTO", "token-ids", "cumulative-usage"}:
            raise ValueError("unsupported token accounting strategy")
        if self.served_model is not None and (
            not self.served_model.strip() or self.served_model.startswith("-")
        ):
            raise ValueError("served model alias must be nonempty and cannot start with a dash")
        if self.endpoint is not None:
            url = urlsplit(self.endpoint)
            if (
                url.scheme not in {"http", "https"} or not url.hostname
                or url.username is not None or url.password is not None
                or url.query or url.fragment
            ):
                raise ValueError("endpoint must be an HTTP(S) URL without credentials, query, or fragment")
            _ = url.port


@dataclass(frozen=True)
class WorkloadConfig:
    input_length: int = 128
    output_length: int = 32
    min_input_length: int | None = None
    min_output_length: int | None = None
    concurrency: int = 1
    num_requests: int = 8
    warmup: int = 1
    repeats: int = 1
    seed: int = 0
    arrival: str = "closed"
    request_rate: float | None = None
    trace: Path | None = None
    token_id_min: int = 128
    token_id_max: int = 255
    slo_ttft_ms: float | None = None
    slo_tpot_ms: float | None = None
    slo_e2e_ms: float | None = None

    def __post_init__(self):
        sizes = (self.input_length, self.output_length, self.concurrency, self.num_requests, self.repeats)
        if any(type(size) is not int or size < 1 for size in sizes):
            raise ValueError("lengths, concurrency, number of requests, and repeats must be positive integers")
        if self.warmup < 0:
            raise ValueError("warmup must be nonnegative")
        for name, minimum, maximum in (
            ("input", self.min_input_length, self.input_length),
            ("output", self.min_output_length, self.output_length),
        ):
            if minimum is not None and not 1 <= minimum <= maximum:
                raise ValueError(f"minimum {name} length must be between 1 and the maximum")
        if not 0 <= self.token_id_min <= self.token_id_max:
            raise ValueError("token IDs must be nonnegative and ordered")
        if self.arrival not in {"closed", "uniform", "poisson", "bursty", "trace"}:
            raise ValueError("unsupported arrival mode")
        if self.arrival == "trace" and self.trace is None:
            raise ValueError("trace arrival requires a trace file")
        if self.arrival in {"uniform", "poisson", "bursty"}:
            positive("request rate", self.request_rate)
        elif self.request_rate is not None:
            raise ValueError("request rate is defined only for uniform, poisson, or bursty arrivals")
        for name in ("slo_ttft_ms", "slo_tpot_ms", "slo_e2e_ms"):
            value = getattr(self, name)
            if value is not None:
                positive(name, value)


def positive(name, value):
    if value is None or not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
