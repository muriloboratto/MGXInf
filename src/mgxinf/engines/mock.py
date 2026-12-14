"""Synthetic backend for CPU-only functional verification."""

from pathlib import Path
from time import perf_counter
from typing import Any

from mgxinf.config import EngineConfig
from mgxinf.core import Generation, Request

from .base import EngineCapabilities, EngineError, InferenceEngine


class MockEngine(InferenceEngine):
    evidence = "synthetic"
    capabilities = EngineCapabilities(
        parallelism=("SINGLE",),
        precisions=("auto", "fp32", "fp16", "bf16"),
        managed_server=False,
        attached_server=False,
        token_id_streaming=False,
    )

    def __init__(self) -> None:
        self._active = False

    def initialize(self, config: EngineConfig, log_path: Path) -> None:
        if config.endpoint is not None or config.nodes != 1 or config.tensor_parallel_size != 1:
            raise EngineError("The mock engine is a local CPU-only test fixture.", code="unsupported_configuration")

    def start_server(self) -> None:
        self._active = True

    def wait_until_ready(self) -> None:
        if not self._active:
            raise EngineError("The mock engine has not started.", code="engine_not_ready")

    def generate(self, request: Request) -> Generation:
        self.wait_until_ready()
        prompt_tokens = len(request.prompt.split()) if isinstance(request.prompt, str) else len(request.prompt)
        first_chunk = ((perf_counter(), 1),)
        remaining = request.max_tokens - 1
        chunks = first_chunk + ((perf_counter(), remaining),) if remaining else first_chunk
        return Generation(prompt_tokens, request.max_tokens, chunks, "length", "synthetic")

    def collect_metrics(self) -> dict[str, Any]:
        return {"mode": "synthetic", "startup_to_ready_s": None, "model_load_s": None}

    def shutdown(self) -> None:
        self._active = False
