"""Engine contract for online inference benchmarks."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mgxinf.config import EngineConfig
from mgxinf.core import Generation, Request


class EngineError(RuntimeError):
    """An actionable engine failure with a stable diagnostic code."""

    def __init__(self, message: str, *, code: str = "engine_error") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class EngineCapabilities:
    parallelism: tuple[str, ...]
    precisions: tuple[str, ...]
    managed_server: bool
    attached_server: bool
    token_id_streaming: bool
    multi_node: bool = False
    cumulative_token_count_streaming: bool = False


class InferenceEngine(ABC):
    capabilities: EngineCapabilities
    evidence: str

    @abstractmethod
    def initialize(self, config: EngineConfig, log_path: Path) -> None: ...

    @abstractmethod
    def start_server(self) -> None: ...

    @abstractmethod
    def wait_until_ready(self) -> None: ...

    @abstractmethod
    def generate(self, request: Request) -> Generation: ...

    @abstractmethod
    def collect_metrics(self) -> dict[str, Any]: ...

    @abstractmethod
    def shutdown(self) -> None: ...
