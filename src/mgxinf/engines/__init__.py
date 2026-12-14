"""Backend registration and capability discovery."""

from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from .base import EngineCapabilities, EngineError, InferenceEngine
from .mock import MockEngine
from .vllm import VLLMEngine

__all__ = [
    "EngineCapabilities",
    "EngineError",
    "InferenceEngine",
    "MockEngine",
    "VLLMEngine",
    "create_engine",
    "engine_matrix",
    "register_engine",
]

_REGISTRY: dict[str, Callable[[], InferenceEngine]] = {
    "mock": MockEngine,
    "vllm": VLLMEngine,
}
_PLANNED = {"sglang", "tensorrt-llm", "tensorrt_llm"}


def register_engine(name: str, factory: Callable[[], InferenceEngine]) -> None:
    """Register a backend factory under a new name."""
    key = name.strip().lower()
    if not key or key in _REGISTRY:
        raise ValueError(f"Engine name is empty or already registered: {name!r}")
    _REGISTRY[key] = factory


def create_engine(name: str) -> InferenceEngine:
    """Instantiate a registered backend without substituting another one."""
    key = name.strip().lower()
    if key in _REGISTRY:
        return _REGISTRY[key]()
    if key in _PLANNED:
        raise EngineError(f"Engine {name!r} is planned and unavailable.", code="unsupported_engine")
    raise EngineError(
        f"Unknown engine {name!r}. Available engines: {', '.join(sorted(_REGISTRY))}.",
        code="unsupported_engine",
    )


def engine_matrix() -> dict[str, dict[str, Any]]:
    """Return registered backends and explicitly planned integrations."""
    matrix: dict[str, dict[str, Any]] = {
        name: {"status": "planned", "capabilities": None, "evidence": None}
        for name in sorted(_PLANNED - {"tensorrt_llm"})
    }
    for name, factory in sorted(_REGISTRY.items()):
        engine = factory()
        matrix[name] = {
            "status": "test_only" if engine.evidence == "synthetic" else "implemented",
            "capabilities": asdict(engine.capabilities),
            "evidence": engine.evidence,
        }
    return matrix
