"""Data exchanged between the workload scheduler and an inference engine."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    id: str
    prompt: str | tuple[int, ...]
    max_tokens: int
    arrival_offset_s: float = 0.0


@dataclass(frozen=True)
class Generation:
    prompt_tokens: int | None
    output_tokens: int | None
    token_chunks: tuple[tuple[float, int], ...] = ()
    finish_reason: str | None = None
    timing_source: str | None = None
