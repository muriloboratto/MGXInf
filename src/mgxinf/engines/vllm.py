"""Managed and attached vLLM adapters using the public online serving API."""

from collections.abc import Iterator
from contextlib import closing
from http import client
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
from time import perf_counter, sleep
from typing import Any
from urllib.parse import urlsplit

from mgxinf.config import EngineConfig
from mgxinf.core import Generation, Request

from .base import EngineCapabilities, EngineError, InferenceEngine


_DTYPES = {"auto": "auto", "fp16": "float16", "bf16": "bfloat16", "fp32": "float32"}
_TIMING_SOURCE = "client_sse_token_ids"
_LEGACY_TIMING_SOURCE = "client_sse_cumulative_usage"
_LEGACY_VERSION = re.compile(r"^0\.8\.5(?:$|[+.])")


def _is_legacy(version: str | None) -> bool:
    return isinstance(version, str) and _LEGACY_VERSION.match(version) is not None


def _installed_version(executable: str, timeout: float) -> str:
    if Path(executable).parent.resolve() == Path(sys.executable).parent.resolve():
        try:
            return metadata.version("vllm")
        except metadata.PackageNotFoundError:
            pass
    try:
        command = subprocess.run(
            [executable, "--version"], capture_output=True, text=True, check=True, timeout=min(timeout, 30)
        )
    except (OSError, subprocess.SubprocessError) as exc:
        detail = (getattr(exc, "stderr", None) or str(exc)).strip()[-500:]
        raise EngineError(f"Unable to identify the installed vLLM version. {detail}", code="version_check_failed") from exc
    for line in reversed(command.stdout.splitlines()):
        if re.fullmatch(r"\d+\.\d+\.\d+[\w.+-]*", line.strip()):
            return line.strip()
    raise EngineError("The vLLM executable did not report a version.", code="version_check_failed")


def _signal_process_group(process: subprocess.Popen[bytes], sig: int) -> bool:
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        return False
    except PermissionError as exc:
        if process.poll() is not None:
            return False
        if sig == 0:
            # macOS can reject a group probe while the child is exiting.
            # Keep waiting for the child in this case.
            return True
        try:
            process.wait(timeout=0.1)
        except subprocess.TimeoutExpired:
            raise EngineError(
                "Permission denied while stopping the vLLM process group.", code="engine_shutdown_failed"
            ) from exc
        return False
    return True


def _events(response: client.HTTPResponse, sock: socket.socket, deadline: float) -> Iterator[tuple[float, bytes]]:
    """Read complete SSE data events and retain their client receipt times."""
    lines = []
    while True:
        sock.settimeout(_remaining(deadline))
        line = response.readline()
        if not line:
            return
        line = line.rstrip(b"\r\n")
        if not line and lines:
            yield perf_counter(), b"\n".join(lines)
            lines.clear()
        elif line == b"data" or line.startswith(b"data:"):
            lines.append(line.partition(b":")[2].removeprefix(b" "))


def _remaining(deadline: float) -> float:
    remaining = deadline - perf_counter()
    if remaining <= 0:
        raise TimeoutError
    return remaining


def _decode_object(data: bytes) -> dict[str, Any]:
    try:
        payload = json.loads(data)
    except (ValueError, UnicodeError) as exc:
        raise EngineError("vLLM returned invalid JSON.", code="invalid_response") from exc
    if not isinstance(payload, dict):
        raise EngineError("vLLM returned a JSON value without fields.", code="invalid_response")
    return payload


def _legacy_token_delta(event: dict[str, Any], previous_total: int) -> int:
    usage = event.get("usage")
    total = usage.get("completion_tokens") if isinstance(usage, dict) else None
    if type(total) is not int or total < previous_total:
        raise EngineError("vLLM returned missing or decreasing cumulative token usage.", code="invalid_response")
    return total - previous_total


def _token_id_count(choice: dict[str, Any]) -> int:
    token_ids = choice.get("token_ids")
    if token_ids is None:
        return 0
    if not isinstance(token_ids, list) or any(type(token_id) is not int for token_id in token_ids):
        raise EngineError("vLLM returned invalid output token IDs.", code="invalid_response")
    return len(token_ids)


def _parse_generation(
    events: Iterator[tuple[float, bytes]], request: Request, *, legacy: bool = False
) -> Generation:
    chunks = []
    usage = None
    finish_reason = None
    observed_tokens = 0
    for received_at, data in events:
        if data == b"[DONE]":
            break
        event = _decode_object(data)
        if "error" in event:
            raise EngineError("vLLM reported an error in the completion stream. Check the server log.", code="generation_failed")
        choices = event.get("choices")
        if choices and isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict):
            choice = choices[0]
            count = _legacy_token_delta(event, observed_tokens) if legacy else _token_id_count(choice)
            if count:
                chunks.append((received_at, count))
                observed_tokens += count
            if choice.get("finish_reason") is not None:
                finish_reason = choice["finish_reason"]
        elif choices == []:
            usage = event.get("usage")
        else:
            raise EngineError("vLLM returned an unexpected number of completion choices.", code="invalid_response")
    else:
        raise EngineError("vLLM closed the completion stream before [DONE].", code="incomplete_stream")

    if not isinstance(usage, dict):
        raise EngineError("vLLM omitted final streaming usage.", code="invalid_response")
    prompt_tokens = usage.get("prompt_tokens")
    output_tokens = usage.get("completion_tokens")
    if type(prompt_tokens) is not int or prompt_tokens < 0 or type(output_tokens) is not int or output_tokens < 0:
        raise EngineError("vLLM returned invalid streaming usage counts.", code="invalid_response")
    if output_tokens != observed_tokens:
        raise EngineError(
            "vLLM final usage does not match the tokens observed in the streaming events.",
            code="invalid_response",
        )
    if output_tokens > request.max_tokens:
        raise EngineError("vLLM exceeded the requested maximum output length.", code="invalid_response")
    if isinstance(request.prompt, tuple) and prompt_tokens != len(request.prompt):
        raise EngineError("vLLM changed the length of the supplied input token IDs.", code="invalid_response")
    if finish_reason not in (None, "stop", "length") or (finish_reason is None and output_tokens):
        raise EngineError("vLLM did not report successful completion.", code="generation_failed")
    timing_source = _LEGACY_TIMING_SOURCE if legacy else _TIMING_SOURCE
    return Generation(prompt_tokens, output_tokens, tuple(chunks), finish_reason, timing_source)


class VLLMEngine(InferenceEngine):
    evidence = "measured"
    capabilities = EngineCapabilities(
        parallelism=("SINGLE", "TP"),
        precisions=tuple(_DTYPES),
        managed_server=True,
        attached_server=True,
        token_id_streaming=True,
        cumulative_token_count_streaming=True,
    )

    def __init__(self) -> None:
        self._process: subprocess.Popen[bytes] | None = None
        self._launch_time: float | None = None
        self._config: EngineConfig | None = None
        self._ready = False
        self._metadata: dict[str, Any] = {}

    def initialize(self, config: EngineConfig, log_path: Path) -> None:
        if self._launch_time is not None:
            raise EngineError("Shut down the active vLLM session before reinitializing.", code="engine_active")
        if config.precision.lower() not in _DTYPES:
            raise EngineError(f"Unsupported vLLM precision: {config.precision}.", code="unsupported_configuration")
        if (
            config.nodes != 1
            or config.parallelism.upper() not in self.capabilities.parallelism
            or config.tensor_parallel_size != config.gpus
            or (config.parallelism.upper() == "SINGLE" and config.gpus != 1)
        ):
            raise EngineError("vLLM supports SINGLE and TP on one node in Phase 1.", code="unsupported_configuration")

        connect_host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(config.host, config.host)
        if ":" in connect_host and not connect_host.startswith("["):
            connect_host = f"[{connect_host}]"
        try:
            endpoint = urlsplit(config.endpoint or f"http://{connect_host}:{config.port}")
            _ = endpoint.port
        except ValueError as exc:
            raise EngineError("Invalid vLLM endpoint or port.", code="invalid_endpoint") from exc
        if (
            endpoint.scheme not in ("http", "https")
            or not endpoint.hostname
            or endpoint.username is not None
            or endpoint.query
            or endpoint.fragment
        ):
            raise EngineError("Use an HTTP(S) base URL and supply credentials through VLLM_API_KEY.", code="invalid_endpoint")
        self._config = config
        self._endpoint = endpoint
        self._api_key = os.environ.get("VLLM_API_KEY")
        self._model = config.served_model or config.model
        self._log_path = log_path
        self._metadata = {
            "mode": "attached" if config.endpoint else "managed",
            "version": None,
            "startup_to_ready_s": None,
            "model_load_s": None,
        }

    def _require_config(self) -> EngineConfig:
        if self._config is None:
            raise EngineError("Initialize the vLLM engine first.", code="engine_not_initialized")
        return self._config

    def _connection(self, timeout: float) -> client.HTTPConnection:
        kind = client.HTTPSConnection if self._endpoint.scheme == "https" else client.HTTPConnection
        return kind(self._endpoint.hostname, self._endpoint.port, timeout=timeout)

    def _path(self, suffix: str) -> str:
        return self._endpoint.path.rstrip("/") + suffix

    def _headers(self) -> dict[str, str]:
        if self._api_key:
            return {"Authorization": f"Bearer {self._api_key}"}
        return {}

    def _get(self, suffix: str, deadline: float) -> tuple[int, bytes]:
        with closing(self._connection(_remaining(deadline))) as connection:
            connection.request("GET", self._path(suffix), headers=self._headers())
            with connection.getresponse() as response:
                return response.status, response.read()

    def _command(self, executable: str, config: EngineConfig, version: str) -> list[str]:
        command = [
            executable,
            "serve",
            config.model,
            "--host", config.host,
            "--port", str(config.port),
            "--tensor-parallel-size", str(config.tensor_parallel_size),
            "--dtype", _DTYPES[config.precision.lower()],
            "--gpu-memory-utilization", str(config.gpu_memory_utilization),
            "--generation-config", "vllm",
            "--disable-log-requests" if _is_legacy(version) else "--no-enable-log-requests",
        ]
        if config.tensor_parallel_size > 1:
            command.extend(("--distributed-executor-backend", "mp"))
        if config.served_model:
            command.extend(("--served-model-name", config.served_model))
        if config.max_model_len is not None:
            command.extend(("--max-model-len", str(config.max_model_len)))
        if config.enforce_eager:
            command.append("--enforce-eager")
        return command

    def start_server(self) -> None:
        config = self._require_config()
        if self._launch_time is not None:
            raise EngineError("vLLM has already started.", code="engine_active")
        if config.endpoint:
            self._launch_time = perf_counter()
            return
        executable = shutil.which("vllm")
        if executable is None:
            raise EngineError(
                "The vllm executable is unavailable. Install vLLM in the serving environment or use an attached endpoint.",
                code="engine_executable_missing",
            )
        try:
            with closing(self._connection(0.5)) as connection:
                connection.connect()
        except OSError:
            pass
        else:
            raise EngineError(f"Port {config.port} is already in use. Choose a different port.", code="engine_port_in_use")
        version = _installed_version(executable, config.startup_timeout)
        self._metadata["version"] = version
        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("ab") as log:
                self._launch_time = perf_counter()
                self._process = subprocess.Popen(
                    self._command(executable, config, version),
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        except OSError as exc:
            self._launch_time = None
            raise EngineError(f"Unable to launch vLLM; see {self._log_path}.", code="engine_startup_failed") from exc

    def _check_process(self) -> None:
        if self._process is not None and self._process.poll() is not None:
            raise EngineError(
                f"vLLM exited with status {self._process.returncode}; see {self._log_path}.",
                code="engine_startup_failed",
            )

    def wait_until_ready(self) -> None:
        config = self._require_config()
        if self._launch_time is None:
            raise EngineError("Start the vLLM engine first.", code="engine_not_started")
        deadline = self._launch_time + config.startup_timeout
        last_status = None
        while perf_counter() < deadline:
            self._check_process()
            try:
                last_status, _ = self._get("/health", min(deadline, perf_counter() + 1))
            except (OSError, client.HTTPException):
                last_status = None
            if last_status == 200:
                break
            if last_status is not None and 400 <= last_status < 500:
                raise EngineError(f"vLLM health endpoint returned HTTP {last_status}.", code="health_check_failed")
            sleep(min(0.1, max(0, deadline - perf_counter())))
        else:
            self._check_process()
            raise EngineError(
                f"vLLM did not become ready within {config.startup_timeout:g} s (last status: {last_status})."
                + (f" See {self._log_path}." if not config.endpoint else ""),
                code="engine_startup_timeout",
            )

        try:
            status, models_data = self._get("/v1/models", deadline)
            if status != 200:
                raise EngineError(f"vLLM model lookup returned HTTP {status}.", code="model_lookup_failed")
            models = _decode_object(models_data).get("data")
            if not isinstance(models, list) or not any(
                isinstance(model, dict) and model.get("id") == self._model for model in models
            ):
                raise EngineError(
                    f"The vLLM endpoint does not serve {self._model!r}. Set --served-model to an advertised name.",
                    code="model_mismatch",
                )
        except (OSError, client.HTTPException) as exc:
            raise EngineError("vLLM model lookup failed.", code="model_lookup_failed") from exc
        try:
            status, version_data = self._get("/version", min(deadline, perf_counter() + 1))
            if status == 200:
                version = _decode_object(version_data).get("version")
                if isinstance(version, str):
                    self._metadata["version"] = version
        except (OSError, client.HTTPException, EngineError):
            pass  # An attached proxy may expose the inference API without version metadata.
        self._check_process()
        accounting = "cumulative-usage" if _is_legacy(self._metadata["version"]) else "token-ids"
        if config.token_accounting not in ("AUTO", accounting):
            raise EngineError(
                f"The vLLM endpoint uses {accounting}, expected {config.token_accounting}.",
                code="incompatible_token_accounting",
            )
        self._metadata["token_accounting"] = accounting
        if not config.endpoint:
            self._metadata["startup_to_ready_s"] = perf_counter() - self._launch_time
        self._ready = True

    def generate(self, request: Request) -> Generation:
        config = self._require_config()
        if not self._ready:
            raise EngineError("vLLM is not ready.", code="engine_not_ready")
        legacy = _is_legacy(self._metadata["version"])
        stream_options = {"include_usage": True}
        payload: dict[str, Any] = {
            "model": self._model,
            "prompt": request.prompt,
            "max_tokens": request.max_tokens,
            "n": 1,
            "temperature": 0,
            "add_special_tokens": False,
            "stream": True,
            "stream_options": stream_options,
        }
        if legacy:
            stream_options["continuous_usage_stats"] = True
        else:
            payload["return_token_ids"] = True
        body = json.dumps(payload).encode()
        headers = {**self._headers(), "Content-Type": "application/json", "Accept": "text/event-stream"}
        deadline = perf_counter() + config.request_timeout
        try:
            with closing(self._connection(config.request_timeout)) as connection:
                connection.connect()
                sock = connection.sock
                if sock is None:
                    raise EngineError("Could not open the vLLM connection.", code="request_failed")
                sock.settimeout(_remaining(deadline))
                connection.request("POST", self._path("/v1/completions"), body=body, headers=headers)
                sock.settimeout(_remaining(deadline))
                with connection.getresponse() as response:
                    if response.status != 200:
                        raise EngineError(
                            f"vLLM completion returned HTTP {response.status} {response.reason}. Check the server log.",
                            code="request_http_error",
                        )
                    content_type = response.headers.get_content_type()
                    if content_type != "text/event-stream":
                        raise EngineError("vLLM returned a non-streaming completion.", code="invalid_response")
                    return _parse_generation(_events(response, sock, deadline), request, legacy=legacy)
        except TimeoutError as exc:
            raise EngineError(f"vLLM request exceeded {config.request_timeout:g} s.", code="request_timeout") from exc
        except (OSError, client.HTTPException) as exc:
            raise EngineError("vLLM request transport failed. Check connectivity and the server log.", code="request_failed") from exc

    def collect_metrics(self) -> dict[str, Any]:
        return dict(self._metadata)

    def shutdown(self) -> None:
        was_ready = self._ready
        self._ready = False
        self._launch_time = None
        process, self._process = self._process, None
        if process is None:
            return

        if was_ready and process.poll() is None:
            # Let the API server stop its engine and workers in its own order.
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                pass

        if not _signal_process_group(process, signal.SIGTERM):
            process.wait(timeout=5)
            return

        deadline = perf_counter() + 5
        while perf_counter() < deadline:
            process.poll()
            if not _signal_process_group(process, 0):
                break
            sleep(0.05)
        else:
            _signal_process_group(process, signal.SIGKILL)
        process.wait(timeout=5)
