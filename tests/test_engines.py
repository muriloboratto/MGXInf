from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import signal
import socket
from threading import Thread
from time import perf_counter

import pytest

from mgxinf.config import EngineConfig
from mgxinf.core import Request
from mgxinf.engines import EngineError, create_engine, engine_matrix, register_engine
from mgxinf.engines import MockEngine


@pytest.fixture
def serving_api():
    records = {"version": "0.11.0", "mode": "valid", "posts": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            payload = {
                "/openai/health": {},
                "/openai/v1/models": {"data": [{"id": "test-model"}]},
                "/openai/version": {"version": records["version"]},
            }.get(self.path)
            if payload is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

        def do_POST(self):
            if self.path != "/openai/v1/completions":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            records["posts"].append((body, self.headers.get("Authorization")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.end_headers()
            first = {"choices": [{"index": 0, "text": "", "finish_reason": None}]}
            last = {"choices": [{"index": 0, "text": "ab", "finish_reason": "stop"}]}
            if records["version"].startswith("0.8.5"):
                first["usage"] = {"prompt_tokens": 3, "completion_tokens": 1}
                last["usage"] = {
                    "prompt_tokens": 3,
                    "completion_tokens": 0 if records["mode"] == "decreasing" else 3,
                }
            else:
                first["choices"][0]["token_ids"] = [100]
                last["choices"][0]["token_ids"] = [101, 102]
            final = {
                "choices": [],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4 if records["mode"] == "mismatch" else 3},
            }
            self.wfile.write(b": keep-alive\r\n\r\n")
            for event in (first, last, final):
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.flush()
            if records["mode"] != "truncated":
                self.wfile.write(b"data: [DONE]\n\n")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/openai", records
        finally:
            server.shutdown()
            thread.join()


def _attach(endpoint, log_path, model="test-model"):
    engine = create_engine("vllm")
    engine.initialize(EngineConfig(model=model, endpoint=endpoint), log_path)
    engine.start_server()
    return engine


@pytest.mark.parametrize(
    ("version", "timing_source"),
    [("0.11.0", "client_sse_token_ids"), ("0.8.5.post1", "client_sse_cumulative_usage")],
)
def test_attached_vllm_uses_its_streaming_protocol(serving_api, tmp_path, monkeypatch, version, timing_source):
    endpoint, records = serving_api
    records["version"] = version
    monkeypatch.setenv("VLLM_API_KEY", "local-fixture-key")
    engine = _attach(endpoint, tmp_path / "execution.log")
    try:
        engine.wait_until_ready()
        started = perf_counter()
        generation = engine.generate(Request("req", (1, 2, 3), 8))
        assert generation.prompt_tokens == 3
        assert generation.output_tokens == 3
        assert generation.finish_reason == "stop"
        assert generation.timing_source == timing_source
        assert [count for _, count in generation.token_chunks] == [1, 2]
        received = [timestamp for timestamp, _ in generation.token_chunks]
        assert started <= received[0] <= received[1] <= perf_counter()
        assert engine.collect_metrics() == {
            "mode": "attached",
            "version": version,
            "startup_to_ready_s": None,
            "model_load_s": None,
            "token_accounting": "cumulative-usage" if version.startswith("0.8.5") else "token-ids",
        }
        payload, authorization = records["posts"][0]
        assert authorization == "Bearer local-fixture-key"
        assert payload["prompt"] == [1, 2, 3]
        assert payload["max_tokens"] == 8
        assert payload["add_special_tokens"] is False
        assert payload["stream_options"]["include_usage"] is True
        if version.startswith("0.8.5"):
            assert payload["stream_options"]["continuous_usage_stats"] is True
            assert "return_token_ids" not in payload
        else:
            assert payload["return_token_ids"] is True
    finally:
        engine.shutdown()

    other_client = _attach(endpoint, tmp_path / "other.log")
    try:
        other_client.wait_until_ready()
    finally:
        other_client.shutdown()


@pytest.mark.parametrize(
    ("version", "mode", "code"),
    [
        ("0.11.0", "mismatch", "invalid_response"),
        ("0.11.0", "truncated", "incomplete_stream"),
        ("0.8.5", "decreasing", "invalid_response"),
    ],
)
def test_stream_integrity_failures(serving_api, tmp_path, version, mode, code):
    endpoint, records = serving_api
    records.update(version=version, mode=mode)
    engine = _attach(endpoint, tmp_path / "execution.log")
    try:
        engine.wait_until_ready()
        with pytest.raises(EngineError) as error:
            engine.generate(Request("req", "short test text", 8))
        assert error.value.code == code
    finally:
        engine.shutdown()


def test_attached_vllm_rejects_model_mismatch(serving_api, tmp_path):
    endpoint, _ = serving_api
    engine = _attach(endpoint, tmp_path / "execution.log", model="missing-model")
    try:
        with pytest.raises(EngineError) as error:
            engine.wait_until_ready()
        assert error.value.code == "model_mismatch"
    finally:
        engine.shutdown()


def _fake_vllm(tmp_path, monkeypatch, version, launch_lines):
    executable = tmp_path / "vllm"
    executable.write_text(
        f'#!/bin/sh\nif [ "$1" = "--version" ]; then\n  echo {version}\n  exit 0\nfi\n{launch_lines}\n',
        encoding="utf-8",
    )
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.mark.parametrize(
    ("version", "logging_flag"),
    [("0.11.0", "--no-enable-log-requests"), ("0.8.5", "--disable-log-requests")],
)
def test_managed_vllm_logs_startup_failure(tmp_path, monkeypatch, version, logging_flag):
    port = _fake_vllm(tmp_path, monkeypatch, version, 'echo "$@"\necho "engine initialization failure" >&2\nexit 17')
    log = tmp_path / "execution.log"
    config = EngineConfig(
        model="test-model", parallelism="TP", tensor_parallel_size=2, gpus=2, port=port,
        startup_timeout=3, precision="fp16", enforce_eager=True,
    )
    engine = create_engine("vllm")
    engine.initialize(config, log)
    try:
        engine.start_server()
        with pytest.raises(EngineError, match="status 17") as error:
            engine.wait_until_ready()
        assert error.value.code == "engine_startup_failed"
        diagnostics = log.read_text(encoding="utf-8")
        assert "engine initialization failure" in diagnostics
        assert logging_flag in diagnostics
        assert "--tensor-parallel-size 2 --dtype float16" in diagnostics
        assert "--distributed-executor-backend mp" in diagnostics
        assert "--enforce-eager" in diagnostics
    finally:
        engine.shutdown()


def test_managed_vllm_stops_its_process(tmp_path, monkeypatch):
    port = _fake_vllm(tmp_path, monkeypatch, "0.11.0", "exec /bin/sleep 30")
    engine = create_engine("vllm")
    engine.initialize(EngineConfig(model="test-model", port=port), tmp_path / "execution.log")
    engine.start_server()
    process = engine._process
    try:
        assert process is not None and process.poll() is None
    finally:
        engine.shutdown()
    assert process.poll() is not None
    engine.shutdown()


def test_shutdown_tolerates_permission_error_on_reaped_process(monkeypatch):
    class Process:
        pid = 123
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout):
            assert self.returncode == 0

    process = Process()
    signals = []

    def killpg(pid, sig):
        assert pid == process.pid
        signals.append(sig)
        if sig == 0:
            if signals.count(0) == 2:
                process.returncode = 0
            raise PermissionError

    monkeypatch.setattr(os, "killpg", killpg)
    engine = create_engine("vllm")
    engine._process = process
    engine.shutdown()
    assert signals == [signal.SIGTERM, 0, 0]


def test_ready_server_has_time_to_stop_its_workers_before_group_cleanup(monkeypatch):
    events = []

    class Process:
        pid = 123

        def poll(self):
            return None

        def terminate(self):
            events.append("server SIGTERM")

        def wait(self, timeout):
            events.append(f"wait {timeout}s")

    def killpg(pid, sig):
        assert (pid, sig) == (Process.pid, signal.SIGTERM)
        events.append("group SIGTERM")
        raise ProcessLookupError

    monkeypatch.setattr(os, "killpg", killpg)
    engine = create_engine("vllm")
    engine._process = Process()
    engine._ready = True
    engine.shutdown()
    assert events == ["server SIGTERM", "wait 8s", "group SIGTERM", "wait 5s"]


def test_engines_report_honest_capabilities():
    matrix = engine_matrix()
    assert matrix["vllm"]["capabilities"]["parallelism"] == ("SINGLE", "TP")
    assert matrix["vllm"]["capabilities"]["multi_node"] is False
    assert matrix["mock"]["evidence"] == "synthetic"
    assert matrix["sglang"]["status"] == "planned"
    with pytest.raises(EngineError, match="planned"):
        create_engine("sglang")
    with pytest.raises(EngineError, match="Unknown engine"):
        create_engine("auto")
    with pytest.raises(ValueError, match="already registered"):
        register_engine("mock", MockEngine)


def test_mock_evidence_and_invalid_vllm_configuration(tmp_path):
    log_path = tmp_path / "execution.log"
    config = EngineConfig(model="test-fixture", engine="mock")
    engine = create_engine("mock")
    engine.initialize(config, log_path)
    engine.start_server()
    try:
        generation = engine.generate(Request("req", "mock prompt", 2))
        assert engine.evidence == generation.timing_source == "synthetic"
        assert (generation.prompt_tokens, generation.output_tokens) == (2, 2)
    finally:
        engine.shutdown()

    with pytest.raises((ValueError, EngineError)):
        create_engine("vllm").initialize(replace(config, engine="vllm", nodes=2), log_path)
