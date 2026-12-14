"""Exercise the normal benchmark entry point and artifact schema."""

import csv
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def invoke(*args):
    return subprocess.run(
        [sys.executable, str(ROOT / "benchmark.py"), *map(str, args)],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )


def test_synthetic_cli_artifacts_are_versioned_and_isolated(tmp_path):
    args = (
        "--config", ROOT / "configs/experiments/synthetic-smoke.json",
        "--num-requests", "3", "--output", tmp_path,
    )
    first = invoke(*args)
    assert first.returncode == 0, first.stderr
    second = invoke("benchmark", *args)
    assert second.returncode == 0, second.stderr

    reports = sorted(tmp_path.rglob("benchmark-results.json"))
    assert len(reports) == 2
    ids = set()
    for path in reports:
        report = json.loads(path.read_text())
        ids.add(report["run_id"])
        assert report["run_id"] == path.parent.name
        assert report["schema_version"] == "1.0"
        assert report["evidence"] == "synthetic"
        assert report["summary"]["successful_requests"] == 6
        config = json.loads(path.with_name("experiment-config.json").read_text())
        assert config["workload"]["num_requests"] == 3
        with path.with_name("benchmark-results.csv").open() as handle:
            assert next(csv.DictReader(handle))["evidence"] == "synthetic"
        rows = [json.loads(line) for line in path.with_name("request-metrics.jsonl").read_text().splitlines()]
        assert len(rows) == 6
        assert all(row["evidence"] == "synthetic" and "prompt" not in row for row in rows)
        assert path.with_name("topology-profile.json").exists()
        assert "MGXINF_BENCHMARK_RESULT" in path.with_name("execution.log").read_text()
    assert len(ids) == 2


def test_invalid_parallelism_fails_before_creating_output(tmp_path):
    result = invoke("--model", "smoke", "--engine", "mock", "--gpus", "2", "--output", tmp_path)
    assert result.returncode == 2
    assert "SINGLE requires" in result.stderr
    assert not list(tmp_path.iterdir())


def test_missing_trace_fails_before_engine_start(tmp_path):
    path = tmp_path / "missing.jsonl"
    result = invoke("--model", "smoke", "--trace", path, "--output", tmp_path)
    assert result.returncode != 0
    assert "missing.jsonl" in result.stderr
    assert not list(tmp_path.iterdir())


def test_endpoint_credentials_are_not_accepted_or_printed(tmp_path):
    result = invoke("--model", "smoke", "--endpoint", "http://user:secret@example.invalid",
                    "--output", tmp_path)
    assert result.returncode == 2
    assert "credentials" in result.stderr
    assert "secret" not in result.stderr
    assert not list(tmp_path.iterdir())


def test_installed_source_interfaces_and_precedence(tmp_path):
    import shutil

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    for folder in ("src", "scripts", "configs"):
        shutil.copytree(ROOT / folder, checkout / folder, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    for name in ("mgxinf", "benchmark.py"):
        shutil.copy2(ROOT / name, checkout / name)

    state = checkout / ".mgxinf"
    state.mkdir()
    (state / "runtime-python").write_text(sys.executable + "\n")
    shutil.copyfile(checkout / "configs/experiments/quick.json", state / "defaults.json")
    model = checkout / "models/Qwen2.5-0.5B-Instruct"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    (state / "models.json").write_text(json.dumps({"qwen-0.5b": {"path": str(model)}}))

    def run(entry, *arguments):
        return subprocess.run([*entry, "benchmark", "--print-config", *arguments],
                              cwd=checkout, capture_output=True, text=True, timeout=30)

    quick_entry = ["./mgxinf"]
    advanced_entry = [sys.executable, "benchmark.py"]
    quick = run(quick_entry)
    advanced = run(advanced_entry, "--model", "models/Qwen2.5-0.5B-Instruct", "--precision", "fp16",
                   "--parallelism", "SINGLE", "--gpus", "1", "--nodes", "1", "--max-model-len", "512",
                   "--input-length", "128", "--output-length", "32", "--concurrency", "2",
                   "--num-requests", "8", "--warmup", "1", "--repeats", "1",
                   "--gpu-memory-utilization", "0.8", "--enforce-eager", "--output", "results/")
    assert quick.returncode == advanced.returncode == 0, (quick.stderr, advanced.stderr)
    benchmark_config = json.loads(quick.stdout)
    advanced_config = json.loads(advanced.stdout)
    for config in (benchmark_config, advanced_config):
        assert config["engine"].pop("port") > 0
    assert benchmark_config == advanced_config
    assert benchmark_config["engine"]["model"] == str(model.resolve())

    selected = checkout / "override.json"
    selected.write_text(json.dumps({"engine": {"precision": "bf16"}, "workload": {"concurrency": 3}}))
    result = run(quick_entry, "--config", selected, "--concurrency", "4", "--model", "qwen-0.5b")
    assert result.returncode == 0, result.stderr
    effective = json.loads(result.stdout)
    assert effective["engine"]["precision"] == "bf16"
    assert effective["engine"]["gpu_memory_utilization"] == 0.8
    assert effective["workload"]["concurrency"] == 4
    missing = run(advanced_entry, "--model", checkout / "missing")
    assert missing.returncode == 2 and "Local checkpoint" in missing.stderr


def test_login_preflight_blocks_even_if_gpus_are_visible(monkeypatch):
    import pytest
    from mgxinf.config import EngineConfig
    from mgxinf import site

    monkeypatch.setattr(site, "host", lambda: "sdumont18")
    assert site.detect_system() == "sdumont-v100"
    with pytest.raises(RuntimeError, match="BLOCKED"):
        site.gpu_preflight(EngineConfig(model="checkpoint"), ())
