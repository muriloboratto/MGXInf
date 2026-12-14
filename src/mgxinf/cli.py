"""Command-line orchestration for explicit benchmark runs."""

import argparse
from contextlib import closing
from dataclasses import fields
import json
import logging
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

from . import __version__
from .config import EngineConfig, WorkloadConfig
from .engines import create_engine, engine_matrix
from .models import MODEL_ALIAS, ROOT, STATE, registered_models, resolve_model
from .reporting import SCHEMA_VERSION, configuration, create_run, export, json_path, profiles
from .runner import run_benchmark
from .site import available_port, detect_system, gpu_preflight, login_node
from .workload import build_workload


def parser():
    root = argparse.ArgumentParser(prog="mgxinf", description=__doc__)
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("capabilities", help="show registered and planned backend capabilities")
    commands.add_parser("doctor", help="inspect runtime, model and GPU execution eligibility")
    commands.add_parser("models", help="list locally registered models")
    benchmark = commands.add_parser("benchmark", argument_default=argparse.SUPPRESS)
    benchmark.add_argument("--config", type=Path, help="JSON experiment configuration")
    benchmark.add_argument("--print-config", action="store_true", help="resolve configuration without executing inference")
    benchmark.add_argument("--model", help="model identifier or local checkpoint")
    benchmark.add_argument("--engine", type=str.lower, help="registered backend, defaults to vllm")
    benchmark.add_argument("--parallelism", type=str.upper, choices=("SINGLE", "TP"))
    for key in ("gpus", "nodes", "tensor-parallel-size", "max-model-len"):
        benchmark.add_argument(f"--{key}", type=int)
    benchmark.add_argument("--port", type=lambda value: "AUTO" if value.upper() == "AUTO" else int(value))
    benchmark.add_argument("--token-accounting", choices=("AUTO", "token-ids", "cumulative-usage"))
    benchmark.add_argument("--precision", type=str.lower, choices=("auto", "fp32", "fp16", "bf16"))
    for key in ("endpoint", "served-model"):
        benchmark.add_argument(f"--{key}")
    for key in ("startup-timeout", "request-timeout", "gpu-memory-utilization"):
        benchmark.add_argument(f"--{key}", type=float)
    benchmark.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction)
    for key in ("input-length", "output-length", "min-input-length", "min-output-length",
                "concurrency", "num-requests", "warmup", "repeats", "seed", "token-id-min", "token-id-max"):
        benchmark.add_argument(f"--{key}", type=int)
    benchmark.add_argument("--arrival", choices=("closed", "uniform", "poisson", "bursty", "trace"))
    benchmark.add_argument("--trace", type=Path)
    for key in ("request-rate", "slo-ttft-ms", "slo-tpot-ms", "slo-e2e-ms"):
        benchmark.add_argument(f"--{key}", type=float)
    benchmark.add_argument("--system", help="system name used to organize results")
    benchmark.add_argument("--output", type=Path, help="result root, defaults to results/")
    return root


def read_config(path):
    if path is None:
        return {}
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("configuration must be a JSON object")
    unknown = set(data) - {"schema_version", "system", "engine", "workload", "output"}
    if unknown:
        raise ValueError(f"unknown configuration keys: {', '.join(sorted(unknown))}")
    if data.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise ValueError("unsupported experiment configuration schema")
    for section in ("engine", "workload"):
        if not isinstance(data.get(section, {}), dict):
            raise ValueError(f"configuration section {section} must be an object")
    return data


def options(options_type, installed, selected, args, section):
    names = {field.name for field in fields(options_type)}
    levels = [installed.get(section, {}), selected.get(section, {}), {key: args[key] for key in names & args.keys()}]
    merged = {}
    for level in levels:
        unknown = level.keys() - names
        if unknown:
            raise ValueError(f"unknown {options_type.__name__} keys: {', '.join(sorted(unknown))}")
        merged.update(level)
    return merged, levels


def parse_configs(args):
    installed_path = STATE / "defaults.json"
    installed = read_config(installed_path if installed_path.is_file() else None)
    selected = read_config(args.get("config"))
    engine_fields, engine_levels = options(EngineConfig, installed, selected, args, "engine")
    engine_fields["model"] = resolve_model(engine_fields.get("model", MODEL_ALIAS))
    endpoint = engine_fields.get("endpoint")
    if endpoint is not None:
        engine_fields["endpoint"] = endpoint.rstrip("/").removesuffix("/v1")
    if engine_fields.get("parallelism") == "TP":
        for level in reversed(engine_levels):
            if "gpus" in level or "tensor_parallel_size" in level:
                if "tensor_parallel_size" not in level:
                    engine_fields["tensor_parallel_size"] = level["gpus"]
                if "gpus" not in level:
                    engine_fields["gpus"] = level["tensor_parallel_size"]
                break
    if engine_fields.get("port") == "AUTO":
        engine_fields["port"] = available_port(engine_fields.get("host", "127.0.0.1"))
    workload_fields, _ = options(WorkloadConfig, installed, selected, args, "workload")
    if workload_fields.get("trace") is not None:
        workload_fields["trace"] = Path(workload_fields["trace"])
    system = args.get("system", selected.get("system", installed.get("system", "AUTO")))
    if not isinstance(system, str) or not system.strip():
        raise ValueError("system must be a nonempty name")
    if system.upper() == "AUTO":
        system = detect_system()
    built_in_output = ROOT / installed["output"] if "output" in installed else Path("results")
    root = Path(args.get("output", selected.get("output", built_in_output))).resolve()
    return EngineConfig(**engine_fields), WorkloadConfig(**workload_fields), system, root


def record(logger, event, **data):
    logger.info("%s %s", event, json.dumps(data, allow_nan=False))


def execute(engine_config, workload, system, root):
    requests = build_workload(workload)
    engine = create_engine(engine_config.engine)
    devices = gpu_preflight(engine_config, requests)
    directory, run_id, started_at = create_run(root, system, engine_config, workload)
    result = {
        "schema_version": SCHEMA_VERSION, "run_id": run_id, "started_at": started_at,
        "evidence": engine.evidence, "engine": engine_config.engine, "system": system,
        "summary": {"status": "failed"}, "repeats": [], "requests": [], "warmup_s": None,
    }
    logger = logging.Logger("mgxinf")
    with closing(logging.FileHandler(directory / "execution.log", mode="x", encoding="utf-8")) as handler:
        logger.addHandler(handler)
        record(logger, "MGXINF_PHASE", phase="configured", run_id=run_id, evidence=engine.evidence)
        json_path(directory / "experiment-config.json", configuration(system, engine_config, workload, root))
        inventory = profiles(engine.evidence, engine_config)
        if devices is not None:
            inventory["hardware-profile.json"]["cuda_visible_gpu_preflight"] = devices
        record(logger, "MGXINF_HARDWARE", profile="hardware-profile.json")
        phase = "initialize"
        try:
            engine.initialize(engine_config, directory / "engine.log")
            phase = "startup"
            record(logger, "MGXINF_ENGINE", name=engine_config.engine, phase=phase)
            startup = perf_counter()
            engine.start_server()
            engine.wait_until_ready()
            result["server_ready_s"] = perf_counter() - startup
            result["engine_metrics"] = engine.collect_metrics()
            phase = "benchmark"
            record(logger, "MGXINF_PHASE", phase=phase)
            result.update(run_benchmark(engine, workload, requests=requests))
        except (RuntimeError, ValueError, OSError) as exc:
            result["error"] = {"phase": phase, "type": type(exc).__name__, "message": str(exc)}
            if hasattr(exc, "code"):
                result["error"]["code"] = exc.code
            record(logger, "MGXINF_ERROR", **result["error"])
            print(f"MGXInf {phase}: {exc}", file=sys.stderr)
        finally:
            try:
                engine.shutdown()
            except (RuntimeError, OSError) as exc:
                result["cleanup_error"] = str(exc)
                result["summary"]["status"] = "failed"
                record(logger, "MGXINF_ERROR", phase="shutdown", message=str(exc))
        inventory["software-profile.json"]["engine"] = result.get("engine_metrics")
        for name, profile in inventory.items():
            json_path(directory / name, profile)
        export(directory, result)
        status = result["summary"]["status"]
        record(logger, "MGXINF_BENCHMARK_RESULT", status=status, run_id=run_id, evidence=engine.evidence)
    print(f"MGXINF_BENCHMARK_RESULT status={status} evidence={engine.evidence} path={directory.resolve()}")
    return 0 if status == "ok" else 1


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    command_parser = parser()
    if arguments and arguments[0].startswith("--") and arguments[0] not in {"--help", "--version"}:
        arguments.insert(0, "benchmark")
    args = vars(command_parser.parse_args(arguments))
    if args["command"] == "capabilities":
        print(json.dumps(engine_matrix(), indent=2))
        return 0
    if args["command"] == "models":
        registry = registered_models()
        print(json.dumps(registry, indent=2))
        return 0
    if args["command"] == "doctor":
        try:
            model = resolve_model(MODEL_ALIAS)
        except ValueError:
            model = None
        vllm = shutil.which("vllm")
        blocked = login_node()
        print(json.dumps({
            "system": detect_system(), "python": sys.executable, "vllm": vllm,
            "python_command_in_caller": os.environ.get("MGXINF_CALLER_PYTHON", "unknown"),
            "default_model": model, "installed": (STATE / "runtime-python").is_file(),
            "managed_gpu_execution": "BLOCKED on SDumont login node" if blocked else "checked at benchmark startup",
        }, indent=2))
        if os.environ.get("MGXINF_CALLER_PYTHON") == "missing":
            print("Use ./mgxinf or python3 benchmark.py in a shell without python.", file=sys.stderr)
        return 0 if model and vllm else 1
    try:
        config = parse_configs(args)
    except (AttributeError, OSError, TypeError, ValueError) as exc:
        command_parser.error(str(exc))
    if args.get("print_config"):
        engine, workload, system, output = config
        print(json.dumps(configuration(system, engine, workload, output), indent=2))
        return 0
    try:
        return execute(*config)
    except (RuntimeError, OSError, TypeError, ValueError) as exc:
        print(f"MGXInf: {exc}", file=sys.stderr)
        return 1
