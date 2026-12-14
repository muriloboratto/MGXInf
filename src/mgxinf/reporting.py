"""Versioned benchmark artifacts and bounded local environment observations."""

from dataclasses import asdict
from datetime import datetime, timezone
import csv
import json
import os
from pathlib import Path
import platform
import re
import subprocess
from uuid import uuid4

from . import __version__


SCHEMA_VERSION = "1.0"
SLURM_KEYS = (
    "SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_NUM_NODES",
    "SLURM_CPUS_PER_TASK", "SLURM_GPUS_ON_NODE",
)


def json_path(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def safe_component(value):
    stem = re.sub(r"[^a-zA-Z0-9_.-]+", "_", value).strip("._-")
    return stem[:120] or "unknown"


def create_run(root, system, engine, workload):
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%S%fZ}-{uuid4().hex[:12]}"
    lengths = f"i{workload.input_length}-o{workload.output_length}-c{workload.concurrency}"
    label = "trace" if workload.trace else lengths
    parts = (system, engine.model, engine.engine, engine.precision,
             f"{engine.gpus}gpu", engine.parallelism, f"{workload.arrival}-{label}")
    directory = root.joinpath(*(safe_component(part) for part in parts), run_id)
    directory.mkdir(parents=True, exist_ok=False)
    return directory, run_id, now.isoformat()


def configuration(system, engine, workload, output=None):
    fields = asdict(workload)
    fields["trace"] = str(workload.trace) if workload.trace is not None else None
    return {"schema_version": SCHEMA_VERSION, "system": system,
            "engine": asdict(engine), "workload": fields,
            **({"output": str(output)} if output is not None else {})}


def probe(*command):
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, errors="replace",
            timeout=5, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def profiles(evidence, engine_config):
    gpu_output = probe(
        "nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    )
    gpus = []
    if gpu_output is not None:
        for row in csv.reader(gpu_output.splitlines(), skipinitialspace=True):
            if len(row) == 4:
                index, name, memory, driver = row
                gpus.append({"index": index, "name": name, "memory_mib": memory, "driver": driver})
    scope = "client" if engine_config.endpoint else "benchmark_host"
    metadata = {"schema_version": SCHEMA_VERSION, "scope": scope, "evidence": evidence}
    return {
        "hardware-profile.json": {
            **metadata, "host": platform.node(), "architecture": platform.machine(),
            "logical_cpus": os.cpu_count(), "nvidia_smi_gpus": gpus,
            "gpu_inventory_available": gpu_output is not None,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "slurm": {key: os.environ[key] for key in SLURM_KEYS if key in os.environ},
        },
        "software-profile.json": {
            **metadata, "mgxinf_version": __version__, "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "topology-profile.json": {
            **metadata, "nvidia_smi_topology": probe("nvidia-smi", "topo", "-m"),
        },
    }


def flatten(fields, parent=""):
    for key, value in fields.items():
        name = f"{parent}.{key}" if parent else key
        if isinstance(value, dict):
            yield from flatten(value, name)
        else:
            yield name, value


def export(directory: Path, report: dict):
    with (directory / "request-metrics.jsonl").open("x", encoding="utf-8") as handle:
        for request in report["requests"]:
            handle.write(json.dumps({"evidence": report["evidence"], **request}, allow_nan=False) + "\n")
    row = dict(flatten(report["summary"]))
    row.update(run_id=report["run_id"], schema_version=SCHEMA_VERSION, evidence=report["evidence"])
    with (directory / "benchmark-results.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    json_path(directory / "benchmark-results.json", {k: v for k, v in report.items() if k != "requests"})
