<p align="center">
  <img src="img/logo_mgxinf.png" alt="MGXInf — LLM Inference Benchmark for HPC" width="720">
</p>
<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-blue">
  <img alt="Backend vLLM" src="https://img.shields.io/badge/Backend-vLLM-blue">
  <a href="LICENSE"><img alt="BSD 3-Clause" src="https://img.shields.io/badge/License-BSD--3--Clause-green"></a>
</p>

## Overview

MGXInf is a research-oriented framework for reproducible performance characterization of large language model (LLM) inference on GPU-based HPC systems. It provides a simple command-line interface for first-time users and an advanced interface for controlled experimental campaigns. Both interfaces share the same configuration resolver, execution pipeline and result exporters.

- Managed or externally hosted vLLM inference.
- Single-GPU execution and single-node tensor parallelism (TP).
- Configurable models, precision, token lengths, concurrency, arrival patterns and repetitions.
- Request-level latency, token throughput, request throughput and optional SLO metrics.
- Structured JSON, CSV and JSONL artifacts with explicit measured or synthetic provenance.
- Slurm examples and experimental validation on SDumont.

## Getting Started

### 1. Prerequisites

For managed inference, use Linux with a compatible NVIDIA GPU, driver and CUDA runtime, Python 3.10+ (or the supported site runtime), Bash, Git and access to the required packages and model checkpoint. Ensure sufficient disk space for dependencies and model weights. On HPC systems, obtain an authorized GPU allocation before running measured inference.

| Environment | Installer runtime |
| --- | --- |
| Environment 1  / V100 | vLLM 0.8.5, V0 engine, `.venv-vllm085` |
| Other Linux hosts | vLLM 0.11.0, `.venv-mgxinf` |

Check the [installation guide](docs/INSTALL.md) for compatibility details. The Python client can also be used with an independently managed vLLM server.

### 2. Clone and install

```bash
git clone https://github.com/muriloboratto/MGXInf.git
cd MGXInf
bash install.sh
```

If you already have a checkout, enter its root and run `bash install.sh` directly. The installer reuses compatible dependencies and existing model weights, validates or acquires the default Qwen2.5-0.5B-Instruct checkpoint, registers it locally, writes configuration under `.mgxinf/` and runs a synthetic smoke test.

> **Availability:** The project validation report records that the GitHub clone and initial checkpoint download were not verified. Installation was validated in an existing SDumont scratch checkout. If cloning fails, obtain the repository from its maintainer or use an existing checkout.

### 3. Check your installation

```bash
./mgxinf doctor
./mgxinf models
./mgxinf benchmark --print-config
```

These commands inspect the runtime, list registered models and resolve the benchmark configuration without starting managed inference. They can be used on SDumont login nodes.

### 4. Run your first benchmark — Quick Interface

From an authorized compute session with one CUDA-visible GPU, run:

```bash
./mgxinf benchmark
```

The launcher prepares the installed environment, selects the registered model and an available port, and executes the default benchmark. No manual virtual environment activation is required by the source launcher.

| Default experiment | Value |
| --- | --- |
| Model | Qwen2.5-0.5B-Instruct |
| Engine / precision | vLLM / FP16 |
| Parallelism / resources | SINGLE / 1 GPU, 1 node |
| Maximum model length | 512 tokens |
| Input / requested output | 128 / 32 tokens |
| Arrival / concurrency | Closed-loop / 2 |
| Requests / warmup / repeats | 8 / 1 / 1 |
| GPU memory utilization fraction | 0.8 |
| Execution mode | Eager |

Override individual settings without changing the default configuration:

```bash
./mgxinf benchmark --concurrency 4
```

### 5. Run a controlled experiment — Advanced Interface

```bash
python benchmark.py benchmark \
    --model "$PWD/models/Qwen2.5-0.5B-Instruct" \
    --engine vllm \
    --precision fp16 \
    --parallelism SINGLE \
    --gpus 1 \
    --nodes 1 \
    --max-model-len 512 \
    --input-length 128 \
    --output-length 32 \
    --concurrency 2 \
    --num-requests 8 \
    --warmup 1 \
    --repeats 1 \
    --gpu-memory-utilization 0.8 \
    --enforce-eager \
    --output results/
```

If `python` is unavailable, use `python3 benchmark.py` or pass the same flags to `./mgxinf benchmark`. The registered model alias `qwen-0.5b` can also be used. Configuration precedence is CLI flags, explicit `--config` file, installed defaults, then built-in defaults.

### 6. Inspect your results

A successful measured run prints a marker of the following form:

```text
MGXINF_BENCHMARK_RESULT status=ok evidence=measured path=...
```

The path identifies the unique experiment directory. To locate aggregate reports:

```bash
find results/ -type f -name 'benchmark-results.json'
```

| Artifact | Purpose |
| --- | --- |
| `benchmark-results.json` | Versioned aggregate report |
| `benchmark-results.csv` | Flattened summary for analysis |
| `request-metrics.jsonl` | Individual request observations |
| `experiment-config.json` | Experiment configuration for replay |
| `hardware-profile.json` | Available hardware observations |
| `software-profile.json` | Software environment |
| `execution.log`, `engine.log` | Execution and engine diagnostics, where available |

To replay a saved configuration, pass its actual path using `./mgxinf benchmark --config /path/to/experiment-config.json`.

## Running on HPC systems (Slurm)

### Environment 1 — V100 dual-interface validation

From the installed scratch checkout, submit the supplied validation script with an authorized account and partition. The following is the configuration used for the documented training allocation:

```bash
job_id=$(sbatch --parsable --account=treinamento \
    --partition=sequana_gpu_dev --gres=gpu:v100:1 \
    slurm/sdumont/dual-interface.sbatch)

squeue -j "$job_id"
```

After completion, inspect `mgxinf-dual-${job_id}.log` and check accounting:

```bash
sacct -j "$job_id" -X --format=JobID,State,ExitCode,Elapsed,AllocTRES
```

The script runs both interfaces and checks configuration equivalence and token accounting. Adapt the account and partition to your allocation. Do not run managed inference on login nodes.

## Benchmark metrics

| Metric | Unit | Description |
| --- | --- | --- |
| TTFT | ms | Time to first token-bearing stream chunk |
| TPOT | ms/token | Time per output token, when timing coverage permits |
| ITL | ms | Observable inter-token latency |
| End-to-end latency | ms | Arrival to response completion |
| Queue delay | ms | Scheduled arrival to dispatch |
| Token throughput | tokens/s | Input, output and total token rates |
| Request throughput | requests/s | Successful completions per measured second |
| Goodput / SLO attainment | requests/s / % | Requests satisfying configured latency thresholds |

Timing is measured at the client. Stream chunking can limit timing resolution; missing observations are not fabricated. Warmup and readiness are recorded separately from measured workload execution. See the [benchmark methodology](docs/BENCHMARK_METHODOLOGY.md).

## Experimental validation

The documented SDumont I validation (Slurm job `11785357`) used one Tesla V100-SXM2-32GB, vLLM 0.8.5 and Qwen2.5-0.5B-Instruct in FP16.

| Validation | Quick | Advanced |
| --- | ---: | ---: |
| Successful measured requests | 8 | 8 |
| Input tokens | 1,024 | 1,024 |
| Output tokens | 256 | 256 |
| Status | PASS | PASS |

Both interfaces resolved equivalent configurations (excluding dynamically allocated ports) and equivalent token accounting. This is functional validation, not a claim of equal performance. See [dual-interface validation](docs/DUAL_INTERFACE_VALIDATION.md) and [SDumont validation](docs/SDUMONT_VALIDATION.md) for the separate hardware tests, including two-GPU TP smoke testing.

## Development and testing

For CPU regression tests or development of the Python client, use Python 3.10 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest
```

The mock backend is intended for synthetic testing only; its results must not be interpreted as measured GPU inference performance.

## Project structure

```text
MGXInf/
├── img/                  # Project logo
├── mgxinf                # Quick launcher
├── benchmark.py          # Python entry point
├── install.sh            # Managed runtime installer
├── src/mgxinf/           # Benchmark implementation
├── configs/experiments/  # Experiment configurations
├── scripts/              # Runtime and model setup
├── slurm/sdumont/        # HPC job scripts
├── tests/                # Regression tests
├── docs/                 # Technical documentation
└── results/              # Experiment artifacts
```

## Roadmap

| Capability | Status |
| --- | --- |
| Managed and attached vLLM; SINGLE and single-node TP | Implemented |
| Structured reports and synthetic testing | Implemented |
| SGLang, TensorRT-LLM, multi-node and additional parallelism | Planned |
| Topology microbenchmarks and memory capacity preflight | Planned |
| Predictive autotuning and multi-objective optimization | Planned |
| Energy telemetry, scientific visualization and Studio | Planned |

## Documentation

- [Installation and tests](docs/INSTALL.md)
- [CLI reference](docs/CLI_REFERENCE.md)
- [Benchmark methodology](docs/BENCHMARK_METHODOLOGY.md)
- [Architecture and roadmap](docs/ARCHITECTURE.md)
- [MGXBench architecture mapping](docs/MGXBENCH_ARCHITECTURE_MAPPING.md)
- [SDumont validation](docs/SDUMONT_VALIDATION.md)
- [Dual-interface validation](docs/DUAL_INTERFACE_VALIDATION.md)
- [Phase 0 and Phase 1 implementation report](docs/PHASE_1_REPORT.md)

## License

MGXInf is distributed under the [BSD 3-Clause License](LICENSE).

Copyright (c) 2026, Murilo Boratto.
