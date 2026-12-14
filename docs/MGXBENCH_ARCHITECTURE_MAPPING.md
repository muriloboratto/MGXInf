# MGXBench architecture mapping for MGXInf

## Reference snapshot

This analysis uses the local MGXBench working tree accompanying `prompt-mgxinf.md`. Its most recent scoped commit was `ba523d1`, and the working tree contained newer local work. The upstream project is [MGXBench](https://github.com/muriloboratto/MGXBench). The local reference represents the implementation inspected here. MGXInf is a sibling project with its own Git history, Python package, configuration and result schema. Its source, execution and tests require no MGXBench checkout.

## Reference architecture and corresponding components

| Concern | MGXBench reference | MGXInf design |
| --- | --- | --- |
| User entry point | `benchmark.py` parses a workload and resource description, dispatches concrete execution or the predictive AUTO path and emits a human summary. | Keep the root `benchmark.py` and an installable CLI backed by the same package entry point. Phase 1 exposes explicit benchmark execution and a capability view. Reserve predictive and profiling commands for their implementation phases. |
| Runtime and process ownership | `build_command` selects the native program, adds application flags and applies `mpirun` or `srun` placement. `configuration/runtime.py` uses deadlines, process-group cleanup and classified diagnostics. | Run one engine server for an explicit Phase 1 local run, or attach to a server owned by the operator. A backend owns its startup, readiness, communication, log and cleanup. Bound client operations and shut down only a server started by MGXInf. |
| Execution backend | `1D-row-block/` and `2D-block-matrix/` implement CUDA GEMM decomposition. `common/` holds memory, arithmetic and communication helpers. `CMakeLists.txt`, `install.sh` and `tools/profile_rank.sh` support native builds and profiling. | Delegate generation and collectives to registered inference engines. A vLLM adapter and a test mock anchor the first release. Add CMake if a later profiling tool or microbenchmark actually needs native code. |
| Workload and repetitions | `configuration/run_campaign.py` enumerates sweeps and scaling studies. The measured runner validates rank/grid divisibility, separates warmups and accepts only correctly identified, numerically validated native outputs. | Model a request as a reproducible specification of input and output limits. Separate request order, arrival scheduling, concurrency and repetitions. Capture actual token usage and completion reason where the backend exposes it. Distinguish workload verification from later scaling campaigns. |
| Inputs and outputs | `configuration/experiment.py` creates unique `runs/<run-id>` directories and records a bounded environment snapshot. `benchmark.py` emits `benchmark.json`, `benchmark.csv`, logs and failure outcomes. `configuration/plot_benchmark.py` groups by environment and reads raw samples from JSON. | Use a validated benchmark config and versioned results. Preserve unique per-run directories and an explicit evidence class. Export JSON, CSV and request-level JSONL where collected. Keep requested and observed settings separate. |
| Predictive autotuner | `autotuning/predictive.py` enumerates calibrated candidates and separates execution, model selection, recovery and feedback. `rank_models` filters candidates by signatures, allocation geometry, memory, deadlines and inputs before ranking. `benchmark.py` dispatches AUTO to this code. | Build candidate generation and selection around engine capability, model identity, GPU and node placement, memory budget and workload. Reserve AUTO until its evidence and fallback contract exists. Store evaluated candidates, rejection reasons and the selected solution. Benchmark a selection only when the user requests measurement. |
| Extrapolation and learning | `estimate` performs interpolation, `_log_log_estimate` fits a log-log power law, `_ridge_fit` applies Ridge regression, and `_physical_fit` uses GEMM-specific cost terms. `_auto_selection` compares eligible methods on ordered holdouts and records fallbacks. `_prediction_interval` uses compatible held-out evidence. | Adopt evidence matching, ordered holdouts and recorded fallbacks. Fit prefill, decode, queueing and throughput separately with inference features. GEMM matrix-size, work and communication coefficients are application-specific and supply no inference calibration. |
| Calibration and validation | `calibrate` runs a compatible grid, accepts matching benchmark reports and checkpoints partial work. `recover_calibration` rebuilds from completed runs. v2 signatures bind binary digest, GPU and allocation, software, topology evidence and protocol. `validate_and_feedback` checks new evidence, and `configuration/archive_validation.py` matches archived observations against predictions. | Bind each measured calibration to engine version, model and revision, precision, hardware and placement, and workload protocol. Store raw observations with the trained artifact. Evaluate held-out configurations before optionally adding feedback. |
| Optimization and energy | `autotuning/resource_selection.py` ranks by time, GPU-seconds or GPU energy. Its two-objective frontier retains ties and the balanced policy gives equal weight to normalized time and GPU-seconds. `autotuning/energy.py` integrates power observations over time. | Generalize dominance across latency, throughput, resource usage, cost and energy, with objective directions and SLO filtering. Reuse the units and provenance conventions for elapsed time, GPU count and sampled versus estimated GPU energy. Define required coverage and compare equivalent time windows. |
| Memory preflight | `autotuning/memory.py` estimates per-rank allocations and screens capacity; `memory_constraints.py` applies bounds in candidate selection. Native `common/memory_preflight_runtime.hpp` checks actual local CUDA and host capacity and reports rank/global decisions before allocation. | Estimate per-GPU weights, KV cache, activations, workspaces, communication and margin. Compare each participating GPU with the appropriate budget. Account for TP, PP and replicas using the selected engine's distribution and KV semantics. Require engine and placement evidence for any offloaded mode. |
| Topology | `configuration/experiment.py` probes `nvidia-smi`, host tools and allocation. `autotuning/topology.py` models communication as startup latency plus logical bytes divided by bandwidth, with separate SUMMA axes where calibrated. `experiments/mpi_topology_metrics.py` and `mpi_bcast_probe.c` provide an MPI-related evidence path. | Reuse bounded discovery and provenance conventions. Later describe GPU, CPU, NIC and node links, attach collective measurements to placements and model overlap. Host-buffer MPI broadcast measurements cannot serve as NCCL, GPU-to-GPU or RDMA evidence. |
| HPC orchestration | `slurm/sdumont/`, `slurm/jureca/` and `slurm/jupiter/` contain environment and launch scripts. JUPITER separates baseline, predictive and evidence campaigns. `experiments/` contains campaign data, plots and platform evidence. | Keep site-specific environment profiles and campaign entry points. Use engine-owned distributed launch with explicit controller and worker responsibilities. Preserve configuration, software and allocation evidence alongside each run. Phase 1 focuses on a local engine or a separately managed endpoint. |
| Studio and diagnostics | `dashboard/` separates Streamlit pages, typed schemas, prediction and Slurm services, archival results and historical comparison. `configuration/runtime.py` and native structured records describe phases and failures. | Keep Studio a consumer of package APIs and exported evidence. Emit structured phases and diagnostics in core code. A future Studio can compose those APIs without reproducing benchmark orchestration. |
| Validation and release | `.github/workflows/` separates Python tests and native CMake validation. `tests/` and `dashboard/tests/` cover placement, memory, topology, predictive validation, workflow and import behavior. | Start with GPU-free CI for CLI, registry, deterministic workloads, HTTP adapter behavior, metric definitions and artifacts. Opt-in NVIDIA execution uses explicit model and infrastructure choices. |

## Conceptual transfer and reuse

Dense GEMM supplies the experiment pattern. Matrix dimensions become model and sequence characteristics; rank counts become engine workers and allocated GPUs; MPI-timed application regions become steady-state request and repetition windows; GFLOP/s becomes token and request throughput. Row partitioning and a SUMMA grid motivate comparisons of simple and combined execution strategies. Inference tensor, pipeline, data and expert parallelism have their own ownership, scheduling and communication semantics.

Reuse small independent patterns from `configuration/experiment.py` and `configuration/runtime.py` where they fit, including exclusive result creation, bounded environment probes, reproducible statistics and process ownership. Use calibration matching, diagnostics, archival evidence and Pareto selection as design references. Preserve the BSD 3-Clause notice for any literal reuse of source. Keep CUDA/MPI launch commands, numerical GEMM checks, matrix-specific capacity formulas, historical calibrations and Studio services out of the Phase 1 implementation. Historical MGXBench reports and experiments remain MGXBench evidence.

## Target repository structure

```text
MGXInf/
├── benchmark.py
├── pyproject.toml
├── requirements.txt
├── README.md
├── LICENSE
├── configs/{models,engines,systems,workloads,experiments}/
├── src/mgxinf/
│   ├── core/
│   ├── engines/
│   ├── workload/
│   ├── metrics/
│   └── reporting/
├── tests/
├── examples/
└── docs/
```

As functionality lands, add `parallelism`, `communication`, `memory`, `topology`, `profiling`, `prediction`, `autotuner` and `optimization` under the package, and then `models/`, `slurm/`, `scripts/`, `benchmarks/`, `studio/` and `containers/` where supported by actual contents. Store generated `results/` and `plots/` outside source control. The CLI composes configuration, workload, engine, metrics and reporting. Engines consume shared configuration and workload contracts and do not depend on the CLI or reporting implementation.

## Phase 1 implementation plan and acceptance

1. Initialize the sibling repository and package. Route the source entry point and installed CLI through the same validated settings and execution path. Support a versioned configuration and practical manual overrides.
2. Define settings, lifecycle, request and result contracts and a backend registry. Implement a local vLLM server lifecycle or attach mode with explicit ownership, bounded readiness, reproducible request transport, error diagnostics and capability metadata. Keep SGLang and TensorRT-LLM unavailable until their integrations are real.
3. Generate workloads deterministically from seeds or trace records. Make the timing denominator and concurrency/arrival policies explicit. Repeat identical settings, exclude warmup from steady-state aggregates and retain available actual prompt and output lengths.
4. Capture latency, token and request throughput, and streaming observations. Define which measurements depend on provider metadata. Client-visible first output and inter-chunk observations should carry transport granularity; exact token timing requires corresponding engine evidence. Represent unavailable values as missing.
5. Export versioned JSON and CSV beneath a unique run directory, backed by available request observations, configuration, diagnostics and environment provenance. Results from the mock must carry synthetic provenance at every reporting layer.
6. Run packaging, CLI, lifecycle, workload and output checks without GPUs. Treat a local protocol fixture as transport evidence. Document real vLLM execution as requiring a compatible NVIDIA environment and authorized model. Record Phase 2 boundaries and link the reproducible steps from the README.
