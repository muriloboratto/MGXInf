# Architecture

`benchmark.py` and the installed `mgxinf` command use the same orchestration. The CLI validates configuration and workload inputs, obtains a backend from the registry, creates a unique run directory, then starts the engine and collects benchmark data. The engine registry supports adding adapters with a common lifecycle and request API.

`config.py` defines engine and workload configuration, and `core.py` defines the request and generation records. The workload module constructs the arrival schedule. The runner drives requests while the metrics module summarizes measured observations. Reporting writes the configuration, diagnostics, observations and aggregates. The configured hardware and the client-side hardware observations are recorded independently.

The managed vLLM adapter starts one server in a separate process group. An attached adapter uses a server started independently. The adapter verifies readiness and the served model before sending workload traffic. Single-node tensor parallelism delegates inter-GPU communication to vLLM. The mock engine supports GPU-free test execution with explicit synthetic provenance.

## Scope and roadmap

| Capability | Status |
| --- | --- |
| CPU tests, protocol fixture, benchmark exports | Implemented in Phase 1 |
| Managed and attached vLLM, single-node SINGLE and TP | Implemented, with hardware validation tracked separately |
| SGLang, TensorRT-LLM, multi-node execution and additional parallelism strategies | Planned |
| Full hardware discovery, topology microbenchmarks and memory preflight | Planned |
| Calibration, prediction, AUTO and multi-objective selection | Planned |
| Energy telemetry, scientific visualization, Studio and portability studies | Planned |

The [architecture mapping](MGXBENCH_ARCHITECTURE_MAPPING.md) records the transfer from MGXBench and Phase 1 acceptance criteria.
