# MGXInf Phase 0 and Phase 1 report

## Delivered implementation

| Files | Role |
| --- | --- |
| `docs/MGXBENCH_ARCHITECTURE_MAPPING.md` | Maps the MGXBench execution, calibration, prediction, memory, topology, results and HPC architecture to MGXInf. |
| `benchmark.py`, `pyproject.toml`, `requirements.txt`, `LICENSE`, `.gitignore` | Independent Git repository and Python package, with source and installed entry points. |
| `src/mgxinf/{__init__,__main__,cli,config,core}.py` | CLI, versioned input configuration, lifecycle orchestration and shared data contracts. |
| `src/mgxinf/engines/{__init__,base,vllm,mock}.py` | Extensible engine registry, supported-capabilities view, managed/attached vLLM and synthetic test backend. |
| `src/mgxinf/{workload,runner,metrics,reporting}.py` | Deterministic token and trace workloads, closed/open-loop scheduling, request metrics and unique artifact exports. |
| `configs/experiments/synthetic-smoke.json` | Reproducible benchmark configuration for the test backend. |
| `slurm/sdumont/{synthetic-smoke.sbatch,vllm-smoke.sbatch,make-tiny-llama.py}` | SDumont synthetic and real-engine smoke jobs and offline checkpoint fixture. |
| `tests/{test_cli,test_engines,test_workload_metrics}.py`, `.github/workflows/tests.yml` | Automated CPU tests and CI configuration. |
| `README.md`, `docs/{INSTALL,CLI_REFERENCE,ARCHITECTURE,BENCHMARK_METHODOLOGY,SDUMONT_VALIDATION}.md` | Installation, usage, methodology and cluster validation. |

## Local validation

The suite passed on Python 3.10 and 3.13 with 24 tests each. A Python wheel was built, installed, and exercised through the installed CLI. Tests covered deterministic workloads, scheduler behavior, available latency and token measurements, versioned artifacts, the modern and legacy vLLM streaming protocols, and managed process cleanup. Protocol fixtures ran on local HTTP servers.

## SDumont I validation

The `sequana_gpu_dev` partition ran the synthetic Slurm smoke test and real FP16 inference with managed vLLM 0.8.5 on one and two Tesla V100-SXM2-32GB GPUs. The measured runs used the same locally generated random-weight Llama checkpoint and fixed workload. Each produced eight successful recorded requests, 1,024 input tokens and 54 generated tokens. The tensor-parallel runs used the multiprocessing executor and NCCL 2.21.5. The final run verified the revised shutdown sequence on a second node. Legacy vLLM teardown still emitted NCCL process-group and shared-memory tracker warnings. See the [SDumont evidence and reproduction guide](SDUMONT_VALIDATION.md).

## Scope

The initial release implements explicit single-node execution with a vLLM client and a synthetic mock. SGLang, TensorRT-LLM, multi-node execution, memory preflight, predictive selection, calibration, energy optimization and Studio are future phases. The repository records client-observed timing. Measurements of GPU kernel timing, power, KV-cache utilization and standalone model-loading duration require additional instrumentation. See the [benchmark methodology](BENCHMARK_METHODOLOGY.md) and [Santos Dumont validation](SDUMONT_VALIDATION.md).
