# Santos Dumont vLLM smoke test

The real-engine smoke test runs one managed vLLM server and four requests per repetition on one GPU. It uses two measured repetitions after one warmup, a 128-token input, an eight-token generation limit, FP16 and eager execution. The Slurm job ID supplies a per-job server port. Set `MGXINF_PORT` if you need to override it.

## Validation status

Slurm job `11785037` completed on SDumont I in four seconds with one Tesla V100-SXM2-32GB, NVIDIA driver `560.35.03` and Python `3.10.16`. It produced eight successful observations using the mock backend. This validates the Slurm allocation, compute-node Python runtime, benchmark lifecycle and synthetic reporting path.

Slurm job `11785055` completed in `00:04:10` on `sdumont8035` with one Tesla V100-SXM2-32GB. Managed vLLM 0.8.5 served a locally generated random-weight Llama checkpoint through the V0 engine. Eight measured requests succeeded with 1,024 input tokens and 54 output tokens. Per-request usage recorded early stops, and timing provenance was `client_sse_cumulative_usage`. The log contains a Ray shutdown exception and an NCCL process-group cleanup warning after the requests completed. Slurm reported `COMPLETED` with exit code `0:0`.

Slurm job `11785063` completed in `00:01:40` on the same node using two V100 GPUs and tensor parallel size two. It reused the checkpoint and workload from the single-GPU job. The log records the vLLM multiprocessing worker and NCCL `2.21.5`. All eight measured requests completed with the same token totals. Shutdown emitted warnings from NCCL and Python's multiprocessing resource tracker after inference completed.

The follow-up job `11785066` tested the updated shutdown sequence on `sdumont8046`. It completed in `00:03:55` with exit code `0:0`. The log shows both tensor-parallel ranks and the report contains eight successful requests, 1,024 input tokens and 54 output tokens. The `KeyboardInterrupt` traceback disappeared after the server was given time to stop its workers. The NCCL process-group and shared-memory tracker warnings remained during legacy vLLM teardown.

The scratch environment used the `python/3.10.16_sequana` module, then cleared the module-provided `PYTHONPATH` before activating the virtual environment. The verified runtime used PyTorch `2.6.0+cu124`, Transformers `4.51.3` and driver `560.35.03`. The local validation evidence is under `results/validation/`.

## Runtime and checkpoint

Submit from the root of an MGXInf checkout on a shared filesystem. Activate a site-approved, preinstalled NVIDIA vLLM environment on the compute node. Keep its `vllm` executable on `PATH` and its Python interpreter active. To activate it at job startup, export `MGXINF_ENV_FILE` with an absolute path to a shell file that loads the module or activates the environment. Set `MGXINF_PYTHON` if its interpreter is named differently from `python`.

Choose either an absolute path to an approved local Hugging Face-format checkpoint or the argument `--tiny-fixture`. The fixture uses the installed PyTorch, Transformers and Tokenizers packages to generate a small random-weight Llama checkpoint offline, with a tokenizer and a provenance JSON file. It exercises real CUDA inference and the complete vLLM request path with synthetic weights and requests. Its measurements characterize the fixture run; model quality and production performance require another experiment. The script sets Hugging Face offline variables and installs no packages.

## SDumont2nd with one H100

For the SINAPAD/LNCC allocation, use the documented `lncc-h100_dev` partition or the shared `lncc-h100_shared` partition if authorized. Account types use different partitions. For instance, the manual lists `h100_dev` under PETROBRAS and partner/ICT development access. Use `sacctmgr` and `sinfo` to check current eligibility and availability. The exclusive `lncc-h100` partition allocates the full node. [SDumont2nd Slurm queue and GRES rules](https://github.com/lncc-sered/manual-sdumont2nd/wiki/06-%E2%80%90--Gerenciador-de-filas)

```bash
sacctmgr list user "$USER" -s format=partition%24,account,MaxWall
sinfo -p lncc-h100_dev -o '%P %a %l %G'
account=your-project-account
sbatch --parsable --account="$account" --partition=lncc-h100_dev --gpus=1 \
  slurm/sdumont/vllm-smoke.sbatch --tiny-fixture /absolute/writable/output
```

Use the assigned account and a writable shared directory. The default system name is `sdumont2nd`, and the precheck verifies that PyTorch sees exactly one H100.

## SDumont I with one V100

The `treinamento` account on SDumont I provides the `sequana_gpu_dev` partition with typed V100 GRES. The V100 is a Volta GPU with CUDA compute capability 7.0. Current upstream vLLM CUDA documentation requires 7.5 or newer. For Volta, the official vLLM Production Stack guide uses vLLM 0.8.5, FP16, the V0 engine, and eager execution. Use a site-approved 0.8.5 runtime with Volta-compatible kernels and dependencies. The script defaults to `VLLM_USE_V1=0` when `MGXINF_GPU_MODEL=V100`. The guide also configures CUDA compatibility for its container image. Verify the selected runtime on the assigned compute node. [NVIDIA legacy CUDA compute capability](https://developer.nvidia.com/cuda/gpus/legacy), [current vLLM CUDA requirements](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/), [vLLM Production Stack V100 guide](https://github.com/vllm-project/production-stack/blob/main/tutorials/25-v100-legacy-gpu-deployment.md)

```bash
sinfo -p sequana_gpu_dev -o '%P %a %l %G'
export MGXINF_ENV_FILE=/absolute/volta-vllm-environment.sh
export MGXINF_SYSTEM=sdumont1 MGXINF_GPU_MODEL=V100
sbatch --parsable --account=treinamento --partition=sequana_gpu_dev \
  --gres=gpu:v100:1 slurm/sdumont/vllm-smoke.sbatch \
  --tiny-fixture /absolute/writable/output
```

For a two-GPU tensor-parallel smoke test, request `--gres=gpu:v100:2` in the same allocation and set `MGXINF_GPU_COUNT=2`. The script verifies the number of CUDA-visible devices before selecting tensor parallelism. The default remains one GPU. The offline fixture uses a GPU memory utilization fraction of 0.2. For a supplied checkpoint, the default is 0.9. Set `MGXINF_GPU_MEMORY_UTILIZATION` to override either setting.

## Evidence to retain

Use the job ID from `sbatch --parsable` with `sacct` and the Slurm output log. Save the host name, GPU name and UUID, driver, PyTorch CUDA build and vLLM version recorded before benchmark startup. The end of the Slurm log identifies the unique report directory with `MGXINF_BENCHMARK_RESULT status=ok evidence=measured path=...` for a passing run.

```bash
sacct -j "$job_id" -X \
  --format=JobID,Partition,Account,State,ExitCode,Elapsed,AllocTRES,NodeList
```

A passing smoke run has `COMPLETED` with exit code `0:0`, the requested CUDA-visible GPU count and model, a managed vLLM engine, and a `benchmark-results.json` report with `summary.status` equal to `ok` and measured evidence. Check `repeats` has two entries and `request-metrics.jsonl` has eight successful request observations with actual token-usage data, plus the corresponding CSV summary. Retain `execution.log`, `engine.log`, `experiment-config.json`, `hardware-profile.json`, `software-profile.json` and the fixture provenance file when applicable. GPU assignment and server readiness are separate observations from successful inference.

For comparisons across vLLM releases, retain the reported timing source. The vLLM 0.8.5 adapter derives token-count changes from cumulative usage on streaming events. The newer adapter counts token IDs returned with each streaming event. Both timestamps describe client receipt of streamed data.
