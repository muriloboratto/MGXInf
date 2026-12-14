# Command-line reference

Run `python benchmark.py benchmark --help` for the full option list or `mgxinf capabilities` for the backend matrix. Both `python benchmark.py --model …` and `mgxinf benchmark --model …` are supported.

| Purpose | Options |
| --- | --- |
| Select a model and engine | `--model`, `--engine`, `--served-model` |
| Configure placement | `--parallelism SINGLE\|TP`, `--tensor-parallel-size`, `--gpus`, `--nodes` |
| Set compute precision and runtime limits | `--precision auto\|fp32\|fp16\|bf16`, `--max-model-len`, `--gpu-memory-utilization`, `--enforce-eager` |
| Configure client/server transport | `--endpoint`, `--port`, `--startup-timeout`, `--request-timeout` |
| Shape prompt and generation requests | `--input-length`, `--output-length`, `--min-input-length`, `--min-output-length`, `--token-id-min`, `--token-id-max` |
| Select traffic and repetition policy | `--arrival`, `--request-rate`, `--trace`, `--concurrency`, `--num-requests`, `--warmup`, `--repeats`, `--seed` |
| Set optional request-level limits | `--slo-ttft-ms`, `--slo-tpot-ms`, `--slo-e2e-ms` |
| Save artifacts and configuration | `--output`, `--system`, `--config` |

The JSON configuration accepts `engine` and `workload` objects, optional `schema_version`, `system`, and `output`. Configuration field names use underscores. Explicit CLI arguments take precedence. The run writes an `experiment-config.json` that can be supplied to `--config` on a repeat run. Trace and model paths are resolved in the working environment of the invocation.

A managed benchmark starts vLLM on the selected loopback port. An attached benchmark uses `--endpoint`; set the `VLLM_API_KEY` environment variable if authentication is required. Engine authentication should be configured in the serving environment. Select `--engine mock` only for a synthetic test.

## Quick configuration and diagnostics

After `bash install.sh`, run `./mgxinf benchmark` for the installed Qwen benchmark. To show the effective configuration without starting vLLM, add `--print-config`. The printed port is allocated afresh for each invocation. The result records the resolved port and vLLM's negotiated streaming token-accounting strategy. Use `--token-accounting` to require a particular supported strategy or keep `AUTO` to let the adapter verify the protocol.

The precedence is explicit CLI arguments, the file selected by `--config`, the installed `.mgxinf/defaults.json`, then built-in defaults. Use `--model qwen-0.5b` to select the registered Qwen checkpoint. Pass an absolute path, an existing relative path or a Hugging Face model identifier to choose another model. Prefix relative paths with `./` or `../` to distinguish them from registry identifiers.

`./mgxinf doctor` prints the active interpreter, executable location, site, default model and GPU execution eligibility. `./mgxinf models` lists the local registry. On SDumont the launcher loads the site module and virtual environment in the child process. A fresh shell with only `python3` can use `python3 benchmark.py` with the full advanced options.
