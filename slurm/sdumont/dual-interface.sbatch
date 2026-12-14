#!/bin/bash -l
#SBATCH --job-name=mgxinf-dual
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:19:00
#SBATCH --output=mgxinf-dual-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the installed MGXInf checkout}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

echo 'Quick interface'
bash -lc 'exec ./mgxinf benchmark' | tee ".mgxinf/quick-${SLURM_JOB_ID}.log"

echo 'Advanced interface'
bash -lc '
    python_cmd=$(command -v python || command -v python3)
    exec "$python_cmd" benchmark.py benchmark \
        --model "$PWD/models/Qwen2.5-0.5B-Instruct" \
        --engine vllm --precision fp16 --parallelism SINGLE --gpus 1 --nodes 1 \
        --max-model-len 512 --input-length 128 --output-length 32 \
        --concurrency 2 --num-requests 8 --warmup 1 --repeats 1 \
        --gpu-memory-utilization 0.8 --enforce-eager --output results/
' | tee ".mgxinf/advanced-${SLURM_JOB_ID}.log"

python_cmd=$(command -v python || command -v python3)
"$python_cmd" - "$SLURM_JOB_ID" <<'PY'
import json
from pathlib import Path
import sys

job = sys.argv[1]
configs = []
reports = {}
prefix = "MGXINF_BENCHMARK_RESULT status=ok evidence=measured path="
for interface in ("quick", "advanced"):
    log = Path(".mgxinf/{}-{}.log".format(interface, job)).read_text()
    paths = [line[len(prefix):] for line in log.splitlines() if line.startswith(prefix)]
    if len(paths) != 1:
        raise RuntimeError("Expected one measured report for " + interface)
    directory = Path(paths[0])
    config = json.loads((directory / "experiment-config.json").read_text())
    result = json.loads((directory / "benchmark-results.json").read_text())
    requests = [json.loads(line) for line in (directory / "request-metrics.jsonl").read_text().splitlines()]
    if result["summary"]["status"] != "ok" or result["evidence"] != "measured":
        raise RuntimeError("Invalid inference result for " + interface)
    if result["summary"]["successful_requests"] != 8 or len(requests) != 8 or any(
        request["prompt_tokens"] != 128 or not request["output_tokens"] or request["error"] for request in requests
    ):
        raise RuntimeError("Missing successful request or usage evidence for " + interface)
    config["engine"].pop("port")
    configs.append(config)
    reports[interface] = {
        "directory": str(directory),
        "requests": len(requests),
        "input_tokens": result["summary"]["input_tokens"],
        "output_tokens": result["summary"]["output_tokens"],
        "token_accounting": result["engine_metrics"]["token_accounting"],
    }
if configs[0] != configs[1]:
    raise RuntimeError("Effective configurations differ between quick and advanced interfaces")
if reports["quick"]["token_accounting"] != reports["advanced"]["token_accounting"]:
    raise RuntimeError("Token accounting differs between interfaces")
path = Path(".mgxinf/dual-interface-{}.json".format(job))
with path.open("x") as handle:
    json.dump({"job_id": job, "configuration_equivalent": True, "reports": reports}, handle, indent=2)
    handle.write("\n")
print("PASS: measured quick and advanced runs have equivalent configurations and token accounting.")
PY
