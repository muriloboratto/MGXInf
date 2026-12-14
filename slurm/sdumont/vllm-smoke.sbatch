#!/bin/bash -l
#SBATCH --job-name=mgxinf-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=mgxinf-smoke-%j.log

set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: sbatch [cluster options] $0 /absolute/local/checkpoint /absolute/output" >&2
    echo "Use --tiny-fixture in place of a local checkpoint to create test weights offline." >&2
    exit 2
fi

run_id=${SLURM_JOB_ID:?Run this script through Slurm}
cd "${SLURM_SUBMIT_DIR:?Submit from the MGXInf project root}"
if [[ ! -f benchmark.py ]]; then
    echo "Submit from the MGXInf project root." >&2
    exit 2
fi
if [[ -n ${MGXINF_ENV_FILE:-} ]]; then
    source "$MGXINF_ENV_FILE"
fi

python_bin=${MGXINF_PYTHON:-python}
system=${MGXINF_SYSTEM:-sdumont2nd}
gpu_model=${MGXINF_GPU_MODEL:-H100}
gpu_count=${MGXINF_GPU_COUNT:-1}
port=${MGXINF_PORT:-$((20000 + run_id % 40000))}
model=$1
output=$2
if [[ $output != /* ]]; then
    echo "The output directory must be an absolute path on a writable filesystem." >&2
    exit 2
fi
if [[ ! $gpu_count =~ ^[1-9][0-9]*$ ]]; then
    echo "Set MGXINF_GPU_COUNT to the positive GPU count allocated by Slurm." >&2
    exit 2
fi
parallelism=SINGLE
if (( gpu_count > 1 )); then
    parallelism=TP
fi

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
if [[ $gpu_model == V100 ]]; then
    export VLLM_USE_V1=${VLLM_USE_V1:-0}
fi
command -v vllm >/dev/null
nvidia-smi --query-gpu=index,name,uuid,memory.total,driver_version --format=csv
"$python_bin" - "$gpu_model" "$gpu_count" <<'PY'
from importlib.metadata import version
import sys

import torch

expected, configured_count = sys.argv[1:]
count = torch.cuda.device_count()
if count != int(configured_count):
    raise SystemExit(f"Expected {configured_count} CUDA-visible GPUs in the Slurm allocation, found {count}")
for index in range(count):
    name = torch.cuda.get_device_name(index)
    if expected not in name:
        raise SystemExit(f"Expected an {expected} GPU, got {name}")
    print(f"CUDA device {index}: {name}, compute capability {torch.cuda.get_device_capability(index)}")
print(f"PyTorch {torch.__version__}, CUDA build {torch.version.cuda}, vLLM {version('vllm')}")
PY

if [[ $model == --tiny-fixture ]]; then
    model="$output/tiny-llama-fixture-$run_id"
    "$python_bin" slurm/sdumont/make-tiny-llama.py "$model"
    echo "Checkpoint provenance: offline synthetic, random Llama weights"
    memory_utilization=${MGXINF_GPU_MEMORY_UTILIZATION:-0.2}
elif [[ $model == /* && -f $model/config.json ]]; then
    echo "Checkpoint provenance: supplied local checkpoint"
    memory_utilization=${MGXINF_GPU_MEMORY_UTILIZATION:-0.9}
else
    echo "Provide an absolute local checkpoint directory containing config.json." >&2
    exit 2
fi

exec "$python_bin" -u benchmark.py --model "$model" --engine vllm --system "$system" \
    --parallelism "$parallelism" --precision fp16 --gpus "$gpu_count" --tensor-parallel-size "$gpu_count" \
    --input-length 128 --output-length 8 --gpu-memory-utilization "$memory_utilization" \
    --num-requests 4 --concurrency 1 --warmup 1 --repeats 2 --max-model-len 256 \
    --port "$port" --enforce-eager --output "$output"
