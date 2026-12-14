#!/bin/bash -l
#SBATCH --job-name=mgxinf-synthetic-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:v100:1
#SBATCH --time=00:03:00
#SBATCH --output=mgxinf-%j.slurm.out
#SBATCH --error=mgxinf-%j.slurm.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this job from the MGXInf checkout}"
if [[ -z "${MGXINF_PYTHON:-}" ]]; then
    module load python/3.10.16_sequana
fi
python_exec=${MGXINF_PYTHON:-python3}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$python_exec" --version

exec "$python_exec" benchmark.py benchmark \
    --config configs/experiments/synthetic-smoke.json \
    --system sdumont-v100 \
    --output "results/slurm-${SLURM_JOB_ID}"
