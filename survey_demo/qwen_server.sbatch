#!/bin/bash
#SBATCH --job-name=survey-qwen
#SBATCH --output=results/survey-qwen-%j.out
#SBATCH --error=results/survey-qwen-%j.err
#SBATCH -p general
#SBATCH -q class
#SBATCH -G a100:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 0-02:00:00

set -euo pipefail

module load cuda-13.0.1-gcc-12.1.0
source /scratch/adwaitab/hips-venv/bin/activate

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p results

MODEL="Qwen/Qwen2.5-VL-7B-Instruct"
SERVED_NAME="qwen2.5-vl-7b"
PORT=8800

echo "========================================"
echo "SURVEY QWEN SERVER"
echo "job=${SLURM_JOB_ID}"
echo "node=$(hostname)"
echo "port=${PORT}"
echo "model=${MODEL}"
echo "========================================"

vllm serve "${MODEL}" \
    --served-model-name "${SERVED_NAME}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --tensor-parallel-size 1 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.90 \
    --limit-mm-per-prompt '{"image":1}' \
    --trust-remote-code
