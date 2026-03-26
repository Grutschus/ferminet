#!/usr/bin/env bash
#SBATCH --job-name=vmc-step-times
#SBATCH --partition=gpu-a100:test
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=0-01:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

uv sync --dev --locked

OUTPUT_CSV="${OUTPUT_CSV:-benchmark_outputs/vmc_step_times_${SLURM_JOB_ID}.csv}"
mkdir -p "$(dirname "$OUTPUT_CSV")"

uv run python benchmark_nes_step_times.py --output-csv "$OUTPUT_CSV" "$@"
