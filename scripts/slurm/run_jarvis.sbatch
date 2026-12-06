#!/bin/bash
#SBATCH --job-name=crystalformer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

# Generic SLURM launcher for CrystalFormer runs.
# Usage:
#   sbatch scripts/slurm/run_jarvis.sbatch eform_cfS_s42 eform_cfS_s7 eform_cfS_s123
#   sbatch scripts/slurm/run_jarvis.sbatch --group main_s

set -euo pipefail
mkdir -p logs

DATA_DIR=${DATA_DIR:-data}
RUNS_DIR=${RUNS_DIR:-runs}

python reproduce.py run "$@" --data_dir "$DATA_DIR" --runs_dir "$RUNS_DIR" --tf32 --compile
