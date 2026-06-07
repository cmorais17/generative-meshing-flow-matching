#!/usr/bin/env bash
#SBATCH -J atlas_fm_2d
#SBATCH -p mit_preemptable
#SBATCH --time=48:00:00
#SBATCH --mem=192G
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --requeue
#SBATCH -o logs/atlas_fm_2d_%j.out
#SBATCH -e logs/atlas_fm_2d_%j.err

set -euo pipefail

module load miniforge
conda activate test

mkdir -p logs

bash scripts/run_atlas_fm_2d.sh

