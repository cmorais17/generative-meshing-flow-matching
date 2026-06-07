#!/usr/bin/env bash
#SBATCH -J generativeMesh
#SBATCH -p mit_preemptable
#SBATCH --time=48:00:00
#SBATCH --mem=192G
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:h200:1
#SBATCH --requeue
#SBATCH -o logs/generativeMesh_%j.out
#SBATCH -e logs/generativeMesh_%j.err

set -euo pipefail

module load miniforge
conda activate test

mkdir -p logs

bash scripts/run_generative_mesh_latent_fm.sh

