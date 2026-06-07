#!/usr/bin/env bash
#SBATCH -J mnist_fm
#SBATCH -p mit_preemptable
#SBATCH --time=48:00:00
#SBATCH --mem=192G
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --requeue
#SBATCH -o logs/mnist_fm_%j.out
#SBATCH -e logs/mnist_fm_%j.err

set -euo pipefail

module load miniforge
conda activate test

mkdir -p logs

bash scripts/run_mnist_fm.sh

