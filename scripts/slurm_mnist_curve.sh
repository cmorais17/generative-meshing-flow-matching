#!/usr/bin/env bash
#SBATCH -J mnistCurve
#SBATCH -p mit_preemptable
#SBATCH --time=48:00:00
#SBATCH --mem=192G
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --requeue
#SBATCH -o logs/mnistCurve_%j.out
#SBATCH -e logs/mnistCurve_%j.err

set -euo pipefail

module load miniforge
conda activate test

mkdir -p logs

bash scripts/run_mnist_curve.sh

