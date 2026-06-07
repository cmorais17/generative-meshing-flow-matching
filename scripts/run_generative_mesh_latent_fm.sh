#!/usr/bin/env bash
set -euo pipefail

python3 src/generativeMesh.py \
  --stage latent_fm \
  --condition_mode mri_only \
  --out_dir results/generativeMesh \
  --epochs 1000 \
  --batch_size 1 \
  --lr 1e-4 \
  --save_every 25 \
  --save_samples_every 100 \
  --seed 0 \
  --sample_seed 0 \
  --loss_mode surface \
  --surface_band 2.0 \
  --surface_weight 4.0 \
  --resume \
  --sample_after_train \
  --ode_steps 100

