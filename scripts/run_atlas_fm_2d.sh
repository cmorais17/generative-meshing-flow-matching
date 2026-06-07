#!/usr/bin/env bash
set -euo pipefail

python3 src/atlas_fm.py \
  --oasis2d_slices \
  --downsample 64 \
  --out_dir results/atlas_fm_2d \
  --epochs 1000 \
  --batch_size 2 \
  --lr 1e-4 \
  --overfit_k 1 \
  --seed 0 \
  --sample_seed 0 \
  --save_every 25 \
  --save_samples_every 100 \
  --use_diffusers_unet \
  --no_mask \
  --no_standardize \
  --resume \
  --ode_steps 100

