#!/usr/bin/env bash
set -euo pipefail

python3 src/mnist_fm.py \
  --data_dir data/mnist \
  --out_dir results/mnist_fm \
  --epochs 1000 \
  --batch_size 64 \
  --lr 1e-4 \
  --seed 0 \
  --sample_seed 0 \
  --save_every 25 \
  --save_samples_every 100 \
  --use_diffusers_unet \
  --no_mask \
  --no_standardize \
  --download \
  --resume \
  --ode_steps 100

