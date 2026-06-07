#!/usr/bin/env bash
set -euo pipefail

python3 src/mnistCurve.py \
  --stage ae_train \
  --data_dir data/mnist \
  --out_dir results/mnistCurve \
  --epochs 100 \
  --batch_size 64 \
  --lr 1e-4 \
  --save_every 10 \
  --seed 0 \
  --loss_mode surface \
  --surface_band 2.0 \
  --surface_weight 4.0 \
  --download \
  --resume

python3 src/mnistCurve.py \
  --stage latent_fm \
  --data_dir data/mnist \
  --out_dir results/mnistCurve \
  --epochs 100 \
  --batch_size 64 \
  --lr 1e-4 \
  --save_every 10 \
  --save_samples_every 50 \
  --seed 0 \
  --sample_seed 0 \
  --loss_mode surface \
  --surface_band 2.0 \
  --surface_weight 4.0 \
  --condition_mode image_only \
  --download \
  --resume \
  --sample_after_train \
  --ode_steps 100
