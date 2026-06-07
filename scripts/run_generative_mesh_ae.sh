#!/usr/bin/env bash
set -euo pipefail

python3 src/generativeMesh.py \
  --stage ae_train \
  --out_dir results/generativeMesh \
  --epochs 100 \
  --batch_size 1 \
  --lr 1e-4 \
  --save_every 10 \
  --seed 0 \
  --loss_mode surface \
  --surface_band 2.0 \
  --surface_weight 4.0 \
  --resume

