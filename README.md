# Generative Meshing with Flow Matching

This repository documents a semester-long progression from direct flow matching on images and atlas volumes to latent flow matching over signed distance fields (SDFs) for 3D mesh generation.

The experiments progress through:

1. `src/mnist_fm.py`: direct flow matching on MNIST/CIFAR images.
2. `src/atlas_fm.py`: direct flow matching on 2D slices and 3D atlas volumes.
3. `src/mnistCurve.py`: latent flow matching on MNIST-derived 2D SDF curves.
4. `src/generativeMesh.py`: latent flow matching on 3D brain SDFs, followed by marching-cubes mesh extraction.

## Core Pipeline

```text
segmentation -> binary mask -> SDF -> autoencoder latent
             -> flow matching -> decoded SDF -> mesh
```

MRI volumes can condition the 3D latent model, but the target geometry is derived from segmentation labels rather than reconstructed directly from MRI intensity.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install the PyTorch build appropriate for the machine's CUDA environment before installing the remaining dependencies.

## Running Experiments

The scripts directory contains local and SLURM scripts:

```bash
# Direct image flow matching
bash scripts/run_mnist_fm.sh

# Direct 2D atlas/OASIS-slice flow matching
bash scripts/run_atlas_fm_2d.sh

# MNIST SDF autoencoder and latent flow matching
bash scripts/run_mnist_curve.sh

# 3D SDF autoencoder, then latent flow matching
bash scripts/run_generative_mesh_ae.sh
bash scripts/run_generative_mesh_latent_fm.sh
```

Long training runs, especially the 3D pipeline, should be run on a GPU cluster.

## Documentation

- [Method and Architecture](docs/method.md)
- [Running and Compute](docs/running.md)

Large datasets, checkpoints, NIfTI files, logs, and generated meshes aren't included and ignored in this repostory and should be downloaded and stored locally.

