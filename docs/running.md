# Running and Compute

## Data

### MNIST

The MNIST scripts use `torchvision.datasets.MNIST` under:

```text
data/mnist/
```

Pass `--download` to download missing data.

### OASIS / Neurite

The 3D pipeline scans the following layout unless `--metadata_csv` is supplied:

```text
data/oasis1_neurite/OASIS_OAS1_0001_MR1/
  aligned_seg35.nii.gz
  aligned_norm.nii.gz
```

`aligned_seg35.nii.gz` supplies the target mask. `aligned_norm.nii.gz` is required only for `mri_only` and `mri_and_class` conditioning.

Default segmentation labels are:

```text
1 2 5 6 13 20 21 24 25
```

A metadata CSV must contain at least one of `subject_id`, `segmentation_path`, or `img_path`. An optional label CSV must contain `class_label` and one corresponding identifier.

## Outputs

Autoencoder training writes:

- `ae_model.pt`
- `ae_optimizer.pt`
- `ae_train_state.pt`
- `latent_stats.pt`
- `ae_train_log.csv`

Latent flow matching writes condition-tagged model, optimizer, state, log, and optional conditioning-encoder checkpoints. Sampling writes SDF tensors or NIfTI files, PNG curve images, `.ply` meshes, and optional intermediate ODE states.

## Smoke Tests

Direct MNIST flow matching:

```bash
python3 src/mnist_fm.py \
  --data_dir data/mnist \
  --out_dir results/smoke_mnist_fm \
  --epochs 1 \
  --batch_size 8 \
  --overfit_k 16 \
  --download
```

MNIST SDF autoencoder:

```bash
python3 src/mnistCurve.py \
  --stage ae_train \
  --data_dir data/mnist \
  --out_dir results/smoke_mnist_curve \
  --epochs 1 \
  --batch_size 8 \
  --overfit_k 16 \
  --download
```

OASIS slice flow matching:

```bash
python3 src/atlas_fm.py \
  --oasis2d_slices \
  --downsample 64 \
  --out_dir results/smoke_atlas_fm_2d \
  --epochs 1 \
  --batch_size 1 \
  --overfit_k 1
```

3D SDF autoencoder:

```bash
python3 src/generativeMesh.py \
  --stage ae_train \
  --out_dir results/smoke_mesh_ae \
  --epochs 1 \
  --batch_size 1 \
  --overfit_k 1 \
  --downsample_shape 64 64 64
```

## Compute Requirements

There are two separate checks:

1. Whether one training step fits in memory.
2. Whether the full number of training steps is practical.

Start with batch size `1` for 3D experiments and progressively increase the working resolution. Use `--overfit_k 1` and `--downsample_shape 64 64 64` to validate the full data and checkpoint path before attempting native resolution.

Practical expectations:

- Direct/Latent MNIST FM can be tested on CPU but is much faster on any modern GPU.
- 2D atlas experiments depend on image resolution but are generally single-GPU workloads.
- Native-resolution 3D autoencoding and latent FM should be treated as A100/H100/H200-class cluster workloads.
- Long experiments should use the SLURM scripts in `scripts/` with checkpoint resume enabled.

