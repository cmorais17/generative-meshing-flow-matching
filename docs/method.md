# Method and Architecture

## Project Progression

The early experiments focus on the flow-matching objective on image tensors:

- `mnist_fm.py` trains on MNIST or CIFAR-10 with a small UNet or `diffusers.UNet2DModel`.
- `atlas_fm.py` applies the same objective to OASIS slices and atlas volumes.

The later experiments use SDFs as a geometric representation for curves/meshes:

- `mnistCurve.py` is a 2D proof of concept using digit masks.
- `generativeMesh.py` applies latent SDF generation to 3D brain segmentations and extracts meshes.

## Flow Matching

Flow matching learns a velocity field that transports Gaussian noise into data. For a training sample `z`, noise `eps`, and time `t` in `[0, 1]`, the project uses:

```text
x_t = t * z + beta(t) * eps
beta(t) = sqrt((1 - t)^2 + PATH_EPS^2)
```

`PATH_EPS` prevents the noise scale from reaching exactly zero. The model regresses the analytic path velocity:

```text
mean(weight * (model(x_t, t, condition) - target_velocity)^2)
```

Time is sampled as:

```text
t = 1 - (1 - u)^2,  u ~ Uniform(0, 1)
```

This biases training toward the data end of the path.

Sampling starts from Gaussian noise and integrates the learned ODE from `t = 0` to `t = 1` using midpoint/RK2 updates:

```text
u1 = model(x, t)
x_mid = x + 0.5 * dt * u1
u2 = model(x_mid, t + 0.5 * dt)
x = x + dt * u2
```

## Why Signed Distance Fields

An SDF encodes inside/outside membership and distance to a shape boundary. Its zero level set defines the geometry:

```text
decoded SDF -> zero level set -> marching cubes -> triangle mesh
```

This allows the model to predict geometry on a regular grid instead of directly generating mesh vertices and connectivity.

## Latent SDF Pipeline

Direct flow matching over dense 3D volumes is expensive. The latent pipeline reduces the spatial problem:

1. Convert a binary mask into an SDF.
2. Train a deterministic autoencoder to reconstruct normalized SDFs.
3. Normalize each latent channel using training-set mean and standard deviation.
4. Train flow matching over the normalized latent tensors.
5. Sample a latent by ODE integration.
6. Denormalize and decode the latent into an SDF.
7. Extract the zero level set.

## MNIST Curve Architecture

`mnistCurve.py` contains:

- `MnistSDFDataset`: thresholds MNIST images and computes 2D SDFs.
- `SDFAutoencoder2D`: maps `28 x 28` SDFs to 16-channel `14 x 14` latents.
- `ImageConditionEncoder2D`: converts a digit image into cross-attention tokens.
- `DiffusersLatentUNet2D`: predicts latent velocity fields.

Conditioning modes are `image_only`, `digit_only`, and `image_and_digit`.

## 3D Mesh Architecture

`generativeMesh.py` contains:

- `MeshSDFDataset`: loads NIfTI segmentations, constructs masks, computes physically scaled SDFs, and preserves affine/spacing metadata.
- `SDFAutoencoder3D`: compresses dense SDF volumes using three stride-2 downsampling stages.
- `MRIConditionEncoder3D`: converts aligned MRI volumes into cross-attention tokens.
- `DiffusersUNet3DWrapper`: predicts velocity fields over 32-channel latent volumes.
- `LatentDataset`: stores normalized latents and surface-weighting hints.

A `160 x 160 x 192` SDF becomes approximately a `32 x 20 x 20 x 24` latent tensor.

Conditioning modes are `class_only`, `mri_only`, and `mri_and_class`.

## Surface-Aware Training

Mesh quality is controlled primarily by the SDF near zero. The SDF pipelines support:

- `regular`: uniform weighting.
- `surface`: additional weight near the zero level set.
- `surface_time`: surface weighting plus greater weight at later flow times.

Latent values are not physical distances, so near-surface masks are computed from the original SDF and downsampled into `surface_hint` tensors at latent resolution.

## Mesh Extraction

The decoded normalized SDF is converted back to world-distance units and optionally upsampled. Marching cubes extracts the zero level set. PyVista then triangulates, cleans, smooths, and computes normals before writing a `.ply` mesh. Without PyVista, vertices and faces are saved as `.npz`.

