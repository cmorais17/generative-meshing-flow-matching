import argparse
import csv
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import nibabel as nib

PATH_EPS = 0.02

def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def list_atlas_files(atlas_dir: str) -> List[Path]:
    paths = []
    for p in sorted(Path(atlas_dir).iterdir()):
        if not p.is_file():
            continue
        if p.name.startswith('atlas_seg_'):
            continue
        if p.suffix.lower() in {'.nii'}:
            paths.append(p)
        elif p.suffix.lower() == '.gz' and p.name.endswith('.nii.gz'):
            paths.append(p)
    if not paths:
        raise FileNotFoundError(f'No atlas files found in {atlas_dir}. Expected atlas_n*.nii/.nii.gz files.')
    print(f'Found {len(paths)} atlas volumes in {atlas_dir}', flush=True)
    return paths


def list_slice_files(root: str = "data/oasisdata") -> List[Path]:
    root_path = Path(root)
    paths = sorted(root_path.rglob("slice_norm.nii.gz"))
    if not paths:
        raise FileNotFoundError(f'No slice_norm.nii.gz files found under {root}')
    print(f'Found {len(paths)} slice_norm.nii.gz files under {root}', flush=True)
    return paths


def load_atlas(path: Path, dim: int = 3) -> Tuple[torch.Tensor, np.ndarray, nib.Nifti1Header]:
    print(f'Loading atlas: {path}', flush=True)
    img = nib.load(str(path))
    data = img.get_fdata(dtype=np.float32)
    affine = img.affine
    header = img.header.copy()

    if dim == 2:
        if data.ndim == 3 and data.shape[-1] == 1:
            data = data[..., 0]
        elif data.ndim == 3 and data.shape[0] == 1:
            data = data[0, ...]
        if data.ndim != 2:
            raise ValueError(f'Unexpected 2D atlas shape for {path}: {tuple(data.shape)}')
        tensor = torch.from_numpy(data)
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
    else:
        tensor = torch.from_numpy(data)
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim == 4:
            pass
        elif tensor.ndim == 5 and tensor.shape[0] == 1:
            tensor = tensor.squeeze(0)
        else:
            raise ValueError(f'Unexpected 3D atlas shape for {path}: {tuple(tensor.shape)}')

    if tensor.ndim not in (3, 4) or tensor.shape[0] != 1:
        raise ValueError(f'Expected C=1 for {path}, got shape {tuple(tensor.shape)}')

    return tensor, affine, header

"""
def zscore_volume(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean()
    std = x.std()
    std = torch.clamp(std, min=1e-6)
    return (x - mean) / std

def normalize_with_stats(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    std = torch.clamp(std, min=1e-6)
    return (x - mean) / std

def denormalize_with_stats(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return x * std + mean
"""

def clip_image(image: torch.Tensor, pct: float = 0.998) -> torch.Tensor:
    # Percentile min/max clipping to [0, 1] from dataloader.py.
    if pct > 1:
        pct = pct / 100
    img_min = torch.min(image)
    img_max = torch.quantile(image, pct)
    clipped = (image - img_min) / (img_max - img_min + 1e-8)
    return torch.clamp(clipped, 0, 1)


def save_mask_nifti(mask: torch.Tensor, out_path: str, affine: np.ndarray, header: nib.Nifti1Header) -> None:
    m = mask.detach().cpu()
    if m.ndim == 4:
        m = m.squeeze(0)
    m = m.to(torch.float32).numpy()
    img = nib.Nifti1Image(m, affine, header=header)
    nib.save(img, out_path)
    print(f'Saved mask NIfTI: {out_path}', flush=True)


class AtlasBankDataset(torch.utils.data.Dataset):
    def __init__(self, atlas_dir: str, dim: int = 3, overfit_k: int = None, seed: int = 0,
                 no_standardize: bool = False):
        self.paths = list_atlas_files(atlas_dir)
        if overfit_k is not None:
            if overfit_k <= 0:
                raise ValueError(f'overfit_k must be positive, got {overfit_k}')
            if overfit_k > len(self.paths):
                raise ValueError(f'overfit_k={overfit_k} exceeds dataset size {len(self.paths)}')
            rng = np.random.default_rng(seed)
            indices = rng.choice(len(self.paths), size=overfit_k, replace=False)
            self.paths = [self.paths[i] for i in sorted(indices)]
        self.dim = dim
        self.no_standardize = no_standardize
        # keep affine/header of reference atlas for writing samples
        self.ref_tensor, self.ref_affine, self.ref_header = load_atlas(self.paths[0], dim=self.dim)
        self.ref_mask = (self.ref_tensor != 0) & torch.isfinite(self.ref_tensor)
        """
        # compute atlas bank mean/std for invertible normalization
        self.global_mean, self.global_std = self._compute_global_stats()
        """

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        # load and normalize one volume with percentile clipping
        tensor, _, _ = load_atlas(self.paths[idx], dim=self.dim)
        mask = (tensor != 0) & torch.isfinite(tensor)
        tensor_norm = tensor if self.no_standardize else clip_image(tensor)
        # keep background zero for masking/visuals
        tensor_norm[~mask] = 0
        return tensor_norm


class OasisSliceDataset(torch.utils.data.Dataset):
    def __init__(self, root: str = "data/oasisdata", overfit_k: int | None = None, seed: int = 0,
                 no_standardize: bool = False, downsample: int = None):
        self.paths = list_slice_files(root)
        if overfit_k is None or overfit_k <= 0:
            pass
        else:
            if overfit_k > len(self.paths):
                raise ValueError(f'overfit_k={overfit_k} exceeds dataset size {len(self.paths)}')
            rng = np.random.default_rng(seed)
            indices = rng.choice(len(self.paths), size=overfit_k, replace=False)
            self.paths = [self.paths[i] for i in sorted(indices)]
        self.no_standardize = no_standardize
        self.downsample = downsample

        self.ref_tensor, self.ref_affine, self.ref_header = load_atlas(self.paths[0], dim=2)
        self.ref_mask = (self.ref_tensor != 0) & torch.isfinite(self.ref_tensor)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        tensor, _, _ = load_atlas(self.paths[idx], dim=2)
        if self.downsample is not None:
            tensor = F.interpolate(tensor.unsqueeze(0), size=(self.downsample, self.downsample),
                                   mode="bilinear", align_corners=False).squeeze(0)
        mask = (tensor != 0) & torch.isfinite(tensor)
        tensor_norm = tensor if self.no_standardize else clip_image(tensor)
        tensor_norm[~mask] = 0
        return tensor_norm


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        return x


class ConvBlock2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        return x


class UNet3D(nn.Module):
    def __init__(self, in_ch: int = 2, base_ch: int = 16, out_ch: int = 1):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4)

        self.pool = nn.MaxPool3d(2)

        self.bottleneck = ConvBlock(base_ch * 4, base_ch * 8)

        self.up3 = nn.ConvTranspose3d(base_ch * 8, base_ch * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base_ch * 8, base_ch * 4)

        self.up2 = nn.ConvTranspose3d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_ch * 4, base_ch * 2)

        self.up1 = nn.ConvTranspose3d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_ch * 2, base_ch)

        self.out = nn.Conv3d(base_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))

        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.out(d1)


class UNet2D(nn.Module):
    def __init__(self, in_ch: int = 2, base_ch: int = 16, out_ch: int = 1):
        super().__init__()
        self.enc1 = ConvBlock2d(in_ch, base_ch)
        self.enc2 = ConvBlock2d(base_ch, base_ch * 2)
        self.enc3 = ConvBlock2d(base_ch * 2, base_ch * 4)

        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock2d(base_ch * 4, base_ch * 8)

        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock2d(base_ch * 8, base_ch * 4)

        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock2d(base_ch * 4, base_ch * 2)

        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = ConvBlock2d(base_ch * 2, base_ch)

        self.out = nn.Conv2d(base_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))

        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.out(d1)

def flow_target(z: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor, beta_eps: float) -> torch.Tensor:
    # flow target u*(x_t | z, t) with a smoothed beta to avoid t->1 singularity.
    alpha = t
    alpha_dot = 1.0
    beta = torch.sqrt((1.0 - t) ** 2 + (PATH_EPS ** 2))
    beta_safe = torch.clamp(beta, min=beta_eps)
    beta_dot = -(1.0 - t) / beta_safe

    coef_z = alpha_dot - (beta_dot / beta_safe) * alpha
    coef_x = beta_dot / beta_safe
    return coef_z * z + coef_x * x_t


def train(atlas_dir: str, out_dir: str, epochs: int, batch_size: int, lr: float,
          beta_eps: float, save_every: int, seed: int, dim: int, overfit_k: int = None,
          log_every: int = 10, save_samples_every: int = 10, ode_steps: int = 50,
          sample_seed: int = None, target_sample: bool = False,
          no_mask: bool = False, no_standardize: bool = False,
          use_diffusers_unet: bool = False, fixed_t: float = None,
          target_tail: bool = False, oasis2d_slices: bool = False,
          downsample: int = None, resume: bool = False) -> Tuple[nn.Module, torch.utils.data.Dataset]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()
    print(f'Using device: {device}', flush=True)

    print('Initializing dataset and dataloader...', flush=True)
    os.makedirs(out_dir, exist_ok=True)
    if oasis2d_slices:
        dataset = OasisSliceDataset(overfit_k=overfit_k, seed=seed, no_standardize=no_standardize,
                                    downsample=downsample)
    else:
        dataset = AtlasBankDataset(atlas_dir, dim=dim, overfit_k=overfit_k, seed=seed, no_standardize=no_standardize)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    print('Initializing model and optimizer...', flush=True)
    if dim == 2 and use_diffusers_unet:
        try:
            from diffusers import UNet2DModel
        except ImportError as exc:
            raise ImportError('diffusers is required for --use_diffusers_unet') from exc
        sample_size = tuple(dataset.ref_tensor.shape[-2:])
        block_out_channels = (64, 128, 256, 256)
        min_div = 2 ** (len(block_out_channels) - 1)
        if sample_size[0] % min_div != 0 or sample_size[1] % min_div != 0:
            raise ValueError(f'sample_size {sample_size} must be divisible by {min_div} for diffusers UNet')
        """
        model = UNet2DModel(
            sample_size=None,
            in_channels=1,
            out_channels=1,
            down_block_types=("DownBlock2D", "DownBlock2D", "DownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "UpBlock2D", "UpBlock2D", "UpBlock2D"),
            block_out_channels=(64, 128, 256, 512),
            norm_num_groups=8,
        )
        """
        model = UNet2DModel(
            sample_size=sample_size,
            in_channels=1,
            out_channels=1,
            layers_per_block=2,
            down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
            up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
            block_out_channels=block_out_channels,
            norm_num_groups=8,
            resnet_time_scale_shift="scale_shift",
        )
    else:
        model = UNet2D(in_ch=2, base_ch=16, out_ch=1) if dim == 2 else UNet3D(in_ch=2, base_ch=16, out_ch=1)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    log_path = os.path.join(out_dir, 'train_log.csv')
    if not resume:
        with open(log_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'step', 'loss'])

    n_bins = 5
    bin_sums_mse = torch.zeros(n_bins)
    bin_sums_cos = torch.zeros(n_bins)
    bin_counts = torch.zeros(n_bins)

    start_epoch = 1
    global_step = 0
    if resume:
        model_path = os.path.join(out_dir, 'model.pt')
        optim_path = os.path.join(out_dir, 'optimizer.pt')
        state_path = os.path.join(out_dir, 'train_state.pt')
        if not (os.path.isfile(model_path) and os.path.isfile(optim_path) and os.path.isfile(state_path)):
            print('Resume requested but checkpoint files are missing; starting fresh.', flush=True)
            resume = False
        else:
            print('Resuming from checkpoint...', flush=True)
            model.load_state_dict(torch.load(model_path, map_location=device))
            optimizer.load_state_dict(torch.load(optim_path, map_location=device))
            state = torch.load(state_path, map_location='cpu')
            start_epoch = int(state.get('epoch', 0)) + 1
            global_step = int(state.get('global_step', 0))

    if not os.path.isfile(log_path):
        with open(log_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'step', 'loss'])

    for epoch in range(start_epoch, epochs + 1):
        print(f'Starting epoch {epoch}/{epochs}', flush=True)
        for batch_idx, batch in enumerate(loader, start=1):
            print(f'Epoch {epoch} batch {batch_idx}/{len(loader)}', flush=True)
            # sample atlas z ~ p_atlas and noise eps ~ N(0,1).
            z = batch.to(device)
            if dim == 2:
                t = torch.rand((z.shape[0], 1, 1, 1), device=device)
            else:
                t = torch.rand((z.shape[0], 1, 1, 1, 1), device=device)
            t = 1.0 - torch.pow(1.0 - t, 2.0)
            if target_tail:
                t = torch.clamp(t, max=0.95)
            if fixed_t is not None:
                t = torch.full_like(t, float(fixed_t))
            mask = (z != 0) & torch.isfinite(z)
            if no_mask:
                mask = torch.ones_like(mask, dtype=torch.bool)
            eps = torch.randn_like(z)
            if not no_mask:
                eps = eps * mask
            # construct x_t = alpha*z + beta*eps with alpha=t, beta=sqrt((1-t)^2 + eps^2).
            beta = torch.sqrt((1.0 - t) ** 2 + (PATH_EPS ** 2))
            x_t = t * z + beta * eps
            if not no_mask:
                x_t = x_t * mask

            # compute the target vector field u*.
            target = flow_target(z, x_t, t, beta_eps)
            if not no_mask:
                target = target * mask

            # predict u_hat = u_theta(t, x_t)
            if dim == 2 and use_diffusers_unet:
                t_model = (t.view(z.shape[0]) * 1000.0)
                u_hat = model(x_t, t_model).sample
            else:
                t_chan = t.expand(x_t.shape)
                u_hat = model(torch.cat([x_t, t_chan], dim=1))
            # reweight loss by (1 - t)^-2 with a fixed clamp for stability
            beta = 1.0 - t
            beta_safe = torch.clamp(beta, min=0.1)
            weight = 1.0 / (beta_safe * beta_safe)
            diff2 = (u_hat - target) ** 2
            if mask is not None:
                w = weight.expand_as(diff2)[mask]
                loss = (diff2[mask] * w).mean()
            else:
                loss = (diff2 * weight.expand_as(diff2)).mean()

            # cosine + mse stats stratified by time bins for monitoring (not used for training)
            for i in range(z.shape[0]):
                t_i = float(t.view(z.shape[0])[i].item())
                bin_idx = min(n_bins - 1, int(t_i * n_bins))
                m_i = mask[i].view(-1)
                u_i = u_hat[i].view(-1)
                v_i = target[i].view(-1)
                u_i = u_i[m_i]
                v_i = v_i[m_i]
                if u_i.numel() == 0:
                    continue
                diff = u_i - v_i
                mse_i = torch.mean(diff * diff).item()
                dot = torch.sum(u_i * v_i).item()
                nu = torch.sqrt(torch.sum(u_i * u_i)).item()
                nv = torch.sqrt(torch.sum(v_i * v_i)).item()
                cos_i = dot / (nu * nv + 1e-8)
                bin_sums_mse[bin_idx] += mse_i
                bin_sums_cos[bin_idx] += cos_i
                bin_counts[bin_idx] += 1

            if log_every and epoch % log_every == 0 and batch_idx == 1:
                u_hat_vals = u_hat[mask]
                tgt_vals = target[mask]
                print(
                    f'[epoch {epoch}] loss={loss.item():.6f} '
                    f'u_hat(mean={u_hat_vals.mean().item():.3g}, std={u_hat_vals.std().item():.3g}) '
                    f'u*(mean={tgt_vals.mean().item():.3g}, std={tgt_vals.std().item():.3g})',
                    flush=True
                )
                edges = [i / n_bins for i in range(n_bins + 1)]
                for b in range(n_bins):
                    if bin_counts[b] > 0:
                        mse_b = (bin_sums_mse[b] / bin_counts[b]).item()
                        cos_b = (bin_sums_cos[b] / bin_counts[b]).item()
                        print(
                            f't[{edges[b]:.1f},{edges[b+1]:.1f}): mse={mse_b:.4g}, cos={cos_b:.4g} (n={int(bin_counts[b].item())})',
                            flush=True
                        )

            # clear old gradient from last step
            optimizer.zero_grad()
            # derivate of loss w.r.t. model parameters
            loss.backward()
            # optimzer takes step based on the current gradient
            optimizer.step()

            global_step += 1
            with open(log_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([epoch, global_step, float(loss.detach().cpu().item())])

        if epoch % save_every == 0:
            print(f'Saving checkpoint at epoch {epoch}', flush=True)
            torch.save(model.state_dict(), os.path.join(out_dir, 'model.pt'))
            torch.save(optimizer.state_dict(), os.path.join(out_dir, 'optimizer.pt'))
            torch.save({'epoch': epoch, 'global_step': global_step}, os.path.join(out_dir, 'train_state.pt'))
        if save_samples_every and epoch % save_samples_every == 0:
            sample_after_train(
                model, dataset, out_dir, ode_steps, dim,
                sample_seed=sample_seed, sample_tag=f'epoch{epoch}',
                target_sample=target_sample, beta_eps=beta_eps, no_mask=no_mask,
                use_diffusers_unet=use_diffusers_unet,
                target_tail=target_tail,
            )
            # save mask NIfTI for the first sample of the epoch
            z0 = batch[0:1]
            mask0 = (z0 != 0) & torch.isfinite(z0)
            mask_path = os.path.join(out_dir, f'mask_epoch{epoch}.nii.gz')
            save_mask_nifti(mask0, mask_path, dataset.ref_affine, dataset.ref_header)

    return model, dataset


def sample_after_train(model: nn.Module, dataset: AtlasBankDataset, out_dir: str, ode_steps: int, dim: int,
                       sample_seed: int = None, sample_tag: str = None, target_sample: bool = False,
                       beta_eps: float = 1e-4, no_mask: bool = False,
                       use_diffusers_unet: bool = False, target_tail: bool = False):
    model.eval()
    device = next(model.parameters()).device
    print('Sampling from trained flow...', flush=True)
    if sample_seed is not None:
        torch.manual_seed(sample_seed)
    # start from Gaussian noise and integrate dX/dt = u_theta(t, X) with RK2.
    ref = dataset[0].to(device)
    x = torch.randn_like(ref).unsqueeze(0)
    mask = dataset.ref_mask.to(device).unsqueeze(0)
    if not no_mask:
        x = x * mask
    z = ref.unsqueeze(0)
    # keep a copy for target-only trajectory (to compare)
    x_target = x.clone()

    dt = 1.0 / ode_steps
    with torch.no_grad():
        for i in range(ode_steps):
            if dim == 2:
                t0_raw = torch.tensor((i / ode_steps), dtype=torch.float32, device=device).view(1, 1, 1, 1)
            else:
                t0_raw = torch.tensor((i / ode_steps), dtype=torch.float32, device=device).view(1, 1, 1, 1, 1)
            t0 = torch.clamp(t0_raw, max=0.95) if target_tail else t0_raw
            t0_chan = t0.expand(x.shape)
            t0_raw_chan = t0_raw.expand(x.shape)

            # first slope
            if target_sample or (target_tail and float(t0_raw.item()) > 0.95):
                u1 = flow_target(z, x, t0_raw_chan, beta_eps=beta_eps)
            else:
                if dim == 2 and use_diffusers_unet:
                    u1 = model(x, (t0.view(1) * 1000.0)).sample
                else:
                    u1 = model(torch.cat([x, t0_chan], dim=1))

            # midpoint state
            x_mid = x + 0.5 * dt * u1

            # time at midpoint 
            if dim == 2:
                t_mid_raw = torch.tensor(((i + 0.5) / ode_steps), dtype=torch.float32, device=device).view(1, 1, 1, 1)
            else:
                t_mid_raw = torch.tensor(((i + 0.5) / ode_steps), dtype=torch.float32, device=device).view(1, 1, 1, 1, 1)
            t_mid = torch.clamp(t_mid_raw, max=0.95) if target_tail else t_mid_raw
            t_mid_chan = t_mid.expand(x.shape)
            t_mid_raw_chan = t_mid_raw.expand(x.shape)

            # second slope
            if target_sample or (target_tail and float(t_mid_raw.item()) > 0.95):
                u2 = flow_target(z, x_mid, t_mid_raw_chan, beta_eps=beta_eps)
            else:
                if dim == 2 and use_diffusers_unet:
                    u2 = model(x_mid, (t_mid.view(1) * 1000.0)).sample
                else:
                    u2 = model(torch.cat([x_mid, t_mid_chan], dim=1))

            # update
            x = x + dt * u2
            if not no_mask:
                x = x * mask

            # target update for difference debugging
            u1_t = flow_target(z, x_target, t0_raw_chan, beta_eps=beta_eps)
            x_mid_t = x_target + 0.5 * dt * u1_t
            u2_t = flow_target(z, x_mid_t, t_mid_raw_chan, beta_eps=beta_eps)
            x_target = x_target + dt * u2_t
            if not no_mask:
                x_target = x_target * mask

            # save model/target images every 10 steps
            if (i + 1) % 10 == 0:
                suffix = f'_{sample_tag}' if sample_tag else ''
                x_model_snap = x.squeeze(0).detach().cpu()
                x_target_snap = x_target.squeeze(0).detach().cpu()
                model_path = os.path.join(out_dir, f'model_step{i+1}{suffix}.nii.gz')
                target_path = os.path.join(out_dir, f'target_step{i+1}{suffix}.nii.gz')
                img_model = nib.Nifti1Image(x_model_snap.squeeze(0).numpy(), dataset.ref_affine, header=dataset.ref_header)
                img_target = nib.Nifti1Image(x_target_snap.squeeze(0).numpy(), dataset.ref_affine, header=dataset.ref_header)
                nib.save(img_model, model_path)
                nib.save(img_target, target_path)

    x1_norm = x.squeeze(0).detach().cpu()

    # with percentile clipping, save normalized sample directly (0-1 scale)
    mask = dataset.ref_mask.cpu()
    x1 = torch.clamp(x1_norm, 0.0, 1.0)
    if not no_mask:
        x1[~mask] = 0

    # save sample
    suffix = f'_{sample_tag}' if sample_tag else ''
    if target_sample:
        suffix = f'{suffix}_target'
    nii_path = os.path.join(out_dir, f'sample_x1{suffix}.nii.gz')
    img = nib.Nifti1Image(x1.squeeze(0).numpy(), dataset.ref_affine, header=dataset.ref_header)
    nib.save(img, nii_path)

    # save normalized sample (same as x1 when using clipping)
    norm_path = os.path.join(out_dir, f'sample_x1_norm{suffix}.nii.gz')
    img_norm = nib.Nifti1Image(x1_norm.squeeze(0).numpy(), dataset.ref_affine, header=dataset.ref_header)
    nib.save(img_norm, norm_path)


def main():
    parser = argparse.ArgumentParser(description='Flow Matching over atlas volumes')
    parser.add_argument('--dim', type=int, choices=[2,3], default=3, help='Atlas dimensionality (2 or 3)')
    parser.add_argument('--atlas_dir', type=str, default=None, help='Atlas bank directory with .nii/.nii.gz files')
    parser.add_argument('--out_dir', required=True, type=str, help='Output directory')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--beta_eps', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--log_every', type=int, default=10, help='Print target stats every N epochs.')
    parser.add_argument('--save_samples_every', type=int, default=10, help='Save samples every N epochs.')
    parser.add_argument('--overfit_k', type=int, default=750, help='Use only K atlases (deterministic by seed). For OASIS slices, <=0 means use all.')
    parser.add_argument('--save_every', type=int, default=1)
    parser.add_argument('--sample_after_train', action='store_true')
    parser.add_argument('--sample_only', action='store_true', help='Only run sampling using a saved model in out_dir.')
    parser.add_argument('--target_sample', action='store_true', help='Use the closed-form target velocity for sampling.')
    parser.add_argument('--no_mask', action='store_true', help='Disable masking (use all voxels).')
    parser.add_argument('--no_standardize', action='store_true', help='Disable clipping/standardization (use raw data).')
    parser.add_argument('--use_diffusers_unet', action='store_true', help='Use diffusers UNet2DModel (2D only).')
    parser.add_argument('--fixed_t', type=float, default=None, help='Use a fixed t in training (debug overfit).')
    parser.add_argument('--target_tail', action='store_true', help='Use target flow for t>0.95 during sampling.')
    parser.add_argument('--oasis2d_slices', action='store_true', help='Use data/oasisdata/*/slice_norm.nii.gz')
    parser.add_argument('--downsample', type=int, default=None, help='Downsample OASIS 2D slices to NxN.')
    parser.add_argument('--resume', action='store_true', help='Resume training from out_dir checkpoints.')
    parser.add_argument('--ode_steps', type=int, default=50)
    parser.add_argument('--sample_seed', type=int, default=None, help='Random seed for sampling (deterministic noise).')
    args = parser.parse_args()

    print('Starting Flow Matching training...', flush=True)
    device = get_device()
    print(f'Using device: {device}', flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    if args.oasis2d_slices:
        args.dim = 2
        dataset = OasisSliceDataset(overfit_k=args.overfit_k, seed=args.seed, no_standardize=args.no_standardize,
                                    downsample=args.downsample)
    elif args.atlas_dir is None:
        raise ValueError('--atlas_dir is required unless --oasis2d_slices is set')

    if args.sample_only:
        if not args.oasis2d_slices:
            dataset = AtlasBankDataset(
                args.atlas_dir, dim=args.dim, overfit_k=args.overfit_k, seed=args.seed,
                no_standardize=args.no_standardize,
            )
        if args.dim == 2 and args.use_diffusers_unet:
            try:
                from diffusers import UNet2DModel
            except ImportError as exc:
                raise ImportError('diffusers is required for --use_diffusers_unet') from exc
            sample_size = tuple(dataset.ref_tensor.shape[-2:])
            block_out_channels = (64, 128, 256, 256)
            min_div = 2 ** (len(block_out_channels) - 1)
            if sample_size[0] % min_div != 0 or sample_size[1] % min_div != 0:
                raise ValueError(f'sample_size {sample_size} must be divisible by {min_div} for diffusers UNet')
            """
            model = UNet2DModel(
                sample_size=None,
                in_channels=1,
                out_channels=1,
                down_block_types=("DownBlock2D", "DownBlock2D", "DownBlock2D", "DownBlock2D"),
                up_block_types=("UpBlock2D", "UpBlock2D", "UpBlock2D", "UpBlock2D"),
                block_out_channels=(64, 128, 256, 512),
                norm_num_groups=8,
            )
            """
            model = UNet2DModel(
                sample_size=sample_size,
                in_channels=1,
                out_channels=1,
                layers_per_block=2,
                down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
                up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
                block_out_channels=block_out_channels,
                norm_num_groups=8,
                resnet_time_scale_shift="scale_shift",
            )
        else:
            model = UNet2D(in_ch=2, base_ch=16, out_ch=1) if args.dim == 2 else UNet3D(in_ch=2, base_ch=16, out_ch=1)
        model.to(device)
        if not args.target_sample:
            model_path = os.path.join(args.out_dir, 'model.pt')
            if not os.path.isfile(model_path):
                raise FileNotFoundError(f'Model checkpoint not found: {model_path}')
            model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        model, dataset = train(
            atlas_dir=args.atlas_dir,
            out_dir=args.out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            beta_eps=args.beta_eps,
            save_every=args.save_every,
            seed=args.seed,
            dim=args.dim,
            overfit_k=args.overfit_k,
            log_every=args.log_every,
            save_samples_every=args.save_samples_every,
            ode_steps=args.ode_steps,
            sample_seed=args.sample_seed,
            target_sample=args.target_sample,
            no_standardize=args.no_standardize,
            no_mask=args.no_mask,
            use_diffusers_unet=args.use_diffusers_unet,
            fixed_t=args.fixed_t,
            target_tail=args.target_tail,
            oasis2d_slices=args.oasis2d_slices,
            downsample=args.downsample,
            resume=args.resume,
        )

    if args.sample_after_train or args.sample_only:
        sample_after_train(
            model, dataset, args.out_dir, args.ode_steps, args.dim,
            sample_seed=args.sample_seed, target_sample=args.target_sample, beta_eps=args.beta_eps,
            no_mask=args.no_mask, use_diffusers_unet=args.use_diffusers_unet,
            target_tail=args.target_tail,
        )

if __name__ == '__main__':
    main()
