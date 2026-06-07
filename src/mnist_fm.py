import argparse
import csv
import os
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms, utils as tv_utils


PATH_EPS = 0.05


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normalize_with_stats(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    std = torch.clamp(std, min=1e-6)
    return (x - mean) / std


def denormalize_with_stats(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return x * std + mean


def save_atomic_torch(obj, path: str) -> None:
    tmp_path = f"{path}.tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


class ImageDataset(Dataset):
    def __init__(self, data_dir: str, train: bool = True, download: bool = True,
                 overfit_k: int = None, seed: int = 0, no_standardize: bool = False,
                 dataset_name: str = "mnist"):
        if dataset_name == "cifar10":
            self.dataset = datasets.CIFAR10(
                root=data_dir,
                train=train,
                download=download,
                transform=transforms.ToTensor(),
            )
            self.channels = 3
            self.sample_size = (32, 32)
        else:
            self.dataset = datasets.MNIST(
                root=data_dir,
                train=train,
                download=download,
                transform=transforms.ToTensor(),
            )
            self.channels = 1
            self.sample_size = (28, 28)
        self.num_classes = len(getattr(self.dataset, "classes", [])) or 10
        self.indices = list(range(len(self.dataset)))
        if overfit_k is not None:
            if overfit_k > 0:
                if overfit_k > len(self.indices):
                    raise ValueError(f'overfit_k={overfit_k} exceeds dataset size {len(self.indices)}')
                rng = np.random.default_rng(seed)
                self.indices = sorted(rng.choice(self.indices, size=overfit_k, replace=False))
        self.labels = [int(self.dataset[idx][1]) for idx in self.indices]

        self.no_standardize = no_standardize
        self.dataset_name = dataset_name
        self.global_mean, self.global_std = self._compute_global_stats()

    def _compute_global_stats(self) -> Tuple[torch.Tensor, torch.Tensor]:
        print(f'Computing global mean/std over {self.dataset_name}...', flush=True)
        total_sum = 0.0
        total_sumsq = 0.0
        total_count = 0
        for idx in self.indices:
            x, _ = self.dataset[idx]
            x = x.double()
            total_sum += x.sum().item()
            total_sumsq += (x * x).sum().item()
            total_count += x.numel()
        mean = total_sum / max(total_count, 1)
        var = (total_sumsq / max(total_count, 1)) - (mean * mean)
        std = float(np.sqrt(max(var, 1e-12)))
        print(f'Global mean/std: {mean:.6g}, {std:.6g}', flush=True)
        return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        x, label = self.dataset[self.indices[idx]]
        if not self.no_standardize:
            x = normalize_with_stats(x, self.global_mean, self.global_std)
        return x, int(label)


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
    alpha = t
    alpha_dot = 1.0
    beta = torch.sqrt((1.0 - t) ** 2 + (PATH_EPS ** 2))
    beta_safe = torch.clamp(beta, min=beta_eps)
    beta_dot = -(1.0 - t) / beta_safe

    coef_z = alpha_dot - (beta_dot / beta_safe) * alpha
    coef_x = beta_dot / beta_safe
    return coef_z * z + coef_x * x_t


def train(data_dir: str, out_dir: str, epochs: int, batch_size: int, lr: float,
          beta_eps: float, save_every: int, seed: int, overfit_k: int, download: bool,
          no_standardize: bool = False, fixed_t: float = None, log_every: int = 10,
          save_samples_every: int = 10, ode_steps: int = 50, sample_seed: int = None,
          target_sample: bool = False, target_tail: bool = False,
          no_mask: bool = False, use_diffusers_unet: bool = False,
          dataset_name: str = "mnist", resume: bool = False,
          sample_class: Optional[int] = None) -> Tuple[nn.Module, ImageDataset]:
    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    device = get_device()
    print(f'Using device: {device}', flush=True)

    print('Initializing dataset and dataloader...', flush=True)
    dataset = ImageDataset(
        data_dir, train=True, download=download, overfit_k=overfit_k, seed=seed,
        no_standardize=no_standardize, dataset_name=dataset_name,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    print('Initializing model and optimizer...', flush=True)
    if use_diffusers_unet:
        try:
            from diffusers import UNet2DModel
        except ImportError as exc:
            raise ImportError('diffusers is required for --use_diffusers_unet') from exc
        sample_size = dataset.sample_size
        block_out_channels = (64, 128, 256)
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
            in_channels=dataset.channels,
            out_channels=dataset.channels,
            layers_per_block=2,
            down_block_types=("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
            up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
            block_out_channels=block_out_channels,
            norm_num_groups=8,
            resnet_time_scale_shift="scale_shift",
            num_class_embeds=dataset.num_classes,
        )
    else:
        model = UNet2D(in_ch=dataset.channels + 1, base_ch=16, out_ch=dataset.channels)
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
            try:
                model.load_state_dict(torch.load(model_path, map_location=device))
            except Exception as exc:
                print(f'Failed to load model checkpoint ({exc}); starting fresh.', flush=True)
                resume = False
            if resume:
                try:
                    optimizer.load_state_dict(torch.load(optim_path, map_location=device))
                except Exception as exc:
                    print(f'Failed to load optimizer checkpoint ({exc}); reinitializing optimizer.', flush=True)
                    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
                try:
                    state = torch.load(state_path, map_location='cpu')
                    start_epoch = int(state.get('epoch', 0)) + 1
                    global_step = int(state.get('global_step', 0))
                except Exception as exc:
                    print(f'Failed to load train_state ({exc}); continuing from epoch 1.', flush=True)
                    start_epoch = 1
                    global_step = 0

    if not os.path.isfile(log_path):
        with open(log_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'step', 'loss'])

    for epoch in range(start_epoch, epochs + 1):
        print(f'Starting epoch {epoch}/{epochs}', flush=True)
        for batch_idx, batch in enumerate(loader, start=1):
            print(f'Epoch {epoch} batch {batch_idx}/{len(loader)}', flush=True)
            z, labels = batch
            z = z.to(device)
            labels = labels.to(device=device, dtype=torch.long)
            t = torch.rand((z.shape[0], 1, 1, 1), device=device)
            t = 1.0 - torch.pow(1.0 - t, 2.0)
            if target_tail:
                t = torch.clamp(t, max=0.95)
            if fixed_t is not None:
                t = torch.full_like(t, float(fixed_t))
            eps = torch.randn_like(z)
            mask = (z != 0) & torch.isfinite(z)
            if no_mask:
                mask = torch.ones_like(mask, dtype=torch.bool)
            if not no_mask:
                eps = eps * mask
            beta = torch.sqrt((1.0 - t) ** 2 + (PATH_EPS ** 2))
            x_t = t * z + beta * eps
            if not no_mask:
                x_t = x_t * mask
 

            target = flow_target(z, x_t, t, beta_eps)
            if not no_mask:
                target = target * mask
            if use_diffusers_unet:
                t_model = (t.view(z.shape[0]) * 1000.0)
                u_hat = model(x_t, t_model, class_labels=labels).sample
            else:
                t_chan = t.expand(x_t.shape)
                u_hat = model(torch.cat([x_t, t_chan], dim=1))
            loss = F.mse_loss(u_hat[mask], target[mask])

            for i in range(z.shape[0]):
                t_i = float(t.view(z.shape[0])[i].item())
                bin_idx = min(n_bins - 1, int(t_i * n_bins))
                u_i = u_hat[i].view(-1)
                v_i = target[i].view(-1)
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

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            global_step += 1
            with open(log_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([epoch, global_step, float(loss.detach().cpu().item())])

        if epoch % save_every == 0:
            save_atomic_torch(model.state_dict(), os.path.join(out_dir, 'model.pt'))
            save_atomic_torch(optimizer.state_dict(), os.path.join(out_dir, 'optimizer.pt'))
            save_atomic_torch({'epoch': epoch, 'global_step': global_step}, os.path.join(out_dir, 'train_state.pt'))
        if save_samples_every and epoch % save_samples_every == 0:
            sample_after_train(
                model, dataset, out_dir, ode_steps, sample_seed,
                target_sample=target_sample, target_tail=target_tail, beta_eps=beta_eps,
                sample_tag=f'epoch{epoch}', no_mask=no_mask, use_diffusers_unet=use_diffusers_unet,
                sample_class=sample_class,
            )

    return model, dataset


def sample_after_train(model: nn.Module, dataset: ImageDataset, out_dir: str, ode_steps: int, sample_seed: int = None,
                       target_sample: bool = False, target_tail: bool = False, beta_eps: float = 1e-4,
                       sample_tag: str = None, use_diffusers_unet: bool = False, no_mask: bool = False,
                       sample_class: Optional[int] = None):
    model.eval()
    device = next(model.parameters()).device
    print('Sampling from trained flow...', flush=True)
    if sample_seed is not None:
        torch.manual_seed(sample_seed)

    ref_idx = 0
    ref_label = dataset.labels[ref_idx]
    if sample_class is not None:
        if not 0 <= sample_class < dataset.num_classes:
            raise ValueError(f'class label {sample_class} is out of range [0, {dataset.num_classes - 1}]')
        try:
            ref_idx = dataset.labels.index(sample_class)
        except ValueError as exc:
            raise ValueError(f'No sample with class label {sample_class} found in the selected dataset split.') from exc
        ref_label = sample_class

    ref, _ = dataset.dataset[dataset.indices[ref_idx]]
    if not dataset.no_standardize:
        ref = normalize_with_stats(ref, dataset.global_mean, dataset.global_std)
    ref = ref.to(device)
    x = torch.randn_like(ref).unsqueeze(0)
    z = ref.unsqueeze(0)
    class_labels = torch.tensor([ref_label], dtype=torch.long, device=device)
    mask = (ref != 0) & torch.isfinite(ref)
    if not no_mask:
        x = x * mask

    dt = 1.0 / ode_steps
    with torch.no_grad():
        for i in range(ode_steps):
            t0_raw = torch.tensor((i / ode_steps), dtype=torch.float32, device=device).view(1, 1, 1, 1)
            t0 = torch.clamp(t0_raw, max=0.95) if target_tail else t0_raw
            t0_chan = t0.expand(x.shape)
            if target_sample or (target_tail and float(t0_raw.item()) > 0.95):
                u1 = flow_target(z, x, t0_raw.expand(x.shape), beta_eps=beta_eps)
            else:
                if use_diffusers_unet:
                    u1 = model(x, (t0.view(1) * 1000.0), class_labels=class_labels).sample
                else:
                    u1 = model(torch.cat([x, t0_chan], dim=1))

            x_mid = x + 0.5 * dt * u1
            t_mid_raw = torch.tensor(((i + 0.5) / ode_steps), dtype=torch.float32, device=device).view(1, 1, 1, 1)
            t_mid = torch.clamp(t_mid_raw, max=0.95) if target_tail else t_mid_raw
            t_mid_chan = t_mid.expand(x.shape)
            if target_sample or (target_tail and float(t_mid_raw.item()) > 0.95):
                u2 = flow_target(z, x_mid, t_mid_raw.expand(x.shape), beta_eps=beta_eps)
            else:
                if use_diffusers_unet:
                    u2 = model(x_mid, (t_mid.view(1) * 1000.0), class_labels=class_labels).sample
                else:
                    u2 = model(torch.cat([x_mid, t_mid_chan], dim=1))

            x = x + dt * u2
            if not no_mask:
                x = x * mask

    x1_norm = x.squeeze(0).detach().cpu()
    if dataset.no_standardize:
        x1 = x1_norm
    else:
        x1 = denormalize_with_stats(x1_norm, dataset.global_mean, dataset.global_std)
    if not no_mask:
        x1 = x1 * mask.cpu()

    os.makedirs(out_dir, exist_ok=True)
    suffix = f'_{sample_tag}' if sample_tag else ''
    save_atomic_torch(x1_norm, os.path.join(out_dir, f'sample_x1_norm{suffix}.pt'))

    grid = tv_utils.make_grid(x1.unsqueeze(0), nrow=1, normalize=True, value_range=(0, 1))
    tv_utils.save_image(grid, os.path.join(out_dir, f'sample_x1{suffix}.png'))


def main():
    parser = argparse.ArgumentParser(description='Flow Matching over MNIST/CIFAR10')
    parser.add_argument('--data_dir', required=True, type=str, help='Dataset directory')
    parser.add_argument('--out_dir', required=True, type=str, help='Output directory')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--beta_eps', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--log_every', type=int, default=10, help='Print target stats every N epochs.')
    parser.add_argument('--save_samples_every', type=int, default=10, help='Save samples every N epochs.')
    parser.add_argument('--save_every', type=int, default=1)
    parser.add_argument('--sample_after_train', action='store_true')
    parser.add_argument('--sample_only', action='store_true', help='Only run sampling using a saved model in out_dir.')
    parser.add_argument('--ode_steps', type=int, default=50)
    parser.add_argument('--sample_seed', type=int, default=None, help='Random seed for sampling (deterministic noise).')
    parser.add_argument('--overfit_k', type=int, default=750, help='Use only K samples (deterministic by seed). <=0 means use all.')
    parser.add_argument('--download', action='store_true', help='Download dataset if missing')
    parser.add_argument('--no_standardize', action='store_true', help='Disable global normalization (use raw data).')
    parser.add_argument('--fixed_t', type=float, default=None, help='Use a fixed t in training (debug overfit).')
    parser.add_argument('--target_sample', action='store_true', help='Use the closed-form target velocity for sampling.')
    parser.add_argument('--target_tail', action='store_true', help='Use target flow for t>0.95 during sampling.')
    parser.add_argument('--no_mask', action='store_true', help='Disable masking (use all pixels).')
    parser.add_argument('--use_diffusers_unet', action='store_true', help='Use diffusers UNet2DModel.')
    parser.add_argument('--sample_class', type=int, default=None, help='Class label to condition on during sampling.')
    parser.add_argument('--cifar', action='store_true', help='Use CIFAR-10 instead of MNIST.')
    parser.add_argument('--resume', action='store_true', help='Resume training from out_dir checkpoints.')
    args = parser.parse_args()

    print('Starting MNIST Flow Matching training...', flush=True)
    device = get_device()
    print(f'Using device: {device}', flush=True)
    dataset_name = "cifar10" if args.cifar else "mnist"
    if args.sample_only:
        dataset = ImageDataset(
            args.data_dir, train=True, download=args.download, overfit_k=args.overfit_k, seed=args.seed,
            no_standardize=args.no_standardize, dataset_name=dataset_name,
        )
        if args.use_diffusers_unet:
            try:
                from diffusers import UNet2DModel
            except ImportError as exc:
                raise ImportError('diffusers is required for --use_diffusers_unet') from exc
            sample_size = dataset.sample_size
            block_out_channels = (64, 128, 256)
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
                in_channels=dataset.channels,
                out_channels=dataset.channels,
                layers_per_block=2,
                down_block_types=("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
                up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
                block_out_channels=block_out_channels,
                norm_num_groups=8,
                resnet_time_scale_shift="scale_shift",
                num_class_embeds=dataset.num_classes,
            )
        else:
            model = UNet2D(in_ch=dataset.channels + 1, base_ch=16, out_ch=dataset.channels)
        model.to(device)
        if not args.target_sample:
            model_path = os.path.join(args.out_dir, 'model.pt')
            if not os.path.isfile(model_path):
                raise FileNotFoundError(f'Model checkpoint not found: {model_path}')
            model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        model, dataset = train(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            beta_eps=args.beta_eps,
            save_every=args.save_every,
            seed=args.seed,
            overfit_k=args.overfit_k,
            download=args.download,
            no_standardize=args.no_standardize,
            fixed_t=args.fixed_t,
            log_every=args.log_every,
            save_samples_every=args.save_samples_every,
            ode_steps=args.ode_steps,
            sample_seed=args.sample_seed,
            target_sample=args.target_sample,
            target_tail=args.target_tail,
            no_mask=args.no_mask,
            use_diffusers_unet=args.use_diffusers_unet,
            dataset_name=dataset_name,
            resume=args.resume,
            sample_class=args.sample_class,
        )

    if args.sample_after_train or args.sample_only:
        sample_after_train(
            model, dataset, args.out_dir, args.ode_steps, args.sample_seed,
            target_sample=args.target_sample, target_tail=args.target_tail, beta_eps=args.beta_eps,
            use_diffusers_unet=args.use_diffusers_unet, no_mask=args.no_mask,
            sample_class=args.sample_class,
        )


if __name__ == '__main__':
    main()
