import argparse
import csv
import os
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms, utils as tv_utils


PATH_EPS = 0.05
LATENT_CHANNELS = 16
CROSS_ATTENTION_DIM = 64
MASK_THRESHOLD = 0.5
AE_RECON_TARGET = 1e-7
SAMPLE_UPSAMPLE_FACTOR = 2.0


def ae_model_path(out_dir: str) -> str:
    return os.path.join(out_dir, "ae_model.pt")


def ae_optimizer_path(out_dir: str) -> str:
    return os.path.join(out_dir, "ae_optimizer.pt")


def ae_state_path(out_dir: str) -> str:
    return os.path.join(out_dir, "ae_train_state.pt")


def latent_stats_path(out_dir: str) -> str:
    return os.path.join(out_dir, "latent_stats.pt")


def latent_condition_tag(condition_mode: str) -> str:
    return f"latent_{condition_mode}"


def fm_model_path(out_dir: str, condition_mode: str) -> str:
    return os.path.join(out_dir, f"model_{latent_condition_tag(condition_mode)}.pt")


def fm_optimizer_path(out_dir: str, condition_mode: str) -> str:
    return os.path.join(out_dir, f"optimizer_{latent_condition_tag(condition_mode)}.pt")


def fm_state_path(out_dir: str, condition_mode: str) -> str:
    return os.path.join(out_dir, f"train_state_{latent_condition_tag(condition_mode)}.pt")


def fm_log_path(out_dir: str, condition_mode: str) -> str:
    return os.path.join(out_dir, f"train_log_{latent_condition_tag(condition_mode)}.csv")


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_atomic_torch(obj, path: str) -> None:
    tmp_path = f"{path}.tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def group_count(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


def compute_sdf_from_mask(mask: np.ndarray) -> np.ndarray:
    inside = mask.astype(bool)
    outside = ~inside
    dist_inside = distance_transform_edt(inside)
    dist_outside = distance_transform_edt(outside)
    return (dist_outside - dist_inside).astype(np.float32)


def flow_target(z: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor, beta_eps: float) -> torch.Tensor:
    alpha = t
    alpha_dot = 1.0
    beta = torch.sqrt((1.0 - t) ** 2 + (PATH_EPS ** 2))
    beta_safe = torch.clamp(beta, min=beta_eps)
    beta_dot = -(1.0 - t) / beta_safe

    coef_z = alpha_dot - (beta_dot / beta_safe) * alpha
    coef_x = beta_dot / beta_safe
    return coef_z * z + coef_x * x_t


def tensor_to_mask_image(x: torch.Tensor) -> torch.Tensor:
    return (x <= 0).to(torch.float32)


def tensor_to_curve_image(x: torch.Tensor) -> torch.Tensor:
    inside = (x <= 0).to(torch.float32)
    eroded = 1.0 - F.max_pool2d(1.0 - inside, kernel_size=3, stride=1, padding=1)
    boundary = torch.clamp(inside - eroded, min=0.0, max=1.0)
    return boundary


class MnistSDFDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        train: bool = True,
        download: bool = True,
        overfit_k: Optional[int] = None,
        seed: int = 0,
        mask_threshold: float = MASK_THRESHOLD,
    ):
        dataset = datasets.MNIST(
            root=data_dir,
            train=train,
            download=download,
            transform=transforms.ToTensor(),
        )
        indices = list(range(len(dataset)))
        if overfit_k is not None and overfit_k > 0:
            if overfit_k > len(indices):
                raise ValueError(f"overfit_k={overfit_k} exceeds dataset size {len(indices)}")
            rng = np.random.default_rng(seed)
            indices = sorted(rng.choice(indices, size=overfit_k, replace=False))

        self.images = []
        self.labels = []
        raw_sdfs = []
        self.masks = []
        for idx in indices:
            image, label = dataset[idx]
            image = image.to(torch.float32)
            mask = (image >= mask_threshold).to(torch.uint8)
            sdf = compute_sdf_from_mask(mask.squeeze(0).numpy())
            self.images.append(image)
            self.labels.append(int(label))
            self.masks.append(mask)
            raw_sdfs.append(sdf)

        self.num_classes = 10
        self.sample_size = (28, 28)
        self.latent_size = (14, 14)
        self.sdf_scale = max(float(np.max(np.abs(sdf))) for sdf in raw_sdfs)
        self.sdf_scale = max(self.sdf_scale, 1e-6)
        self.sdfs = [torch.from_numpy(sdf / self.sdf_scale).unsqueeze(0) for sdf in raw_sdfs]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        return self.images[idx], self.labels[idx], self.sdfs[idx], self.masks[idx]

    def model_sdf_to_world_sdf(self, sdf: np.ndarray) -> np.ndarray:
        return np.asarray(sdf, dtype=np.float32) * self.sdf_scale


class ConvNormAct2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1),
            nn.GroupNorm(group_count(out_ch), out_ch),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SDFAutoencoder2D(nn.Module):
    def __init__(self, latent_channels: int = LATENT_CHANNELS):
        super().__init__()
        self.enc_in = nn.Sequential(
            ConvNormAct2d(1, 32),
            ConvNormAct2d(32, 32),
        )
        self.enc_down1 = nn.Sequential(
            ConvNormAct2d(32, 64, stride=2),
            ConvNormAct2d(64, 64),
        )
        self.enc_out = nn.Conv2d(64, latent_channels, kernel_size=1)

        self.dec_in = nn.Sequential(
            nn.Conv2d(latent_channels, 64, kernel_size=3, padding=1),
            nn.GroupNorm(group_count(64), 64),
            nn.SiLU(),
        )
        self.dec_up1 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.GroupNorm(group_count(32), 32),
            nn.SiLU(),
            ConvNormAct2d(32, 32),
        )
        self.dec_out = nn.Conv2d(32, 1, kernel_size=3, padding=1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.enc_in(x)
        x = self.enc_down1(x)
        return self.enc_out(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = self.dec_in(z)
        z = self.dec_up1(z)
        return self.dec_out(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


class ImageConditionEncoder2D(nn.Module):
    def __init__(self, cond_dim: int = CROSS_ATTENTION_DIM):
        super().__init__()
        self.enc = nn.Sequential(
            ConvNormAct2d(1, 32),
            ConvNormAct2d(32, 32, stride=2),
            ConvNormAct2d(32, 64, stride=2),
            ConvNormAct2d(64, 64),
        )
        self.proj = nn.Conv2d(64, cond_dim, kernel_size=1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        feat = self.proj(self.enc(image))
        b, c, h, w = feat.shape
        return feat.view(b, c, h * w).transpose(1, 2)


class DiffusersLatentUNet2D(nn.Module):
    def __init__(self, condition_mode: str, num_classes: int = 10, latent_channels: int = LATENT_CHANNELS):
        super().__init__()
        try:
            from diffusers import UNet2DConditionModel
        except ImportError as exc:
            raise ImportError("diffusers is required for mnistCurve.py") from exc

        self.condition_mode = condition_mode
        self.cross_attention_dim = CROSS_ATTENTION_DIM
        self.unet = UNet2DConditionModel(
            sample_size=14,
            in_channels=latent_channels,
            out_channels=latent_channels,
            layers_per_block=2,
            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
            block_out_channels=(64, 128),
            norm_num_groups=8,
            cross_attention_dim=self.cross_attention_dim,
            attention_head_dim=8,
        )
        self.label_embed = None
        if condition_mode in {"digit_only", "image_and_digit"}:
            self.label_embed = nn.Embedding(num_classes, self.cross_attention_dim)

    def build_encoder_hidden_states(
        self,
        image_tokens: Optional[torch.Tensor],
        class_labels: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        tokens = []
        if self.condition_mode in {"image_only", "image_and_digit"}:
            if image_tokens is None:
                raise ValueError(f"{self.condition_mode} requires image conditioning tokens.")
            tokens.append(image_tokens.to(device=device, dtype=dtype))
        if self.condition_mode in {"digit_only", "image_and_digit"}:
            if class_labels is None or self.label_embed is None:
                raise ValueError(f"{self.condition_mode} requires digit labels.")
            tokens.append(self.label_embed(class_labels).unsqueeze(1).to(dtype=dtype))
        if not tokens:
            return torch.zeros((batch_size, 1, self.cross_attention_dim), device=device, dtype=dtype)
        return torch.cat(tokens, dim=1)

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        image_tokens: Optional[torch.Tensor] = None,
        class_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        encoder_hidden_states = self.build_encoder_hidden_states(
            image_tokens=image_tokens,
            class_labels=class_labels,
            batch_size=sample.shape[0],
            device=sample.device,
            dtype=sample.dtype,
        )
        return self.unet(sample=sample, timestep=timestep, encoder_hidden_states=encoder_hidden_states).sample


class LatentMnistDataset(Dataset):
    def __init__(
        self,
        base_dataset: MnistSDFDataset,
        ae_model: SDFAutoencoder2D,
        latent_mean: torch.Tensor,
        latent_std: torch.Tensor,
        surface_band: float,
        loss_mode: str,
        device: torch.device,
    ):
        self.base_dataset = base_dataset
        self.latent_mean = latent_mean.cpu()
        self.latent_std = latent_std.cpu()
        self.loss_mode = loss_mode
        self.entries = []

        ae_model.eval()
        surface_band_model = float(surface_band) / base_dataset.sdf_scale
        with torch.no_grad():
            for idx in range(len(base_dataset)):
                image, label, sdf, _ = base_dataset[idx]
                latent = ae_model.encode(sdf.unsqueeze(0).to(device=device, dtype=torch.float32)).detach().cpu()
                latent_norm = (latent - self.latent_mean) / self.latent_std
                if loss_mode == "regular":
                    surface_hint = torch.ones((1, 1, *latent_norm.shape[-2:]), dtype=torch.float32)
                else:
                    near_surface = (torch.abs(sdf) <= surface_band_model).to(torch.float32).unsqueeze(0)
                    surface_hint = F.interpolate(
                        near_surface,
                        size=latent_norm.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                self.entries.append(
                    {
                        "image": image,
                        "label": int(label),
                        "latent": latent_norm.squeeze(0),
                        "surface_hint": surface_hint.squeeze(0),
                        "sdf": sdf,
                    }
                )

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        entry = self.entries[idx]
        return entry["image"], entry["label"], entry["latent"], entry["surface_hint"], entry["sdf"]

    def get_reference(self, sample_index: int = 0) -> Tuple[torch.Tensor, int, torch.Tensor]:
        entry = self.entries[sample_index % len(self.entries)]
        return entry["image"], entry["label"], entry["latent"]

    def denormalize_latent(self, latent: torch.Tensor) -> torch.Tensor:
        mean = self.latent_mean.to(device=latent.device, dtype=latent.dtype)
        std = self.latent_std.to(device=latent.device, dtype=latent.dtype)
        return latent * std + mean


def compute_latent_stats(dataset: MnistSDFDataset, ae_model: SDFAutoencoder2D, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    ae_model.eval()
    sum_latent = None
    sumsq_latent = None
    total_count = 0
    with torch.no_grad():
        for idx in range(len(dataset)):
            _, _, sdf, _ = dataset[idx]
            latent = ae_model.encode(sdf.unsqueeze(0).to(device=device, dtype=torch.float32))
            latent_cpu = latent.detach().cpu()
            dims = (0, 2, 3)
            latent_sum = latent_cpu.sum(dim=dims)
            latent_sumsq = (latent_cpu * latent_cpu).sum(dim=dims)
            if sum_latent is None:
                sum_latent = latent_sum
                sumsq_latent = latent_sumsq
            else:
                sum_latent += latent_sum
                sumsq_latent += latent_sumsq
            total_count += latent_cpu.shape[0] * latent_cpu.shape[2] * latent_cpu.shape[3]
    mean = sum_latent / max(total_count, 1)
    var = (sumsq_latent / max(total_count, 1)) - (mean * mean)
    std = torch.sqrt(torch.clamp(var, min=1e-6))
    return mean.view(1, -1, 1, 1), std.view(1, -1, 1, 1)


def save_latent_stats(out_dir: str, mean: torch.Tensor, std: torch.Tensor) -> None:
    save_atomic_torch({"mean": mean.cpu(), "std": std.cpu()}, latent_stats_path(out_dir))


def load_latent_stats(out_dir: str) -> Tuple[torch.Tensor, torch.Tensor]:
    stats = torch.load(latent_stats_path(out_dir), map_location="cpu")
    return stats["mean"], stats["std"]


def compute_loss_weights(
    z: torch.Tensor,
    t: torch.Tensor,
    loss_mode: str,
    surface_band: float,
    surface_weight: float,
    time_weight: float,
) -> torch.Tensor:
    weights = torch.ones_like(z)
    if loss_mode in {"surface", "surface_time"}:
        near_surface = (torch.abs(z) <= surface_band).to(z.dtype)
        weights = weights + surface_weight * near_surface
    if loss_mode == "surface_time":
        weights = weights * (1.0 + time_weight * t)
    return weights


def load_ae_checkpoint(model: nn.Module, out_dir: str, device: torch.device) -> None:
    path = ae_model_path(out_dir)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Autoencoder checkpoint not found: {path}")
    model.load_state_dict(torch.load(path, map_location=device))


def save_sample_snapshot(
    sdf_model: torch.Tensor,
    cond_image: torch.Tensor,
    out_dir: str,
    condition_mode: str,
    suffix: str,
    sdf_scale: float,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    sdf_model = F.interpolate(
        sdf_model,
        scale_factor=SAMPLE_UPSAMPLE_FACTOR,
        mode="nearest",
    )
    cond_image = F.interpolate(
        cond_image.unsqueeze(0),
        scale_factor=SAMPLE_UPSAMPLE_FACTOR,
        mode="nearest",
    ).squeeze(0)
    sdf_world = sdf_model.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32) * sdf_scale
    tag = latent_condition_tag(condition_mode)
    torch.save(torch.from_numpy(sdf_world), os.path.join(out_dir, f"sample_sdf_{tag}{suffix}.pt"))
    sdf_model_cpu = torch.from_numpy(sdf_world).unsqueeze(0).unsqueeze(0) / sdf_scale
    curve_img = tensor_to_curve_image(sdf_model_cpu)
    tv_utils.save_image(curve_img, os.path.join(out_dir, f"sample_curve_{tag}{suffix}.png"))
    tv_utils.save_image(cond_image.unsqueeze(0), os.path.join(out_dir, f"cond_image_{tag}{suffix}.png"))


def train_autoencoder(
    data_dir: str,
    out_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    save_every: int,
    seed: int,
    download: bool,
    overfit_k: Optional[int],
    loss_mode: str,
    surface_band: float,
    surface_weight: float,
    resume: bool,
) -> Tuple[SDFAutoencoder2D, MnistSDFDataset, float]:
    if loss_mode == "surface_time":
        raise ValueError("surface_time is only supported for latent flow matching, not AE training.")

    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    device = get_device()
    print(f"Using device: {device}", flush=True)

    dataset = MnistSDFDataset(data_dir=data_dir, train=True, download=download, overfit_k=overfit_k, seed=seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    model = SDFAutoencoder2D().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    log_path = os.path.join(out_dir, "ae_train_log.csv")
    if not resume:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "step", "loss"])

    start_epoch = 1
    global_step = 0
    if resume and all(os.path.isfile(p) for p in (ae_model_path(out_dir), ae_optimizer_path(out_dir), ae_state_path(out_dir))):
        print("Resuming AE from checkpoint...", flush=True)
        model.load_state_dict(torch.load(ae_model_path(out_dir), map_location=device))
        optimizer.load_state_dict(torch.load(ae_optimizer_path(out_dir), map_location=device))
        state = torch.load(ae_state_path(out_dir), map_location="cpu")
        start_epoch = int(state.get("epoch", 0)) + 1
        global_step = int(state.get("global_step", 0))

    surface_band_model = surface_band / dataset.sdf_scale
    last_loss = float("inf")
    for epoch in range(start_epoch, epochs + 1):
        print(f"Starting AE epoch {epoch}/{epochs}", flush=True)
        for batch_idx, (_, _, sdf, _) in enumerate(loader, start=1):
            sdf = sdf.to(device=device, dtype=torch.float32)
            recon = model(sdf)
            weights = compute_loss_weights(
                z=sdf,
                t=torch.zeros((sdf.shape[0], 1, 1, 1), device=device),
                loss_mode=loss_mode,
                surface_band=surface_band_model,
                surface_weight=surface_weight,
                time_weight=0.0,
            )
            loss = (weights * (recon - sdf) ** 2).mean()
            last_loss = float(loss.detach().cpu().item())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            global_step += 1
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([epoch, global_step, float(loss.detach().cpu().item())])

            if batch_idx == 1:
                print(
                    f"[ae epoch {epoch}] loss={loss.item():.6f} "
                    f"recon(mean={recon.mean().item():.3g}, std={recon.std().item():.3g})",
                    flush=True,
                )

        if epoch % save_every == 0:
            save_atomic_torch(model.state_dict(), ae_model_path(out_dir))
            save_atomic_torch(optimizer.state_dict(), ae_optimizer_path(out_dir))
            save_atomic_torch({"epoch": epoch, "global_step": global_step}, ae_state_path(out_dir))
            mean, std = compute_latent_stats(dataset, model, device)
            save_latent_stats(out_dir, mean, std)

    mean, std = compute_latent_stats(dataset, model, device)
    save_latent_stats(out_dir, mean, std)
    print(f"Final AE recon loss: {last_loss:.8g}", flush=True)
    return model, dataset, last_loss


def train_latent_fm(
    data_dir: str,
    out_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    beta_eps: float,
    save_every: int,
    seed: int,
    download: bool,
    overfit_k: Optional[int],
    loss_mode: str,
    surface_band: float,
    surface_weight: float,
    time_weight: float,
    condition_mode: str,
    sample_seed: Optional[int],
    save_samples_every: int,
    ode_steps: int,
    resume: bool,
    log_every: int,
) -> Tuple[DiffusersLatentUNet2D, ImageConditionEncoder2D, LatentMnistDataset]:
    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    device = get_device()
    print(f"Using device: {device}", flush=True)

    base_dataset = MnistSDFDataset(data_dir=data_dir, train=True, download=download, overfit_k=overfit_k, seed=seed)
    ae_model = SDFAutoencoder2D().to(device)
    load_ae_checkpoint(ae_model, out_dir, device)
    try:
        latent_mean, latent_std = load_latent_stats(out_dir)
    except FileNotFoundError:
        latent_mean, latent_std = compute_latent_stats(base_dataset, ae_model, device)
        save_latent_stats(out_dir, latent_mean, latent_std)

    latent_dataset = LatentMnistDataset(
        base_dataset=base_dataset,
        ae_model=ae_model,
        latent_mean=latent_mean,
        latent_std=latent_std,
        surface_band=surface_band,
        loss_mode=loss_mode,
        device=device,
    )
    loader = DataLoader(latent_dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    image_encoder = ImageConditionEncoder2D().to(device)
    model = DiffusersLatentUNet2D(condition_mode=condition_mode, latent_channels=LATENT_CHANNELS).to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(image_encoder.parameters()),
        lr=lr,
    )

    log_path = fm_log_path(out_dir, condition_mode)
    if not resume:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "step", "loss"])

    start_epoch = 1
    global_step = 0
    if resume and all(
        os.path.isfile(p)
        for p in (
            fm_model_path(out_dir, condition_mode),
            fm_optimizer_path(out_dir, condition_mode),
            fm_state_path(out_dir, condition_mode),
        )
    ):
        print("Resuming latent FM from checkpoint...", flush=True)
        ckpt = torch.load(fm_model_path(out_dir, condition_mode), map_location=device)
        model.load_state_dict(ckpt["fm_model"])
        image_encoder.load_state_dict(ckpt["image_encoder"])
        opt_state = torch.load(fm_optimizer_path(out_dir, condition_mode), map_location=device)
        optimizer.load_state_dict(opt_state["optimizer"])
        state = torch.load(fm_state_path(out_dir, condition_mode), map_location="cpu")
        start_epoch = int(state.get("epoch", 0)) + 1
        global_step = int(state.get("global_step", 0))

    n_bins = 5
    bin_sums_mse = torch.zeros(n_bins)
    bin_sums_cos = torch.zeros(n_bins)
    bin_counts = torch.zeros(n_bins)

    for epoch in range(start_epoch, epochs + 1):
        print(f"Starting latent FM epoch {epoch}/{epochs}", flush=True)
        for batch_idx, (image, label, latent, surface_hint, _) in enumerate(loader, start=1):
            image = image.to(device=device, dtype=torch.float32)
            latent = latent.to(device=device, dtype=torch.float32)
            surface_hint = surface_hint.to(device=device, dtype=torch.float32)
            class_labels = label.to(device=device, dtype=torch.long)
            t = torch.rand((latent.shape[0], 1, 1, 1), device=device)
            t = 1.0 - torch.pow(1.0 - t, 2.0)

            eps = torch.randn_like(latent)
            beta = torch.sqrt((1.0 - t) ** 2 + (PATH_EPS ** 2))
            x_t = t * latent + beta * eps
            target = flow_target(latent, x_t, t, beta_eps=beta_eps)

            image_tokens = image_encoder(image) if condition_mode in {"image_only", "image_and_digit"} else None
            use_labels = class_labels if condition_mode in {"digit_only", "image_and_digit"} else None
            u_hat = model(sample=x_t, timestep=t.view(latent.shape[0]) * 1000.0, image_tokens=image_tokens, class_labels=use_labels)

            weights = torch.ones_like(latent)
            if loss_mode in {"surface", "surface_time"}:
                weights = weights + surface_weight * surface_hint
            if loss_mode == "surface_time":
                weights = weights * (1.0 + time_weight * t)
            loss = (weights * (u_hat - target) ** 2).mean()

            for i in range(latent.shape[0]):
                t_i = float(t.view(latent.shape[0])[i].item())
                bin_idx = min(n_bins - 1, int(t_i * n_bins))
                u_i = u_hat[i].reshape(-1)
                v_i = target[i].reshape(-1)
                diff = u_i - v_i
                mse_i = torch.mean(diff * diff).item()
                dot = torch.sum(u_i * v_i).item()
                nu = torch.sqrt(torch.sum(u_i * u_i)).item()
                nv = torch.sqrt(torch.sum(v_i * v_i)).item()
                cos_i = dot / (nu * nv + 1e-8)
                bin_sums_mse[bin_idx] += mse_i
                bin_sums_cos[bin_idx] += cos_i
                bin_counts[bin_idx] += 1

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            global_step += 1
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([epoch, global_step, float(loss.detach().cpu().item())])

            if log_every and epoch % log_every == 0 and batch_idx == 1:
                print(
                    f"[latent epoch {epoch}] loss={loss.item():.6f} "
                    f"u_hat(mean={u_hat.mean().item():.3g}, std={u_hat.std().item():.3g}) "
                    f"u*(mean={target.mean().item():.3g}, std={target.std().item():.3g})",
                    flush=True,
                )
                edges = [i / n_bins for i in range(n_bins + 1)]
                for b in range(n_bins):
                    if bin_counts[b] > 0:
                        mse_b = (bin_sums_mse[b] / bin_counts[b]).item()
                        cos_b = (bin_sums_cos[b] / bin_counts[b]).item()
                        print(
                            f"t[{edges[b]:.1f},{edges[b+1]:.1f}): mse={mse_b:.4g}, cos={cos_b:.4g} (n={int(bin_counts[b].item())})",
                            flush=True,
                        )

        if epoch % save_every == 0:
            save_atomic_torch(
                {"fm_model": model.state_dict(), "image_encoder": image_encoder.state_dict()},
                fm_model_path(out_dir, condition_mode),
            )
            save_atomic_torch({"optimizer": optimizer.state_dict()}, fm_optimizer_path(out_dir, condition_mode))
            save_atomic_torch({"epoch": epoch, "global_step": global_step}, fm_state_path(out_dir, condition_mode))

        if save_samples_every and epoch % save_samples_every == 0:
            sample_after_train(
                model=model,
                image_encoder=image_encoder,
                latent_dataset=latent_dataset,
                ae_model=ae_model,
                out_dir=out_dir,
                ode_steps=ode_steps,
                sample_seed=sample_seed,
                condition_mode=condition_mode,
                sample_tag=f"epoch{epoch}",
            )

    return model, image_encoder, latent_dataset


def sample_after_train(
    model: DiffusersLatentUNet2D,
    image_encoder: ImageConditionEncoder2D,
    latent_dataset: LatentMnistDataset,
    ae_model: SDFAutoencoder2D,
    out_dir: str,
    ode_steps: int,
    sample_seed: Optional[int],
    condition_mode: str,
    sample_index: int = 0,
    sample_class: Optional[int] = None,
    sample_tag: Optional[str] = None,
) -> None:
    model.eval()
    image_encoder.eval()
    ae_model.eval()
    device = next(model.parameters()).device
    print("Sampling curve from conditioned latent flow...", flush=True)
    if sample_seed is not None:
        torch.manual_seed(sample_seed)

    cond_image, cond_label, ref_latent = latent_dataset.get_reference(sample_index=sample_index)
    cond_image = cond_image.unsqueeze(0).to(device=device, dtype=torch.float32)
    class_label = cond_label if sample_class is None else int(sample_class)
    class_labels = torch.tensor([class_label], dtype=torch.long, device=device)
    x = torch.randn_like(ref_latent).unsqueeze(0).to(device=device, dtype=torch.float32)

    suffix = f"_{sample_tag}" if sample_tag else ""
    if condition_mode in {"digit_only", "image_and_digit"}:
        suffix = f"{suffix}_class{class_label}"

    dt = 1.0 / ode_steps
    with torch.no_grad():
        for i in range(ode_steps):
            t0 = torch.tensor((i / ode_steps), dtype=torch.float32, device=device).view(1)
            t0_full = t0.view(1, 1, 1, 1)
            image_tokens = image_encoder(cond_image) if condition_mode in {"image_only", "image_and_digit"} else None
            use_labels = class_labels if condition_mode in {"digit_only", "image_and_digit"} else None
            u1 = model(sample=x, timestep=t0 * 1000.0, image_tokens=image_tokens, class_labels=use_labels)

            x_mid = x + 0.5 * dt * u1
            t_mid = torch.tensor(((i + 0.5) / ode_steps), dtype=torch.float32, device=device).view(1)
            u2 = model(sample=x_mid, timestep=t_mid * 1000.0, image_tokens=image_tokens, class_labels=use_labels)
            x = x + dt * u2

    with torch.no_grad():
        latent_denorm = latent_dataset.denormalize_latent(x)
        sdf_model = ae_model.decode(latent_denorm)
    save_sample_snapshot(
        sdf_model,
        cond_image.squeeze(0).cpu(),
        out_dir,
        condition_mode,
        suffix,
        latent_dataset.base_dataset.sdf_scale,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Image-conditioned latent flow matching over MNIST SDF curves.")
    parser.add_argument("--stage", choices=["ae_train", "latent_fm", "latent_sample", "full_pipeline"], default="full_pipeline")
    parser.add_argument("--data_dir", type=str, default="data/mnist")
    parser.add_argument("--out_dir", required=True, type=str)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--ae_epochs", type=int, default=None, help="AE chunk size for full_pipeline; repeated until recon loss < 1e-7.")
    parser.add_argument("--fm_epochs", type=int, default=None, help="Optional override for latent FM epochs in full_pipeline.")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--beta_eps", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--save_samples_every", type=int, default=10)
    parser.add_argument("--sample_seed", type=int, default=None)
    parser.add_argument("--sample_index", type=int, default=0)
    parser.add_argument("--sample_class", type=int, default=None)
    parser.add_argument("--ode_steps", type=int, default=50)
    parser.add_argument("--surface_band", type=float, default=2.0)
    parser.add_argument("--surface_weight", type=float, default=4.0)
    parser.add_argument("--time_weight", type=float, default=2.0)
    parser.add_argument("--loss_mode", choices=["regular", "surface", "surface_time"], default="surface")
    parser.add_argument("--condition_mode", choices=["image_and_digit", "image_only", "digit_only"], default="image_only")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sample_after_train", action="store_true")
    parser.add_argument("--overfit_k", type=int, default=None)
    parser.add_argument("--log_every", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    print(f"Using device: {device}", flush=True)

    if args.stage == "ae_train":
        train_autoencoder(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            save_every=args.save_every,
            seed=args.seed,
            download=args.download,
            overfit_k=args.overfit_k,
            loss_mode=args.loss_mode,
            surface_band=args.surface_band,
            surface_weight=args.surface_weight,
            resume=args.resume,
        )
        return

    if args.stage == "latent_fm":
        model, image_encoder, latent_dataset = train_latent_fm(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            beta_eps=args.beta_eps,
            save_every=args.save_every,
            seed=args.seed,
            download=args.download,
            overfit_k=args.overfit_k,
            loss_mode=args.loss_mode,
            surface_band=args.surface_band,
            surface_weight=args.surface_weight,
            time_weight=args.time_weight,
            condition_mode=args.condition_mode,
            sample_seed=args.sample_seed,
            save_samples_every=args.save_samples_every,
            ode_steps=args.ode_steps,
            resume=args.resume,
            log_every=args.log_every,
        )
        if args.sample_after_train:
            ae_model = SDFAutoencoder2D().to(device)
            load_ae_checkpoint(ae_model, args.out_dir, device)
            sample_after_train(
                model=model,
                image_encoder=image_encoder,
                latent_dataset=latent_dataset,
                ae_model=ae_model,
                out_dir=args.out_dir,
                ode_steps=args.ode_steps,
                sample_seed=args.sample_seed,
                condition_mode=args.condition_mode,
                sample_index=args.sample_index,
                sample_class=args.sample_class,
            )
        return

    if args.stage == "latent_sample":
        base_dataset = MnistSDFDataset(
            data_dir=args.data_dir,
            train=False,
            download=args.download,
            overfit_k=args.overfit_k,
            seed=args.seed,
        )
        ae_model = SDFAutoencoder2D().to(device)
        load_ae_checkpoint(ae_model, args.out_dir, device)
        latent_mean, latent_std = load_latent_stats(args.out_dir)
        latent_dataset = LatentMnistDataset(
            base_dataset=base_dataset,
            ae_model=ae_model,
            latent_mean=latent_mean,
            latent_std=latent_std,
            surface_band=args.surface_band,
            loss_mode=args.loss_mode,
            device=device,
        )
        image_encoder = ImageConditionEncoder2D().to(device)
        model = DiffusersLatentUNet2D(condition_mode=args.condition_mode, latent_channels=LATENT_CHANNELS).to(device)
        ckpt = torch.load(fm_model_path(args.out_dir, args.condition_mode), map_location=device)
        model.load_state_dict(ckpt["fm_model"])
        image_encoder.load_state_dict(ckpt["image_encoder"])
        sample_after_train(
            model=model,
            image_encoder=image_encoder,
            latent_dataset=latent_dataset,
            ae_model=ae_model,
            out_dir=args.out_dir,
            ode_steps=args.ode_steps,
            sample_seed=args.sample_seed,
            condition_mode=args.condition_mode,
            sample_index=args.sample_index,
            sample_class=args.sample_class,
        )
        return

    ae_chunk_epochs = args.ae_epochs if args.ae_epochs is not None else args.epochs
    fm_epochs = args.fm_epochs if args.fm_epochs is not None else args.epochs
    ae_loss = float("inf")
    ae_target_epoch = 0
    ae_resume = args.resume
    while ae_loss > AE_RECON_TARGET:
        ae_target_epoch += ae_chunk_epochs
        print(
            f"Running AE training chunk to epoch {ae_target_epoch} "
            f"until recon loss < {AE_RECON_TARGET:.1e}",
            flush=True,
        )
        _, _, ae_loss = train_autoencoder(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            epochs=ae_target_epoch,
            batch_size=args.batch_size,
            lr=args.lr,
            save_every=args.save_every,
            seed=args.seed,
            download=args.download,
            overfit_k=args.overfit_k,
            loss_mode="surface" if args.loss_mode == "surface_time" else args.loss_mode,
            surface_band=args.surface_band,
            surface_weight=args.surface_weight,
            resume=ae_resume,
        )
        ae_resume = True
        if not np.isfinite(ae_loss):
            raise ValueError("AE recon loss became non-finite during full_pipeline.")
        print(f"AE recon loss after chunk: {ae_loss:.8g}", flush=True)
    model, image_encoder, latent_dataset = train_latent_fm(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        epochs=fm_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        beta_eps=args.beta_eps,
        save_every=args.save_every,
        seed=args.seed,
        download=args.download,
        overfit_k=args.overfit_k,
        loss_mode=args.loss_mode,
        surface_band=args.surface_band,
        surface_weight=args.surface_weight,
        time_weight=args.time_weight,
        condition_mode=args.condition_mode,
        sample_seed=args.sample_seed,
        save_samples_every=args.save_samples_every,
        ode_steps=args.ode_steps,
        resume=args.resume,
        log_every=args.log_every,
    )
    if args.sample_after_train:
        ae_model = SDFAutoencoder2D().to(device)
        load_ae_checkpoint(ae_model, args.out_dir, device)
        sample_after_train(
            model=model,
            image_encoder=image_encoder,
            latent_dataset=latent_dataset,
            ae_model=ae_model,
            out_dir=args.out_dir,
            ode_steps=args.ode_steps,
            sample_seed=args.sample_seed,
            condition_mode=args.condition_mode,
            sample_index=args.sample_index,
            sample_class=args.sample_class,
        )


if __name__ == "__main__":
    main()
