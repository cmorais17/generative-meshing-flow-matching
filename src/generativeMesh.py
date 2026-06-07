import argparse
import csv
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from skimage.measure import marching_cubes
from torch.utils.data import DataLoader, Dataset


PATH_EPS = 0.02
DEFAULT_METADATA_CSV = None
DEFAULT_SEG35_LABELS = [1, 2, 5, 6, 13, 20, 21, 24, 25]
DEFAULT_NEURITE_ROOT = "data/oasis1_neurite"
DEFAULT_NEURITE_SEG_NAME = "aligned_seg35.nii.gz"
DEFAULT_NEURITE_IMG_NAME = "aligned_norm.nii.gz"
DEFAULT_NEURITE_SUBJECT_START = 1
DEFAULT_NEURITE_SUBJECT_END = 457
BASE_CROSS_ATTENTION_DIM = 64
BASE_BLOCK_OUT_CHANNELS = (64, 128, 192)
BASE_LAYERS_PER_BLOCK = 2
BASE_ATTENTION_HEAD_DIM = 16
BASE_BASE_CH = 32
LATENT_CHANNELS = 32
SAMPLE_UPSAMPLE_FACTOR = 2.0
SAMPLE_MESH_SMOOTH_ITERATIONS = 12
SAMPLE_MESH_PASS_BAND = 0.12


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


def latent_model_path(out_dir: str, condition_mode: str) -> str:
    return os.path.join(out_dir, f"model_{latent_condition_tag(condition_mode)}.pt")


def latent_optimizer_path(out_dir: str, condition_mode: str) -> str:
    return os.path.join(out_dir, f"optimizer_{latent_condition_tag(condition_mode)}.pt")


def latent_state_path(out_dir: str, condition_mode: str) -> str:
    return os.path.join(out_dir, f"train_state_{latent_condition_tag(condition_mode)}.pt")


def latent_log_path(out_dir: str, condition_mode: str) -> str:
    return os.path.join(out_dir, f"train_log_{latent_condition_tag(condition_mode)}.csv")


def mri_encoder_path(out_dir: str, condition_mode: str) -> str:
    return os.path.join(out_dir, f"mri_encoder_{latent_condition_tag(condition_mode)}.pt")


def group_count(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ConvNormAct3d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1),
            nn.GroupNorm(group_count(out_ch), out_ch),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SDFAutoencoder3D(nn.Module):
    def __init__(self, latent_channels: int = LATENT_CHANNELS):
        super().__init__()
        self.enc_in = nn.Sequential(
            ConvNormAct3d(1, 32),
            ConvNormAct3d(32, 32),
        )
        self.enc_down1 = nn.Sequential(
            ConvNormAct3d(32, 64, stride=2),
            ConvNormAct3d(64, 64),
        )
        self.enc_down2 = nn.Sequential(
            ConvNormAct3d(64, 128, stride=2),
            ConvNormAct3d(128, 128),
        )
        self.enc_down3 = nn.Sequential(
            ConvNormAct3d(128, 256, stride=2),
            ConvNormAct3d(256, 256),
        )
        self.enc_out = nn.Conv3d(256, latent_channels, kernel_size=1)

        self.dec_in = nn.Sequential(
            nn.Conv3d(latent_channels, 256, kernel_size=3, padding=1),
            nn.GroupNorm(group_count(256), 256),
            nn.SiLU(),
        )
        self.dec_up1 = nn.Sequential(
            nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2),
            nn.GroupNorm(group_count(128), 128),
            nn.SiLU(),
            ConvNormAct3d(128, 128),
        )
        self.dec_up2 = nn.Sequential(
            nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2),
            nn.GroupNorm(group_count(64), 64),
            nn.SiLU(),
            ConvNormAct3d(64, 64),
        )
        self.dec_up3 = nn.Sequential(
            nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2),
            nn.GroupNorm(group_count(32), 32),
            nn.SiLU(),
            ConvNormAct3d(32, 32),
        )
        self.dec_out = nn.Conv3d(32, 1, kernel_size=3, padding=1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.enc_in(x)
        x = self.enc_down1(x)
        x = self.enc_down2(x)
        x = self.enc_down3(x)
        return self.enc_out(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = self.dec_in(z)
        z = self.dec_up1(z)
        z = self.dec_up2(z)
        z = self.dec_up3(z)
        return self.dec_out(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


class MRIConditionEncoder3D(nn.Module):
    def __init__(self, cond_dim: int = BASE_CROSS_ATTENTION_DIM):
        super().__init__()
        self.enc = nn.Sequential(
            ConvNormAct3d(1, 32),
            ConvNormAct3d(32, 32, stride=2),
            ConvNormAct3d(32, 64, stride=2),
            ConvNormAct3d(64, 128, stride=2),
            ConvNormAct3d(128, 128, stride=2),
            ConvNormAct3d(128, 128),
        )
        self.pool = nn.AdaptiveAvgPool3d((4, 4, 4))
        self.proj = nn.Conv3d(128, cond_dim, kernel_size=1)

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        feat = self.proj(self.pool(self.enc(volume)))
        b, c, d, h, w = feat.shape
        return feat.view(b, c, d * h * w).transpose(1, 2)


class DiffusersUNet3DWrapper(nn.Module):
    def __init__(
        self,
        num_classes: Optional[int],
        in_channels: int = 1,
        out_channels: int = 1,
        condition_mode: str = "class_only",
    ):
        super().__init__()
        try:
            from diffusers import UNet3DConditionModel
        except ImportError as exc:
            raise ImportError("diffusers is required for generativeMesh.py") from exc

        self.condition_mode = condition_mode
        self.cross_attention_dim = BASE_CROSS_ATTENTION_DIM
        self.unet = UNet3DConditionModel(
            sample_size=None,
            in_channels=in_channels,
            out_channels=out_channels,
            down_block_types=("CrossAttnDownBlock3D", "CrossAttnDownBlock3D", "DownBlock3D"),
            up_block_types=("UpBlock3D", "CrossAttnUpBlock3D", "CrossAttnUpBlock3D"),
            block_out_channels=BASE_BLOCK_OUT_CHANNELS,
            layers_per_block=BASE_LAYERS_PER_BLOCK,
            norm_num_groups=8,
            cross_attention_dim=self.cross_attention_dim,
            attention_head_dim=BASE_ATTENTION_HEAD_DIM,
        )
        self.class_embed = None
        if condition_mode in {"class_only", "mri_and_class"} and num_classes is not None:
            self.class_embed = nn.Embedding(num_classes, self.cross_attention_dim)

    def build_encoder_hidden_states(
        self,
        sample: torch.Tensor,
        image_tokens: Optional[torch.Tensor],
        class_labels: Optional[torch.Tensor],
    ) -> torch.Tensor:
        tokens = []
        if self.condition_mode in {"mri_only", "mri_and_class"}:
            if image_tokens is None:
                raise ValueError(f"{self.condition_mode} requires MRI conditioning tokens.")
            tokens.append(image_tokens.to(device=sample.device, dtype=sample.dtype))
        if self.condition_mode in {"class_only", "mri_and_class"} and self.class_embed is not None:
            if class_labels is not None:
                tokens.append(self.class_embed(class_labels).unsqueeze(1).to(dtype=sample.dtype))
        if not tokens:
            return torch.zeros(
                (sample.shape[0], 1, self.cross_attention_dim),
                device=sample.device,
                dtype=sample.dtype,
            )
        return torch.cat(tokens, dim=1)

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        class_labels: Optional[torch.Tensor] = None,
        image_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        encoder_hidden_states = self.build_encoder_hidden_states(
            sample=sample,
            image_tokens=image_tokens,
            class_labels=class_labels,
        )
        return self.unet(sample=sample, timestep=timestep, encoder_hidden_states=encoder_hidden_states).sample


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_atomic_torch(obj, path: str) -> None:
    tmp_path = f"{path}.tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def flow_target(z: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor, beta_eps: float) -> torch.Tensor:
    alpha = t
    alpha_dot = 1.0
    beta = torch.sqrt((1.0 - t) ** 2 + (PATH_EPS ** 2))
    beta_safe = torch.clamp(beta, min=beta_eps)
    beta_dot = -(1.0 - t) / beta_safe

    coef_z = alpha_dot - (beta_dot / beta_safe) * alpha
    coef_x = beta_dot / beta_safe
    return coef_z * z + coef_x * x_t


def read_metadata_rows(metadata_csv: str) -> List[Dict[str, str]]:
    with open(metadata_csv, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No rows found in metadata CSV: {metadata_csv}")
    keys = set(rows[0].keys())
    allowed = {"img_path", "segmentation_path", "subject_id"}
    if not (keys & allowed):
        raise ValueError(
            "metadata CSV must contain at least one of img_path, segmentation_path, or subject_id"
        )
    return rows


def enumerate_neurite_rows(
    neurite_root: str = DEFAULT_NEURITE_ROOT,
    seg_name: str = DEFAULT_NEURITE_SEG_NAME,
    img_name: str = DEFAULT_NEURITE_IMG_NAME,
    subject_start: int = DEFAULT_NEURITE_SUBJECT_START,
    subject_end: int = DEFAULT_NEURITE_SUBJECT_END,
) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    root = Path(neurite_root)
    for subject_num in range(subject_start, subject_end + 1):
        subject_id = f"OASIS_OAS1_{subject_num:04d}_MR1"
        seg_path = root / subject_id / seg_name
        img_path = root / subject_id / img_name
        if seg_path.exists():
            rows.append(
                {
                    "subject_id": subject_id,
                    "segmentation_path": str(seg_path),
                    "img_path": str(img_path),
                }
            )
    if not rows:
        raise ValueError(
            f"No neurite segmentations found under {neurite_root} for subjects "
            f"{subject_start:04d}..{subject_end:04d}"
        )
    return rows


def load_dataset_rows(metadata_csv: Optional[str]) -> List[Dict[str, str]]:
    if metadata_csv:
        return read_metadata_rows(metadata_csv)
    return enumerate_neurite_rows()


def infer_subject_id(row: Dict[str, str]) -> str:
    subject_id = str(row.get("subject_id", "")).strip()
    if subject_id:
        return subject_id

    for key in ("segmentation_path", "img_path", "path"):
        value = str(row.get(key, "")).strip()
        if not value:
            continue
        for part in Path(value).parts:
            if part.startswith("OASIS_OAS1_") and part.endswith("_MR1"):
                return part

    raise ValueError(f"Could not infer subject_id from metadata row: {row}")


def resolve_segmentation_path(
    row: Dict[str, str],
    neurite_root: str = DEFAULT_NEURITE_ROOT,
    seg_name: str = DEFAULT_NEURITE_SEG_NAME,
) -> str:
    subject_id = infer_subject_id(row)
    derived_path = str(Path(neurite_root) / subject_id / seg_name)
    segmentation_path = str(row.get("segmentation_path", "")).strip()

    if segmentation_path:
        if Path(segmentation_path).name == seg_name or Path(segmentation_path).exists():
            return segmentation_path
        return derived_path

    return derived_path


def resolve_image_path(
    row: Dict[str, str],
    neurite_root: str = DEFAULT_NEURITE_ROOT,
    img_name: str = DEFAULT_NEURITE_IMG_NAME,
) -> str:
    subject_id = infer_subject_id(row)
    derived_path = str(Path(neurite_root) / subject_id / img_name)
    img_path = str(row.get("img_path", "")).strip()

    if img_path:
        if Path(img_path).name == img_name or Path(img_path).exists():
            return img_path
        return derived_path

    return derived_path


def read_label_mapping(label_csv: Optional[str]) -> Dict[str, int]:
    if not label_csv:
        return {}

    with open(label_csv, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No rows found in label CSV: {label_csv}")

    key_field = None
    for candidate in ("segmentation_path", "img_path", "subject_id", "path"):
        if candidate in rows[0]:
            key_field = candidate
            break
    if key_field is None or "class_label" not in rows[0]:
        raise ValueError(
            "label CSV must contain class_label and one of segmentation_path, img_path, subject_id, or path"
        )

    mapping: Dict[str, int] = {}
    for row in rows:
        mapping[str(row[key_field])] = int(row["class_label"])
    return mapping


def load_nifti(path: str, dtype=np.float32) -> Tuple[np.ndarray, np.ndarray, nib.Nifti1Header, Tuple[float, float, float]]:
    img = nib.load(path)
    data = np.asarray(img.get_fdata(), dtype=dtype)
    if data.ndim != 3:
        raise ValueError(f"Expected 3D NIfTI at {path}, got shape {data.shape}")
    spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
    return data, img.affine, img.header.copy(), spacing


def rescale_affine(affine: np.ndarray, scale: Tuple[float, float, float]) -> np.ndarray:
    scaled = np.array(affine, copy=True)
    for axis in range(3):
        scaled[:3, axis] *= float(scale[axis])
    return scaled


def build_outer_brain_mask(segmentation: np.ndarray, labels: Optional[List[int]] = None) -> np.ndarray:
    if labels:
        return np.isin(segmentation, labels)
    return segmentation > 0


def resize_mask(mask: np.ndarray, downsample_shape: Optional[Tuple[int, int, int]]) -> np.ndarray:
    if downsample_shape is None:
        return mask.astype(np.uint8)

    tensor = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    resized = F.interpolate(tensor, size=downsample_shape, mode="trilinear", align_corners=False)
    return (resized.squeeze(0).squeeze(0).numpy() >= 0.5).astype(np.uint8)


def resize_volume(volume: np.ndarray, downsample_shape: Optional[Tuple[int, int, int]]) -> np.ndarray:
    if downsample_shape is None:
        return volume.astype(np.float32)

    tensor = torch.from_numpy(volume.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    resized = F.interpolate(tensor, size=downsample_shape, mode="trilinear", align_corners=False)
    return resized.squeeze(0).squeeze(0).numpy().astype(np.float32)


def normalize_mri_volume(volume: np.ndarray) -> np.ndarray:
    volume = np.asarray(volume, dtype=np.float32)
    finite_mask = np.isfinite(volume)
    if not np.any(finite_mask):
        return np.zeros_like(volume, dtype=np.float32)
    valid = volume[finite_mask]
    nz_valid = valid[np.abs(valid) > 1e-8]
    stats_source = nz_valid if nz_valid.size > 0 else valid
    mean = float(stats_source.mean())
    std = float(stats_source.std())
    std = max(std, 1e-6)
    norm = (volume - mean) / std
    norm[~finite_mask] = 0.0
    return norm.astype(np.float32)


def compute_sdf(mask: np.ndarray, spacing: Tuple[float, float, float]) -> np.ndarray:
    inside = mask.astype(bool)
    outside = ~inside
    dist_inside = distance_transform_edt(inside, sampling=spacing)
    dist_outside = distance_transform_edt(outside, sampling=spacing)
    return (dist_outside - dist_inside).astype(np.float32)


def normalize_sdf(sdf: np.ndarray, sdf_scale: float) -> np.ndarray:
    if sdf_scale <= 0:
        raise ValueError(f"sdf_scale must be positive, got {sdf_scale}")
    return (sdf / float(sdf_scale)).astype(np.float32)


def save_nifti(array: np.ndarray, out_path: str, affine: np.ndarray, header: nib.Nifti1Header) -> None:
    header_out = header.copy()
    if array.ndim == 3:
        header_out.set_data_shape(array.shape)
    img = nib.Nifti1Image(array.astype(np.float32), affine, header=header_out)
    nib.save(img, out_path)


def postprocess_mesh(mesh, smooth_iterations: int = 30, pass_band: float = 0.08):
    cleaned = mesh.triangulate().clean()
    if cleaned.n_points == 0:
        return cleaned
    smoothed = cleaned.smooth_taubin(n_iter=smooth_iterations, pass_band=pass_band)
    return smoothed.compute_normals(auto_orient_normals=True)


def save_mesh_from_sdf(
    sdf: np.ndarray,
    out_path: str,
    spacing: Tuple[float, float, float],
    smooth_iterations: int = 30,
    pass_band: float = 0.08,
) -> None:
    if float(np.min(sdf)) > 0.0 or float(np.max(sdf)) < 0.0:
        print(f"Skipping mesh export for {out_path}: SDF does not cross zero.", flush=True)
        return
    verts, faces, _, _ = marching_cubes(sdf, level=0.0, spacing=spacing)
    try:
        import pyvista as pv

        faces_pv = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int32), faces]).ravel()
        mesh = pv.PolyData(verts, faces_pv)
        mesh = postprocess_mesh(mesh, smooth_iterations=smooth_iterations, pass_band=pass_band)
        mesh.save(out_path)
    except ImportError:
        fallback = os.path.splitext(out_path)[0] + ".npz"
        np.savez_compressed(fallback, verts=verts.astype(np.float32), faces=faces.astype(np.int32))


def upsample_sdf_for_sampling(
    sdf: np.ndarray,
    affine: np.ndarray,
    header: nib.Nifti1Header,
    spacing: Tuple[float, float, float],
    upsample_factor: float = SAMPLE_UPSAMPLE_FACTOR,
) -> Tuple[np.ndarray, np.ndarray, nib.Nifti1Header, Tuple[float, float, float]]:
    if upsample_factor <= 1.0:
        return np.asarray(sdf, dtype=np.float32), affine, header, spacing

    sdf_tensor = torch.from_numpy(np.asarray(sdf, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
    upsampled = F.interpolate(
        sdf_tensor,
        scale_factor=(upsample_factor, upsample_factor, upsample_factor),
        mode="trilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0).numpy().astype(np.float32)

    scale = (1.0 / upsample_factor, 1.0 / upsample_factor, 1.0 / upsample_factor)
    upsampled_affine = rescale_affine(affine, scale)
    upsampled_header = header.copy()
    upsampled_spacing = tuple(float(s / upsample_factor) for s in spacing)
    upsampled_header.set_zooms(upsampled_spacing)
    return upsampled, upsampled_affine, upsampled_header, upsampled_spacing


def save_sample_snapshot(x: torch.Tensor, dataset: "MeshSDFDataset", out_dir: str, suffix: str) -> None:
    x_np = x.squeeze(0).detach().cpu().numpy().astype(np.float32)
    x_np = dataset.model_sdf_to_world_sdf(x_np.squeeze(0))
    x_np, affine, header, spacing = upsample_sdf_for_sampling(
        x_np,
        dataset.ref_affine,
        dataset.ref_header,
        dataset.ref_spacing,
    )
    sdf_path = os.path.join(out_dir, f"sample_sdf{suffix}.nii.gz")
    save_nifti(x_np, sdf_path, affine, header)
    mesh_path = os.path.join(out_dir, f"sample_mesh{suffix}.ply")
    save_mesh_from_sdf(
        x_np,
        mesh_path,
        spacing=spacing,
        smooth_iterations=SAMPLE_MESH_SMOOTH_ITERATIONS,
        pass_band=SAMPLE_MESH_PASS_BAND,
    )


def build_model(
    num_classes: Optional[int],
    in_channels: int = 1,
    out_channels: int = 1,
    condition_mode: str = "class_only",
):
    return DiffusersUNet3DWrapper(
        num_classes=num_classes,
        in_channels=in_channels,
        out_channels=out_channels,
        condition_mode=condition_mode,
    )


def forward_model(
    model,
    x_t: torch.Tensor,
    t: torch.Tensor,
    class_labels: Optional[torch.Tensor],
    image_tokens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    t_model = t.view(x_t.shape[0]) * 1000.0
    return model(sample=x_t, timestep=t_model, class_labels=class_labels, image_tokens=image_tokens)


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


class MeshSDFDataset(Dataset):
    def __init__(
        self,
        metadata_csv: Optional[str],
        seg_labels: Optional[List[int]] = None,
        label_csv: Optional[str] = None,
        downsample_shape: Optional[Tuple[int, int, int]] = None,
        overfit_k: Optional[int] = None,
        seed: int = 0,
    ):
        rows = load_dataset_rows(metadata_csv)
        self.downsample_shape = downsample_shape
        if overfit_k is not None and overfit_k > 0:
            if overfit_k > len(rows):
                raise ValueError(f"overfit_k={overfit_k} exceeds dataset size {len(rows)}")
            rng = np.random.default_rng(seed)
            idx = sorted(rng.choice(len(rows), size=overfit_k, replace=False))
            rows = [rows[i] for i in idx]

        label_mapping = read_label_mapping(label_csv)
        self.seg_labels = seg_labels or DEFAULT_SEG35_LABELS
        self.sdf_scale = 1.0
        self.entries = []
        class_values = []
        raw_sdfs: list[np.ndarray] = []

        first = True
        for row in rows:
            img_path = resolve_image_path(row)
            seg_path = resolve_segmentation_path(row)
            seg, affine, header, spacing = load_nifti(seg_path, dtype=np.int32)
            mask = build_outer_brain_mask(seg, self.seg_labels)
            mask = resize_mask(mask, downsample_shape)

            if downsample_shape is not None:
                orig_shape = np.array(seg.shape, dtype=np.float32)
                new_shape = np.array(downsample_shape, dtype=np.float32)
                scale = orig_shape / new_shape
                spacing = tuple(float(spacing[i] * scale[i]) for i in range(3))
                affine = rescale_affine(affine, tuple(float(v) for v in scale))
                header.set_zooms(spacing)

            sdf = compute_sdf(mask, spacing=spacing)
            raw_sdfs.append(sdf)

            subject_id = infer_subject_id(row)
            class_label = None
            for key in (seg_path, img_path, subject_id):
                if key in label_mapping:
                    class_label = int(label_mapping[key])
                    break

            self.entries.append(
                {
                    "img_path": img_path,
                    "seg_path": seg_path,
                    "subject_id": subject_id,
                    "affine": affine,
                    "header": header,
                    "spacing": spacing,
                    "class_label": class_label,
                }
            )
            if class_label is not None:
                class_values.append(class_label)

            if first:
                self.sample_shape = tuple(int(v) for v in sdf.shape[-3:])
                self.ref_affine = affine
                self.ref_header = header
                self.ref_spacing = spacing
                first = False

        if not self.entries:
            source_desc = metadata_csv or DEFAULT_NEURITE_ROOT
            raise ValueError(f"No dataset entries found for {source_desc}")

        self.sdf_scale = max(float(np.max(np.abs(sdf))) for sdf in raw_sdfs)
        self.sdf_scale = max(self.sdf_scale, 1e-6)
        for entry, sdf in zip(self.entries, raw_sdfs):
            entry["sdf"] = torch.from_numpy(normalize_sdf(sdf, self.sdf_scale)).unsqueeze(0)

        self.has_condition_labels = len(class_values) == len(self.entries) and len(set(class_values)) > 1
        self.num_classes = (max(class_values) + 1) if self.has_condition_labels else None
        self.has_condition_mri = all(Path(str(entry["img_path"])).exists() for entry in self.entries)

        if any(str(entry["img_path"]).strip() for entry in self.entries):
            found_count = sum(1 for entry in self.entries if Path(str(entry["img_path"])).exists())
            print(
                f"MRI conditioning paths: found {found_count}/{len(self.entries)} aligned_norm volumes, "
                f"has_condition_mri={self.has_condition_mri}",
                flush=True,
            )

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        entry = self.entries[idx]
        sdf = entry["sdf"]
        if self.has_condition_labels:
            return sdf, int(entry["class_label"])
        return sdf

    def get_reference(self, sample_class: Optional[int] = None) -> torch.Tensor:
        if not self.has_condition_labels or sample_class is None:
            return self.entries[0]["sdf"]
        for entry in self.entries:
            if entry["class_label"] == sample_class:
                return entry["sdf"]
        raise ValueError(f"No sample with class label {sample_class} found in dataset")

    def distance_to_model_units(self, distance: float) -> float:
        return float(distance) / self.sdf_scale

    def model_sdf_to_world_sdf(self, sdf: np.ndarray) -> np.ndarray:
        sdf = np.asarray(sdf, dtype=np.float32)
        return sdf * self.sdf_scale

    def load_condition_mri(self, idx: int) -> torch.Tensor:
        entry = self.entries[idx]
        img_path = str(entry["img_path"])
        if not img_path or not Path(img_path).exists():
            raise FileNotFoundError(f"MRI conditioning volume not found for subject {entry['subject_id']}: {img_path}")
        volume, _, _, _ = load_nifti(img_path, dtype=np.float32)
        volume = resize_volume(volume, self.downsample_shape)
        volume = normalize_mri_volume(volume)
        return torch.from_numpy(volume).unsqueeze(0)


def load_ae_checkpoint(model: nn.Module, out_dir: str, device: torch.device) -> None:
    path = ae_model_path(out_dir)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Autoencoder checkpoint not found: {path}")
    model.load_state_dict(torch.load(path, map_location=device))


def compute_latent_stats(dataset: MeshSDFDataset, ae_model: SDFAutoencoder3D, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    ae_model.eval()
    sum_latent = None
    sumsq_latent = None
    total_count = 0
    with torch.no_grad():
        for idx in range(len(dataset)):
            sample = dataset[idx]
            sdf = sample[0] if isinstance(sample, tuple) else sample
            latent = ae_model.encode(sdf.unsqueeze(0).to(device=device, dtype=torch.float32))
            latent_cpu = latent.detach().cpu()
            dims = (0, 2, 3, 4)
            latent_sum = latent_cpu.sum(dim=dims)
            latent_sumsq = (latent_cpu * latent_cpu).sum(dim=dims)
            if sum_latent is None:
                sum_latent = latent_sum
                sumsq_latent = latent_sumsq
            else:
                sum_latent += latent_sum
                sumsq_latent += latent_sumsq
            total_count += latent_cpu.shape[0] * latent_cpu.shape[2] * latent_cpu.shape[3] * latent_cpu.shape[4]
    mean = sum_latent / max(total_count, 1)
    var = (sumsq_latent / max(total_count, 1)) - (mean * mean)
    std = torch.sqrt(torch.clamp(var, min=1e-6))
    return mean.view(1, -1, 1, 1, 1), std.view(1, -1, 1, 1, 1)


def save_latent_stats(out_dir: str, mean: torch.Tensor, std: torch.Tensor) -> None:
    save_atomic_torch({"mean": mean.cpu(), "std": std.cpu()}, latent_stats_path(out_dir))


def load_latent_stats(out_dir: str) -> Tuple[torch.Tensor, torch.Tensor]:
    path = latent_stats_path(out_dir)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Latent stats not found: {path}")
    stats = torch.load(path, map_location="cpu")
    return stats["mean"], stats["std"]


class LatentDataset(Dataset):
    def __init__(
        self,
        base_dataset: MeshSDFDataset,
        ae_model: SDFAutoencoder3D,
        latent_mean: torch.Tensor,
        latent_std: torch.Tensor,
        surface_band: float,
        loss_mode: str,
        condition_mode: str,
        device: torch.device,
    ):
        self.base_dataset = base_dataset
        self.ref_affine = base_dataset.ref_affine
        self.ref_header = base_dataset.ref_header
        self.ref_spacing = base_dataset.ref_spacing
        self.has_condition_labels = base_dataset.has_condition_labels
        self.num_classes = base_dataset.num_classes
        self.condition_mode = condition_mode
        self.uses_mri_condition = condition_mode in {"mri_only", "mri_and_class"}
        self.latent_mean = latent_mean.cpu()
        self.latent_std = latent_std.cpu()
        self.loss_mode = loss_mode
        self.entries = []

        if self.uses_mri_condition and not base_dataset.has_condition_mri:
            raise ValueError(
                f"condition_mode={condition_mode} requires aligned_norm.nii.gz for every subject."
            )
        if condition_mode == "mri_and_class" and not self.has_condition_labels:
            raise ValueError("condition_mode=mri_and_class requires valid class labels for every subject.")

        ae_model.eval()
        surface_band_model = base_dataset.distance_to_model_units(surface_band)
        with torch.no_grad():
            for idx in range(len(base_dataset)):
                sample = base_dataset[idx]
                if isinstance(sample, tuple):
                    sdf, class_label = sample
                else:
                    sdf = sample
                    class_label = None

                x = sdf.unsqueeze(0).to(device=device, dtype=torch.float32)
                latent = ae_model.encode(x).detach().cpu()
                latent_norm = (latent - self.latent_mean) / self.latent_std

                if loss_mode == "regular":
                    surface_hint = torch.ones((1, 1, *latent_norm.shape[-3:]), dtype=torch.float32)
                else:
                    near_surface = (torch.abs(sdf) <= surface_band_model).to(torch.float32).unsqueeze(0)
                    surface_hint = F.interpolate(
                        near_surface,
                        size=latent_norm.shape[-3:],
                        mode="trilinear",
                        align_corners=False,
                    )

                self.entries.append(
                    {
                        "base_idx": idx,
                        "latent": latent_norm.squeeze(0),
                        "surface_hint": surface_hint.squeeze(0),
                        "class_label": class_label,
                    }
                )

        self.latent_shape = tuple(int(v) for v in self.entries[0]["latent"].shape[-3:])

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        entry = self.entries[idx]
        latent = entry["latent"]
        surface_hint = entry["surface_hint"]
        if self.uses_mri_condition:
            mri = self.base_dataset.load_condition_mri(entry["base_idx"])
            if self.has_condition_labels and self.condition_mode == "mri_and_class":
                return latent, surface_hint, mri, int(entry["class_label"])
            return latent, surface_hint, mri
        if self.has_condition_labels:
            return latent, surface_hint, int(entry["class_label"])
        return latent, surface_hint

    def get_reference(self, sample_index: int = 0, sample_class: Optional[int] = None) -> Tuple[torch.Tensor, int]:
        if self.has_condition_labels and sample_class is not None:
            for idx, entry in enumerate(self.entries):
                if entry["class_label"] == sample_class:
                    return entry["latent"], idx
            raise ValueError(f"No sample with class label {sample_class} found in latent dataset")
        idx = int(sample_index) % len(self.entries)
        return self.entries[idx]["latent"], idx

    def get_condition_mri(self, sample_index: int) -> torch.Tensor:
        entry = self.entries[int(sample_index) % len(self.entries)]
        return self.base_dataset.load_condition_mri(entry["base_idx"])

    def get_class_label(self, sample_index: int) -> Optional[int]:
        entry = self.entries[int(sample_index) % len(self.entries)]
        return entry["class_label"]

    def get_subject_id(self, sample_index: int) -> str:
        entry = self.entries[int(sample_index) % len(self.entries)]
        base_entry = self.base_dataset.entries[entry["base_idx"]]
        return str(base_entry["subject_id"])

    def denormalize_latent(self, latent: torch.Tensor) -> torch.Tensor:
        mean = self.latent_mean.to(device=latent.device, dtype=latent.dtype)
        std = self.latent_std.to(device=latent.device, dtype=latent.dtype)
        return latent * std + mean

    def model_sdf_to_world_sdf(self, sdf: np.ndarray) -> np.ndarray:
        return self.base_dataset.model_sdf_to_world_sdf(sdf)


def save_latent_sample_snapshot(
    latent_x: torch.Tensor,
    latent_dataset: LatentDataset,
    ae_model: SDFAutoencoder3D,
    out_dir: str,
    condition_mode: str,
    suffix: str,
) -> None:
    latent_x = latent_x.to(next(ae_model.parameters()).device)
    with torch.no_grad():
        latent_denorm = latent_dataset.denormalize_latent(latent_x)
        sdf_model = ae_model.decode(latent_denorm).squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)
    sdf_world = latent_dataset.model_sdf_to_world_sdf(sdf_model)
    sdf_world, affine, header, spacing = upsample_sdf_for_sampling(
        sdf_world,
        latent_dataset.ref_affine,
        latent_dataset.ref_header,
        latent_dataset.ref_spacing,
    )
    tag = latent_condition_tag(condition_mode)
    sdf_path = os.path.join(out_dir, f"sample_sdf_{tag}{suffix}.nii.gz")
    save_nifti(sdf_world, sdf_path, affine, header)
    mesh_path = os.path.join(out_dir, f"sample_mesh_{tag}{suffix}.ply")
    save_mesh_from_sdf(
        sdf_world,
        mesh_path,
        spacing=spacing,
        smooth_iterations=SAMPLE_MESH_SMOOTH_ITERATIONS,
        pass_band=SAMPLE_MESH_PASS_BAND,
    )


def train_autoencoder(
    metadata_csv: Optional[str],
    out_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    save_every: int,
    seed: int,
    seg_labels: Optional[List[int]],
    label_csv: Optional[str],
    log_every: int,
    loss_mode: str,
    surface_band: float,
    surface_weight: float,
    resume: bool,
    downsample_shape: Optional[Tuple[int, int, int]],
    overfit_k: Optional[int],
) -> Tuple[SDFAutoencoder3D, MeshSDFDataset]:
    if loss_mode == "surface_time":
        raise ValueError("surface_time is only supported for latent flow matching, not AE training.")

    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    device = get_device()
    print(f"Using device: {device}", flush=True)

    dataset = MeshSDFDataset(
        metadata_csv=metadata_csv,
        seg_labels=seg_labels,
        label_csv=label_csv,
        downsample_shape=downsample_shape,
        overfit_k=overfit_k,
        seed=seed,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    model = SDFAutoencoder3D().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    log_path = os.path.join(out_dir, "ae_train_log.csv")
    if not resume:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "step", "loss"])

    start_epoch = 1
    global_step = 0
    if resume:
        if os.path.isfile(ae_model_path(out_dir)) and os.path.isfile(ae_optimizer_path(out_dir)) and os.path.isfile(ae_state_path(out_dir)):
            print("Resuming AE from checkpoint...", flush=True)
            model.load_state_dict(torch.load(ae_model_path(out_dir), map_location=device))
            optimizer.load_state_dict(torch.load(ae_optimizer_path(out_dir), map_location=device))
            state = torch.load(ae_state_path(out_dir), map_location="cpu")
            start_epoch = int(state.get("epoch", 0)) + 1
            global_step = int(state.get("global_step", 0))

    surface_band_model = dataset.distance_to_model_units(surface_band)
    for epoch in range(start_epoch, epochs + 1):
        print(f"Starting AE epoch {epoch}/{epochs}", flush=True)
        for batch_idx, batch in enumerate(loader, start=1):
            print(f"AE epoch {epoch} batch {batch_idx}/{len(loader)}", flush=True)
            z = batch[0] if isinstance(batch, (tuple, list)) else batch
            z = z.to(device=device, dtype=torch.float32)
            recon = model(z)
            weights = compute_loss_weights(
                z=z,
                t=torch.zeros((z.shape[0], 1, 1, 1, 1), device=device),
                loss_mode=loss_mode,
                surface_band=surface_band_model,
                surface_weight=surface_weight,
                time_weight=0.0,
            )
            loss = (weights * (recon - z) ** 2).mean()

            if log_every and epoch % log_every == 0 and batch_idx == 1:
                print(
                    f"[ae epoch {epoch}] loss={loss.item():.6f} "
                    f"recon(mean={recon.mean().item():.3g}, std={recon.std().item():.3g})",
                    flush=True,
                )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            global_step += 1
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([epoch, global_step, float(loss.detach().cpu().item())])

        if epoch % save_every == 0:
            save_atomic_torch(model.state_dict(), ae_model_path(out_dir))
            save_atomic_torch(optimizer.state_dict(), ae_optimizer_path(out_dir))
            save_atomic_torch({"epoch": epoch, "global_step": global_step}, ae_state_path(out_dir))
            mean, std = compute_latent_stats(dataset, model, device)
            save_latent_stats(out_dir, mean, std)

    mean, std = compute_latent_stats(dataset, model, device)
    save_latent_stats(out_dir, mean, std)
    return model, dataset


def train_latent_fm(
    metadata_csv: Optional[str],
    out_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    beta_eps: float,
    save_every: int,
    seed: int,
    seg_labels: Optional[List[int]],
    label_csv: Optional[str],
    log_every: int,
    loss_mode: str,
    surface_band: float,
    surface_weight: float,
    time_weight: float,
    condition_mode: str,
    save_samples_every: int,
    ode_steps: int,
    sample_seed: Optional[int],
    target_sample: bool,
    sample_index: int,
    resume: bool,
    downsample_shape: Optional[Tuple[int, int, int]],
    overfit_k: Optional[int],
    save_intermediate_every: int,
) -> Tuple[nn.Module, MeshSDFDataset, LatentDataset, SDFAutoencoder3D]:
    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    device = get_device()
    print(f"Using device: {device}", flush=True)

    base_dataset = MeshSDFDataset(
        metadata_csv=metadata_csv,
        seg_labels=seg_labels,
        label_csv=label_csv,
        downsample_shape=downsample_shape,
        overfit_k=overfit_k,
        seed=seed,
    )
    ae_model = SDFAutoencoder3D().to(device)
    load_ae_checkpoint(ae_model, out_dir, device)
    try:
        latent_mean, latent_std = load_latent_stats(out_dir)
    except FileNotFoundError:
        latent_mean, latent_std = compute_latent_stats(base_dataset, ae_model, device)
        save_latent_stats(out_dir, latent_mean, latent_std)

    latent_dataset = LatentDataset(
        base_dataset=base_dataset,
        ae_model=ae_model,
        latent_mean=latent_mean,
        latent_std=latent_std,
        surface_band=surface_band,
        loss_mode=loss_mode,
        condition_mode=condition_mode,
        device=device,
    )
    loader = DataLoader(latent_dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    mri_encoder = MRIConditionEncoder3D().to(device) if latent_dataset.uses_mri_condition else None
    model = build_model(
        num_classes=latent_dataset.num_classes,
        in_channels=LATENT_CHANNELS,
        out_channels=LATENT_CHANNELS,
        condition_mode=condition_mode,
    ).to(device)
    optimizer_params = list(model.parameters())
    if mri_encoder is not None:
        optimizer_params.extend(mri_encoder.parameters())
    optimizer = torch.optim.AdamW(optimizer_params, lr=lr)

    log_path = latent_log_path(out_dir, condition_mode)
    if not resume:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "step", "loss"])

    start_epoch = 1
    global_step = 0
    if resume:
        model_path = latent_model_path(out_dir, condition_mode)
        optim_path = latent_optimizer_path(out_dir, condition_mode)
        state_path = latent_state_path(out_dir, condition_mode)
        if os.path.isfile(model_path) and os.path.isfile(optim_path) and os.path.isfile(state_path):
            print("Resuming latent FM from checkpoint...", flush=True)
            model.load_state_dict(torch.load(model_path, map_location=device))
            if mri_encoder is not None:
                encoder_path = mri_encoder_path(out_dir, condition_mode)
                if not os.path.isfile(encoder_path):
                    raise FileNotFoundError(
                        f"MRI encoder checkpoint not found for resume: {encoder_path}"
                    )
                mri_encoder.load_state_dict(torch.load(encoder_path, map_location=device))
            optimizer.load_state_dict(torch.load(optim_path, map_location=device))
            state = torch.load(state_path, map_location="cpu")
            start_epoch = int(state.get("epoch", 0)) + 1
            global_step = int(state.get("global_step", 0))

    n_bins = 5
    bin_sums_mse = torch.zeros(n_bins)
    bin_sums_cos = torch.zeros(n_bins)
    bin_counts = torch.zeros(n_bins)

    for epoch in range(start_epoch, epochs + 1):
        print(f"Starting latent FM epoch {epoch}/{epochs}", flush=True)
        for batch_idx, batch in enumerate(loader, start=1):
            print(f"Latent FM epoch {epoch} batch {batch_idx}/{len(loader)}", flush=True)
            if latent_dataset.uses_mri_condition and condition_mode == "mri_and_class":
                z, surface_hint, mri, class_labels = batch
                class_labels = class_labels.to(device=device, dtype=torch.long)
                mri = mri.to(device=device, dtype=torch.float32)
            elif latent_dataset.uses_mri_condition:
                z, surface_hint, mri = batch
                class_labels = None
                mri = mri.to(device=device, dtype=torch.float32)
            elif latent_dataset.has_condition_labels:
                z, surface_hint, class_labels = batch
                class_labels = class_labels.to(device=device, dtype=torch.long)
                mri = None
            else:
                z, surface_hint = batch
                class_labels = None
                mri = None

            z = z.to(device=device, dtype=torch.float32)
            surface_hint = surface_hint.to(device=device, dtype=torch.float32)
            t = torch.rand((z.shape[0], 1, 1, 1, 1), device=device)
            t = 1.0 - torch.pow(1.0 - t, 2.0)

            eps = torch.randn_like(z)
            beta = torch.sqrt((1.0 - t) ** 2 + (PATH_EPS ** 2))
            x_t = t * z + beta * eps
            target = flow_target(z, x_t, t, beta_eps=beta_eps)

            image_tokens = mri_encoder(mri) if mri_encoder is not None else None
            u_hat = forward_model(
                model=model,
                x_t=x_t,
                t=t,
                class_labels=class_labels,
                image_tokens=image_tokens,
            )

            weights = torch.ones_like(z)
            if loss_mode in {"surface", "surface_time"}:
                weights = weights + surface_weight * surface_hint
            if loss_mode == "surface_time":
                weights = weights * (1.0 + time_weight * t)
            loss = (weights * (u_hat - target) ** 2).mean()

            for i in range(z.shape[0]):
                t_i = float(t.view(z.shape[0])[i].item())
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

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            global_step += 1
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([epoch, global_step, float(loss.detach().cpu().item())])

        if epoch % save_every == 0:
            save_atomic_torch(model.state_dict(), latent_model_path(out_dir, condition_mode))
            if mri_encoder is not None:
                save_atomic_torch(mri_encoder.state_dict(), mri_encoder_path(out_dir, condition_mode))
            save_atomic_torch(optimizer.state_dict(), latent_optimizer_path(out_dir, condition_mode))
            save_atomic_torch({"epoch": epoch, "global_step": global_step}, latent_state_path(out_dir, condition_mode))

        if save_samples_every and epoch % save_samples_every == 0:
            sample_latent_after_train(
                model=model,
                mri_encoder=mri_encoder,
                latent_dataset=latent_dataset,
                ae_model=ae_model,
                out_dir=out_dir,
                ode_steps=ode_steps,
                sample_seed=sample_seed,
                target_sample=target_sample,
                beta_eps=beta_eps,
                condition_mode=condition_mode,
                sample_index=sample_index,
                sample_tag=f"epoch{epoch}",
                save_intermediate_every=save_intermediate_every,
            )

    return model, base_dataset, latent_dataset, ae_model, mri_encoder


def sample_latent_after_train(
    model: nn.Module,
    latent_dataset: LatentDataset,
    ae_model: SDFAutoencoder3D,
    out_dir: str,
    ode_steps: int,
    mri_encoder: Optional[MRIConditionEncoder3D] = None,
    sample_seed: Optional[int] = None,
    target_sample: bool = False,
    beta_eps: float = 1e-4,
    condition_mode: str = "class_only",
    sample_index: int = 0,
    sample_tag: Optional[str] = None,
    sample_class: Optional[int] = None,
    save_intermediate_every: int = 20,
) -> None:
    model.eval()
    ae_model.eval()
    if mri_encoder is not None:
        mri_encoder.eval()
    device = next(model.parameters()).device
    print("Sampling full-resolution SDF from latent flow...", flush=True)
    if sample_seed is not None:
        torch.manual_seed(sample_seed)

    ref, ref_index = latent_dataset.get_reference(sample_index=sample_index, sample_class=sample_class)
    ref = ref.to(device=device, dtype=torch.float32)
    x = torch.randn_like(ref).unsqueeze(0)
    z = ref.unsqueeze(0)
    cond_mri = None
    image_tokens = None
    class_labels = None
    if condition_mode in {"mri_only", "mri_and_class"}:
        cond_mri = latent_dataset.get_condition_mri(ref_index).unsqueeze(0).to(device=device, dtype=torch.float32)
        if mri_encoder is None:
            raise ValueError(f"condition_mode={condition_mode} requires an MRI encoder for sampling.")
        with torch.no_grad():
            image_tokens = mri_encoder(cond_mri)
    if latent_dataset.has_condition_labels and condition_mode in {"class_only", "mri_and_class"}:
        if sample_class is None:
            class_value = latent_dataset.get_class_label(ref_index)
            sample_class = 0 if class_value is None else int(class_value)
        class_labels = torch.tensor([sample_class], dtype=torch.long, device=device)

    os.makedirs(out_dir, exist_ok=True)
    suffix = f"_{sample_tag}" if sample_tag else ""
    if condition_mode in {"mri_only", "mri_and_class"}:
        suffix = f"{suffix}_{latent_dataset.get_subject_id(ref_index)}"
    if latent_dataset.has_condition_labels and sample_class is not None:
        suffix = f"{suffix}_class{sample_class}"
    if save_intermediate_every and save_intermediate_every > 0:
        save_latent_sample_snapshot(x, latent_dataset, ae_model, out_dir, condition_mode, f"{suffix}_step000")

    dt = 1.0 / ode_steps
    with torch.no_grad():
        for i in range(ode_steps):
            t0_raw = torch.tensor((i / ode_steps), dtype=torch.float32, device=device).view(1, 1, 1, 1, 1)
            if target_sample:
                u1 = flow_target(z, x, t0_raw.expand_as(x), beta_eps=beta_eps)
            else:
                u1 = forward_model(
                    model=model,
                    x_t=x,
                    t=t0_raw,
                    class_labels=class_labels,
                    image_tokens=image_tokens,
                )

            x_mid = x + 0.5 * dt * u1
            t_mid_raw = torch.tensor(((i + 0.5) / ode_steps), dtype=torch.float32, device=device).view(1, 1, 1, 1, 1)
            if target_sample:
                u2 = flow_target(z, x_mid, t_mid_raw.expand_as(x_mid), beta_eps=beta_eps)
            else:
                u2 = forward_model(
                    model=model,
                    x_t=x_mid,
                    t=t_mid_raw,
                    class_labels=class_labels,
                    image_tokens=image_tokens,
                )

            x = x + dt * u2
            step_num = i + 1
            if save_intermediate_every and save_intermediate_every > 0 and step_num % save_intermediate_every == 0:
                save_latent_sample_snapshot(
                    x,
                    latent_dataset,
                    ae_model,
                    out_dir,
                    condition_mode,
                    f"{suffix}_step{step_num:03d}",
                )

    save_latent_sample_snapshot(x, latent_dataset, ae_model, out_dir, condition_mode, suffix)


def train(
    metadata_csv: Optional[str],
    out_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    beta_eps: float,
    save_every: int,
    seed: int,
    seg_labels: Optional[List[int]],
    label_csv: Optional[str],
    log_every: int,
    loss_mode: str,
    surface_band: float,
    surface_weight: float,
    time_weight: float,
    save_samples_every: int,
    ode_steps: int,
    sample_seed: Optional[int],
    target_sample: bool,
    resume: bool,
    downsample_shape: Optional[Tuple[int, int, int]],
    overfit_k: Optional[int],
    save_intermediate_every: int,
) -> Tuple[torch.nn.Module, MeshSDFDataset]:
    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    device = get_device()
    print(f"Using device: {device}", flush=True)

    print("Initializing SDF dataset...", flush=True)
    dataset = MeshSDFDataset(
        metadata_csv=metadata_csv,
        seg_labels=seg_labels,
        label_csv=label_csv,
        downsample_shape=downsample_shape,
        overfit_k=overfit_k,
        seed=seed,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    print("Initializing model and optimizer...", flush=True)
    model = build_model(num_classes=dataset.num_classes)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    log_path = os.path.join(out_dir, "train_log.csv")
    if not resume:
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "step", "loss"])

    n_bins = 5
    bin_sums_mse = torch.zeros(n_bins)
    bin_sums_cos = torch.zeros(n_bins)
    bin_counts = torch.zeros(n_bins)

    start_epoch = 1
    global_step = 0
    if resume:
        model_path = os.path.join(out_dir, "model.pt")
        optim_path = os.path.join(out_dir, "optimizer.pt")
        state_path = os.path.join(out_dir, "train_state.pt")
        if not (os.path.isfile(model_path) and os.path.isfile(optim_path) and os.path.isfile(state_path)):
            print("Resume requested but checkpoint files are missing; starting fresh.", flush=True)
            resume = False
        else:
            print("Resuming from checkpoint...", flush=True)
            model.load_state_dict(torch.load(model_path, map_location=device))
            optimizer.load_state_dict(torch.load(optim_path, map_location=device))
            state = torch.load(state_path, map_location="cpu")
            start_epoch = int(state.get("epoch", 0)) + 1
            global_step = int(state.get("global_step", 0))

    if not os.path.isfile(log_path):
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "step", "loss"])

    surface_band_model = dataset.distance_to_model_units(surface_band)

    for epoch in range(start_epoch, epochs + 1):
        print(f"Starting epoch {epoch}/{epochs}", flush=True)
        for batch_idx, batch in enumerate(loader, start=1):
            print(f"Epoch {epoch} batch {batch_idx}/{len(loader)}", flush=True)
            if dataset.has_condition_labels:
                z, class_labels = batch
                class_labels = class_labels.to(device=device, dtype=torch.long)
            else:
                z = batch
                class_labels = None

            z = z.to(device=device, dtype=torch.float32)
            t = torch.rand((z.shape[0], 1, 1, 1, 1), device=device)
            t = 1.0 - torch.pow(1.0 - t, 2.0)

            eps = torch.randn_like(z)
            beta = torch.sqrt((1.0 - t) ** 2 + (PATH_EPS ** 2))
            x_t = t * z + beta * eps
            target = flow_target(z, x_t, t, beta_eps=beta_eps)

            u_hat = forward_model(
                model=model,
                x_t=x_t,
                t=t,
                class_labels=class_labels,
            )

            weights = compute_loss_weights(
                z=z,
                t=t,
                loss_mode=loss_mode,
                surface_band=surface_band_model,
                surface_weight=surface_weight,
                time_weight=time_weight,
            )
            loss = (weights * (u_hat - target) ** 2).mean()

            for i in range(z.shape[0]):
                t_i = float(t.view(z.shape[0])[i].item())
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

            if log_every and epoch % log_every == 0 and batch_idx == 1:
                print(
                    f"[epoch {epoch}] loss={loss.item():.6f} "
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

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            global_step += 1
            with open(log_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([epoch, global_step, float(loss.detach().cpu().item())])

        if epoch % save_every == 0:
            save_atomic_torch(model.state_dict(), os.path.join(out_dir, "model.pt"))
            save_atomic_torch(optimizer.state_dict(), os.path.join(out_dir, "optimizer.pt"))
            save_atomic_torch({"epoch": epoch, "global_step": global_step}, os.path.join(out_dir, "train_state.pt"))

        if save_samples_every and epoch % save_samples_every == 0:
            sample_after_train(
                model=model,
                dataset=dataset,
                out_dir=out_dir,
                ode_steps=ode_steps,
                sample_seed=sample_seed,
                target_sample=target_sample,
                beta_eps=beta_eps,
                sample_tag=f"epoch{epoch}",
                save_intermediate_every=save_intermediate_every,
            )

    return model, dataset


def sample_after_train(
    model,
    dataset: MeshSDFDataset,
    out_dir: str,
    ode_steps: int,
    sample_seed: Optional[int] = None,
    target_sample: bool = False,
    beta_eps: float = 1e-4,
    sample_tag: Optional[str] = None,
    sample_class: Optional[int] = None,
    save_intermediate_every: int = 20,
) -> None:
    model.eval()
    device = next(model.parameters()).device
    print("Sampling SDF from trained flow...", flush=True)
    if sample_seed is not None:
        torch.manual_seed(sample_seed)

    ref = dataset.get_reference(sample_class=sample_class).to(device=device, dtype=torch.float32)
    x = torch.randn_like(ref).unsqueeze(0)
    z = ref.unsqueeze(0)
    class_labels = None
    if dataset.has_condition_labels:
        if sample_class is None:
            sample_class = int(dataset.entries[0]["class_label"])
        class_labels = torch.tensor([sample_class], dtype=torch.long, device=device)

    os.makedirs(out_dir, exist_ok=True)
    suffix = f"_{sample_tag}" if sample_tag else ""
    if dataset.has_condition_labels and sample_class is not None:
        suffix = f"{suffix}_class{sample_class}"
    if save_intermediate_every and save_intermediate_every > 0:
        save_sample_snapshot(x, dataset, out_dir, f"{suffix}_step000")

    dt = 1.0 / ode_steps
    with torch.no_grad():
        for i in range(ode_steps):
            t0_raw = torch.tensor((i / ode_steps), dtype=torch.float32, device=device).view(1, 1, 1, 1, 1)
            if target_sample:
                u1 = flow_target(z, x, t0_raw.expand_as(x), beta_eps=beta_eps)
            else:
                u1 = forward_model(
                    model=model,
                    x_t=x,
                    t=t0_raw,
                    class_labels=class_labels,
                )

            x_mid = x + 0.5 * dt * u1
            t_mid_raw = torch.tensor(((i + 0.5) / ode_steps), dtype=torch.float32, device=device).view(1, 1, 1, 1, 1)
            if target_sample:
                u2 = flow_target(z, x_mid, t_mid_raw.expand_as(x_mid), beta_eps=beta_eps)
            else:
                u2 = forward_model(
                    model=model,
                    x_t=x_mid,
                    t=t_mid_raw,
                    class_labels=class_labels,
                )

            x = x + dt * u2
            step_num = i + 1
            if save_intermediate_every and save_intermediate_every > 0 and step_num % save_intermediate_every == 0:
                save_sample_snapshot(x, dataset, out_dir, f"{suffix}_step{step_num:03d}")

    save_sample_snapshot(x, dataset, out_dir, suffix)


def parse_downsample_shape(values: Optional[List[int]]) -> Optional[Tuple[int, int, int]]:
    if values is None:
        return None
    if len(values) != 3:
        raise ValueError("--downsample_shape requires exactly 3 integers: D H W")
    return tuple(int(v) for v in values)


def main() -> None:
    parser = argparse.ArgumentParser(description="Flow Matching over 3D OASIS brain SDF volumes")
    parser.add_argument(
        "--stage",
        choices=["direct_fm", "ae_train", "latent_fm", "latent_sample"],
        default="direct_fm",
        help="Pipeline stage to run.",
    )
    parser.add_argument(
        "--metadata_csv",
        type=str,
        default=DEFAULT_METADATA_CSV,
        help=(
            "Optional metadata CSV. If omitted, the dataset is built by scanning "
            "data/oasis1_neurite/OASIS_OAS1_0001_MR1 through OASIS_OAS1_0457_MR1 "
            "for aligned_seg35.nii.gz."
        ),
    )
    parser.add_argument("--out_dir", required=True, type=str)
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--beta_eps", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--save_samples_every", type=int, default=100)
    parser.add_argument("--log_every", type=int, default=10, help="Print target stats every N epochs.")
    parser.add_argument("--sample_after_train", action="store_true")
    parser.add_argument("--sample_only", action="store_true")
    parser.add_argument("--ode_steps", type=int, default=50)
    parser.add_argument("--sample_seed", type=int, default=None)
    parser.add_argument("--sample_index", type=int, default=0)
    parser.add_argument("--sample_class", type=int, default=None)
    parser.add_argument(
        "--save_intermediate_every",
        type=int,
        default=20,
        help="During sampling, save intermediate SDFs/meshes every N ODE steps. Use <=0 to disable.",
    )
    parser.add_argument("--label_csv", type=str, default=None, help="Optional CSV with class_label and segmentation_path/img_path/subject_id.")
    parser.add_argument(
        "--condition_mode",
        choices=["class_only", "mri_only", "mri_and_class"],
        default="class_only",
        help=(
            "Conditioning mode for latent FM. class_only preserves current label conditioning, "
            "mri_only uses aligned_norm.nii.gz volumes, and mri_and_class uses both."
        ),
    )
    parser.add_argument("--seg_labels", type=int, nargs="+", default=DEFAULT_SEG35_LABELS)
    parser.add_argument(
        "--downsample_shape",
        type=int,
        nargs=3,
        default=None,
        metavar=("D", "H", "W"),
        help="Optional working SDF resolution. If omitted, uses the original volume shape.",
    )
    parser.add_argument("--overfit_k", type=int, default=None)
    parser.add_argument("--loss_mode", choices=["regular", "surface", "surface_time"], default="surface")
    parser.add_argument("--surface_band", type=float, default=2.0)
    parser.add_argument("--surface_weight", type=float, default=4.0)
    parser.add_argument("--time_weight", type=float, default=2.0)
    parser.add_argument("--target_sample", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    downsample_shape = parse_downsample_shape(args.downsample_shape)
    device = get_device()
    print(f"Using device: {device}", flush=True)

    if args.stage == "direct_fm" and args.condition_mode in {"mri_only", "mri_and_class"}:
        raise ValueError("MRI volume conditioning is currently supported only for latent_fm and latent_sample stages.")

    if args.stage == "ae_train":
        train_autoencoder(
            metadata_csv=args.metadata_csv,
            out_dir=args.out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            save_every=args.save_every,
            seed=args.seed,
            seg_labels=args.seg_labels,
            label_csv=args.label_csv,
            log_every=args.log_every,
            loss_mode=args.loss_mode,
            surface_band=args.surface_band,
            surface_weight=args.surface_weight,
            resume=args.resume,
            downsample_shape=downsample_shape,
            overfit_k=args.overfit_k,
        )
        return

    if args.stage == "latent_fm":
        model, _, latent_dataset, ae_model, mri_encoder = train_latent_fm(
            metadata_csv=args.metadata_csv,
            out_dir=args.out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            beta_eps=args.beta_eps,
            save_every=args.save_every,
            seed=args.seed,
            seg_labels=args.seg_labels,
            label_csv=args.label_csv,
            log_every=args.log_every,
            loss_mode=args.loss_mode,
            surface_band=args.surface_band,
            surface_weight=args.surface_weight,
            time_weight=args.time_weight,
            condition_mode=args.condition_mode,
            save_samples_every=args.save_samples_every,
            ode_steps=args.ode_steps,
            sample_seed=args.sample_seed,
            target_sample=args.target_sample,
            sample_index=args.sample_index,
            resume=args.resume,
            downsample_shape=downsample_shape,
            overfit_k=args.overfit_k,
            save_intermediate_every=args.save_intermediate_every,
        )
        if args.sample_after_train:
            sample_latent_after_train(
                model=model,
                mri_encoder=mri_encoder,
                latent_dataset=latent_dataset,
                ae_model=ae_model,
                out_dir=args.out_dir,
                ode_steps=args.ode_steps,
                sample_seed=args.sample_seed,
                target_sample=args.target_sample,
                beta_eps=args.beta_eps,
                condition_mode=args.condition_mode,
                sample_index=args.sample_index,
                sample_class=args.sample_class,
                save_intermediate_every=args.save_intermediate_every,
            )
        return

    if args.stage == "latent_sample":
        base_dataset = MeshSDFDataset(
            metadata_csv=args.metadata_csv,
            seg_labels=args.seg_labels,
            label_csv=args.label_csv,
            downsample_shape=downsample_shape,
            overfit_k=args.overfit_k,
            seed=args.seed,
        )
        ae_model = SDFAutoencoder3D().to(device)
        load_ae_checkpoint(ae_model, args.out_dir, device)
        latent_mean, latent_std = load_latent_stats(args.out_dir)
        latent_dataset = LatentDataset(
            base_dataset=base_dataset,
            ae_model=ae_model,
            latent_mean=latent_mean,
            latent_std=latent_std,
            surface_band=args.surface_band,
            loss_mode=args.loss_mode,
            condition_mode=args.condition_mode,
            device=device,
        )
        mri_encoder = MRIConditionEncoder3D().to(device) if latent_dataset.uses_mri_condition else None
        model = build_model(
            num_classes=latent_dataset.num_classes,
            in_channels=LATENT_CHANNELS,
            out_channels=LATENT_CHANNELS,
            condition_mode=args.condition_mode,
        ).to(device)
        if not args.target_sample:
            model_path = latent_model_path(args.out_dir, args.condition_mode)
            if not os.path.isfile(model_path):
                raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
            model.load_state_dict(torch.load(model_path, map_location=device))
            if mri_encoder is not None:
                encoder_path = mri_encoder_path(args.out_dir, args.condition_mode)
                if not os.path.isfile(encoder_path):
                    raise FileNotFoundError(f"MRI encoder checkpoint not found: {encoder_path}")
                mri_encoder.load_state_dict(torch.load(encoder_path, map_location=device))
        sample_latent_after_train(
            model=model,
            mri_encoder=mri_encoder,
            latent_dataset=latent_dataset,
            ae_model=ae_model,
            out_dir=args.out_dir,
            ode_steps=args.ode_steps,
            sample_seed=args.sample_seed,
            target_sample=args.target_sample,
            beta_eps=args.beta_eps,
            condition_mode=args.condition_mode,
            sample_index=args.sample_index,
            sample_class=args.sample_class,
            save_intermediate_every=args.save_intermediate_every,
        )
        return

    if args.sample_only:
        dataset = MeshSDFDataset(
            metadata_csv=args.metadata_csv,
            seg_labels=args.seg_labels,
            label_csv=args.label_csv,
            downsample_shape=downsample_shape,
            overfit_k=args.overfit_k,
            seed=args.seed,
        )
        model = build_model(num_classes=dataset.num_classes)
        model.to(device)
        if not args.target_sample:
            model_path = os.path.join(args.out_dir, "model.pt")
            if not os.path.isfile(model_path):
                raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
            model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        model, dataset = train(
            metadata_csv=args.metadata_csv,
            out_dir=args.out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            beta_eps=args.beta_eps,
            save_every=args.save_every,
            seed=args.seed,
            seg_labels=args.seg_labels,
            label_csv=args.label_csv,
            log_every=args.log_every,
            loss_mode=args.loss_mode,
            surface_band=args.surface_band,
            surface_weight=args.surface_weight,
            time_weight=args.time_weight,
            save_samples_every=args.save_samples_every,
            ode_steps=args.ode_steps,
            sample_seed=args.sample_seed,
            target_sample=args.target_sample,
            resume=args.resume,
            downsample_shape=downsample_shape,
            overfit_k=args.overfit_k,
            save_intermediate_every=args.save_intermediate_every,
        )

    if args.sample_after_train or args.sample_only:
        sample_after_train(
            model=model,
            dataset=dataset,
            out_dir=args.out_dir,
            ode_steps=args.ode_steps,
            sample_seed=args.sample_seed,
            target_sample=args.target_sample,
            beta_eps=args.beta_eps,
            sample_class=args.sample_class,
            save_intermediate_every=args.save_intermediate_every,
        )


if __name__ == "__main__":
    main()
