import glob
import os
from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from pathlib import Path
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from config import DATA_DIR
from torch.utils.data import DataLoader, Dataset


DEFAULT_PATCH_SIZE = 224
DEFAULT_PATCH_STRIDE = 224


def iter_patch_offsets(
    height: int, width: int, patch_size: int, stride: int
) -> Iterator[Tuple[int, int]]:
    if stride <= 0:
        raise ValueError("stride must be a positive integer")
    max_row = height - patch_size + 1
    max_col = width - patch_size + 1
    for row in range(0, max_row, stride):
        for col in range(0, max_col, stride):
            yield row, col


@dataclass
class SamplePaths:
    base: str
    dem: str
    snow: str
    emb: str


class SnowDEM_Dataset(Dataset):
    """Dataset of fixed-size DEM patches paired with snow depth and Galileo embeddings."""

    def __init__(
        self,
        root: str,
        transform=None,
        patch_size: int = DEFAULT_PATCH_SIZE,
        stride: int = DEFAULT_PATCH_STRIDE,
        normalize_dem: bool = True,
    ):
        self.root = root
        self.transform = transform
        self.patch_size = patch_size
        self.stride = stride
        self.normalize_dem = normalize_dem
        self.samples = self._find_samples()
        self.patches = self._build_patch_index()

    def _find_samples(self) -> List[SamplePaths]:
        nested_samples = self._find_nested_layout_samples()
        if nested_samples:
            return nested_samples
        return self._find_flat_layout_samples()

    def _find_flat_layout_samples(self) -> List[SamplePaths]:
        dem_paths = sorted(glob.glob(os.path.join(self.root, "*_dem.tif")))
        samples: List[SamplePaths] = []
        for dem_path in dem_paths:
            base = os.path.splitext(os.path.basename(dem_path))[0].replace("_dem", "")
            snow_path = os.path.join(self.root, f"{base}_sf.tif")
            emb_candidates = [
                os.path.join(self.root, f"{base}_emb.tif"),
                os.path.join(self.root, f"{base}_emb.tiff"),
                os.path.join(self.root, f"{base}_emb.pt"),
            ]
            emb_path = next((path for path in emb_candidates if os.path.exists(path)), None)
            if os.path.exists(snow_path) and emb_path is not None:
                samples.append(SamplePaths(base=base, dem=dem_path, snow=snow_path, emb=emb_path))
        return samples

    def _find_nested_layout_samples(self) -> List[SamplePaths]:
        dem_candidates = sorted(
            glob.glob(os.path.join(self.root, "UAV_DEM", "*.tif"))
            + glob.glob(os.path.join(self.root, "UAV_DEM", "*.tiff"))
        )
        snow_candidates = sorted(
            glob.glob(os.path.join(self.root, "UAV_snow_depth", "*.tif"))
            + glob.glob(os.path.join(self.root, "UAV_snow_depth", "*.tiff"))
        )
        emb_candidates = [
            os.path.join(self.root, "embedding", "emb.tif"),
            os.path.join(self.root, "embedding", "emb.tiff"),
            os.path.join(self.root, "embedding", "emb.pt"),
        ]
        emb_path = next((path for path in emb_candidates if os.path.exists(path)), None)

        if not dem_candidates or not snow_candidates or emb_path is None:
            return []

        dem_path = dem_candidates[0]
        samples: List[SamplePaths] = []
        for snow_path in snow_candidates:
            snow_name = os.path.splitext(os.path.basename(snow_path))[0]
            samples.append(
                SamplePaths(
                    base=snow_name,
                    dem=dem_path,
                    snow=snow_path,
                    emb=emb_path,
                )
            )
        return samples

    def _build_patch_index(self) -> List[dict]:
        patches = []
        for sample_idx, sample in enumerate(self.samples):
            with rasterio.open(sample.dem) as dem_ds, rasterio.open(sample.snow) as snow_ds:
                height = min(dem_ds.height, snow_ds.height)
                width = min(dem_ds.width, snow_ds.width)
            for row, col in iter_patch_offsets(height, width, self.patch_size, self.stride):
                patches.append(
                    {
                        "sample_idx": sample_idx,
                        "row": row,
                        "col": col,
                    }
                )
        return patches

    def __len__(self) -> int:
        return len(self.patches)

    @staticmethod
    def _replace_nodata(data: np.ndarray, nodata: Optional[float]) -> np.ndarray:
        if nodata is not None:
            data = np.where(data == nodata, np.nan, data)
        return data.astype(np.float32, copy=False)

    def _read_single_band_raster(self, path: str) -> np.ndarray:
        with rasterio.open(path) as ds:
            patch = ds.read(1)
            return self._replace_nodata(patch, ds.nodata)

    def _read_single_band_patch(self, path: str, row: int, col: int) -> np.ndarray:
        window = Window(col, row, self.patch_size, self.patch_size)
        with rasterio.open(path) as ds:
            patch = ds.read(
                1,
                window=window,
                boundless=True,
                fill_value=0.0,
                out_shape=(self.patch_size, self.patch_size),
            )
            return self._replace_nodata(patch, ds.nodata)

    def _read_embedding_patch_from_tif(self, sample: SamplePaths, row: int, col: int) -> np.ndarray:
        window = Window(col, row, self.patch_size, self.patch_size)
        with rasterio.open(sample.dem) as dem_ds, rasterio.open(sample.emb) as emb_ds:
            with WarpedVRT(
                emb_ds,
                crs=dem_ds.crs,
                transform=dem_ds.transform,
                width=dem_ds.width,
                height=dem_ds.height,
                resampling=Resampling.bilinear,
                nodata=0.0,
            ) as vrt:
                emb_patch = vrt.read(
                    window=window,
                    out_shape=(vrt.count, self.patch_size, self.patch_size),
                )
            return self._replace_nodata(emb_patch, emb_ds.nodata)

    def _read_embedding_from_pt(self, sample: SamplePaths) -> torch.Tensor:
        emb = torch.load(sample.emb, map_location="cpu")
        if not isinstance(emb, torch.Tensor):
            emb = torch.as_tensor(emb)
        if emb.ndim != 3:
            raise ValueError(f"Expected 3D embedding tensor in {sample.emb}, got shape {tuple(emb.shape)}")
        if emb.shape[0] > 8 and emb.shape[-1] <= 8:
            emb = emb.permute(2, 0, 1)
        return emb.to(torch.float32)

    def _read_embedding_patch_from_pt(self, sample: SamplePaths, row: int, col: int) -> np.ndarray:
        emb = self._read_embedding_from_pt(sample)
        src_h, src_w = emb.shape[-2:]
        with rasterio.open(sample.dem) as dem_ds:
            scale_y = src_h / dem_ds.height
            scale_x = src_w / dem_ds.width
        src_row0 = max(0, min(src_h - 1, int(np.floor(row * scale_y))))
        src_col0 = max(0, min(src_w - 1, int(np.floor(col * scale_x))))
        src_row1 = max(src_row0 + 1, min(src_h, int(np.ceil((row + self.patch_size) * scale_y))))
        src_col1 = max(src_col0 + 1, min(src_w, int(np.ceil((col + self.patch_size) * scale_x))))
        emb_patch = emb[:, src_row0:src_row1, src_col0:src_col1]
        emb_patch = F.interpolate(
            emb_patch.unsqueeze(0),
            size=(self.patch_size, self.patch_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        return emb_patch.numpy()

    def _read_embedding_raster(self, sample: SamplePaths) -> np.ndarray:
        if sample.emb.endswith(".tif"):
            return self._read_embedding_from_tif(sample)
        if sample.emb.endswith(".tiff"):
            return self._read_embedding_from_tif(sample)
        if sample.emb.endswith(".pt"):
            return self._read_embedding_from_pt(sample).numpy()
        raise ValueError(f"Unsupported embedding format: {sample.emb}")

    def _read_embedding_patch(self, sample: SamplePaths, row: int, col: int) -> np.ndarray:
        if sample.emb.endswith(".tif") or sample.emb.endswith(".tiff"):
            return self._read_embedding_patch_from_tif(sample, row, col)
        if sample.emb.endswith(".pt"):
            return self._read_embedding_patch_from_pt(sample, row, col)
        raise ValueError(f"Unsupported embedding format: {sample.emb}")

    def _read_embedding_from_tif(self, sample: SamplePaths) -> np.ndarray:
        with rasterio.open(sample.dem) as dem_ds, rasterio.open(sample.emb) as emb_ds:
            emb_patch = emb_ds.read(
                out_shape=(emb_ds.count, dem_ds.height, dem_ds.width),
                resampling=Resampling.bilinear,
                boundless=True,
                fill_value=0.0,
            )
            return self._replace_nodata(emb_patch, emb_ds.nodata)

    @staticmethod
    def _normalize_dem_patch(dem_patch: np.ndarray) -> np.ndarray:
        finite = np.isfinite(dem_patch)
        if not np.any(finite):
            return np.zeros_like(dem_patch, dtype=np.float32)
        mean = float(np.nanmean(dem_patch))
        std = float(np.nanstd(dem_patch))
        if std < 1e-6:
            std = 1.0
        normalized = (dem_patch - mean) / std
        normalized[~finite] = 0.0
        return normalized.astype(np.float32, copy=False)

    def __getitem__(self, idx: int):
        patch_meta = self.patches[idx]
        sample = self.samples[patch_meta["sample_idx"]]
        row = patch_meta["row"]
        col = patch_meta["col"]

        dem_patch = self._read_single_band_patch(sample.dem, row, col)
        snow_patch = self._read_single_band_patch(sample.snow, row, col)
        emb_patch = self._read_embedding_patch(sample, row, col)

        valid_mask = np.isfinite(snow_patch).astype(np.float32)
        if self.normalize_dem:
            dem_patch = self._normalize_dem_patch(dem_patch)
        else:
            dem_patch = np.nan_to_num(dem_patch, nan=0.0)
        snow_patch = np.nan_to_num(snow_patch, nan=0.0)
        emb_patch = np.nan_to_num(emb_patch, nan=0.0)

        if self.transform is not None:
            return self.transform(dem_patch, emb_patch, snow_patch, valid_mask)

        dem_tensor = torch.from_numpy(dem_patch).unsqueeze(0)
        emb_tensor = torch.from_numpy(emb_patch)
        snow_tensor = torch.from_numpy(snow_patch).unsqueeze(0)
        mask_tensor = torch.from_numpy(valid_mask).unsqueeze(0)
        return dem_tensor, emb_tensor, snow_tensor, mask_tensor


class PatchTransform:
    def __call__(
        self,
        dem_patch: np.ndarray,
        emb_patch: np.ndarray,
        snow_patch: np.ndarray,
        valid_mask: np.ndarray,
    ):
        dem_tensor = torch.from_numpy(dem_patch).unsqueeze(0)
        emb_tensor = torch.from_numpy(emb_patch)
        snow_tensor = torch.from_numpy(snow_patch).unsqueeze(0)
        mask_tensor = torch.from_numpy(valid_mask).unsqueeze(0)
        return dem_tensor, emb_tensor, snow_tensor, mask_tensor


class ResizeTransform(PatchTransform):
    """Backward-compatible alias; the dataset already emits fixed-size patches."""


def plot_dataset_patches(
    dataset: SnowDEM_Dataset,
    num_patches: int = 4,
    random_seed: Optional[int] = 42,
    output_path: Optional[str] = None,
) -> Path:
    if len(dataset) == 0:
        raise ValueError("Dataset is empty; no patches available to plot.")

    rng = np.random.default_rng(random_seed)
    patch_indices = rng.choice(len(dataset), size=min(num_patches, len(dataset)), replace=False)
    num_rows = len(patch_indices)

    fig, axes = plt.subplots(num_rows, 3, figsize=(12, num_rows * 3.5), squeeze=False)
    column_titles = ["DEM", "Embedding", "Snow Depth"]

    for row_idx, patch_idx in enumerate(patch_indices):
        dem_tensor, emb_tensor, snow_tensor, mask_tensor = dataset[patch_idx]
        dem_patch = dem_tensor.squeeze(0).numpy()
        snow_patch = snow_tensor.squeeze(0).numpy()
        emb_patch = emb_tensor.numpy()
        valid_mask = mask_tensor.squeeze(0).numpy().astype(bool)

        dem_vmin = float(np.nanpercentile(dem_patch, 5))
        dem_vmax = float(np.nanpercentile(dem_patch, 95))
        snow_masked = np.where(valid_mask, snow_patch, np.nan)
        emb_summary = np.linalg.norm(np.moveaxis(emb_patch, 0, -1), axis=-1)

        patch_meta = dataset.patches[patch_idx]
        sample = dataset.samples[patch_meta["sample_idx"]]
        row_label = f"{sample.base}\nidx={patch_idx} row={patch_meta['row']} col={patch_meta['col']}"

        dem_ax = axes[row_idx, 0]
        emb_ax = axes[row_idx, 1]
        snow_ax = axes[row_idx, 2]

        dem_ax.imshow(dem_patch, cmap="terrain", vmin=dem_vmin, vmax=dem_vmax)
        emb_ax.imshow(emb_summary, cmap="magma")
        snow_ax.imshow(snow_masked, cmap="Blues")

        for col_idx, ax in enumerate((dem_ax, emb_ax, snow_ax)):
            if row_idx == 0:
                ax.set_title(column_titles[col_idx], fontsize=11)
            ax.set_xticks([])
            ax.set_yticks([])

        dem_ax.set_ylabel(row_label, fontsize=9)

    fig.suptitle("SnowDEM patch alignment samples", fontsize=14)
    fig.tight_layout()

    if output_path is None:
        output_path = str(Path(dataset.root) / "snow_dem_alignment.png")
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_file


def create_snowdem_dataloader(
    root: str,
    batch_size: int,
    transform=None,
    patch_size: int = DEFAULT_PATCH_SIZE,
    stride: int = DEFAULT_PATCH_STRIDE,
    shuffle: bool = True,
    num_workers: int = 0,
    drop_last: bool = False,
) -> DataLoader:
    dataset = SnowDEM_Dataset(root=root, transform=transform, patch_size=patch_size, stride=stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
    )


if __name__ == "__main__":
    dataset = SnowDEM_Dataset(DATA_DIR)
    print(f"Samples: {len(dataset)} patches")
    output_file = plot_dataset_patches(dataset)
    print(f"Saved alignment figure to {output_file}")
