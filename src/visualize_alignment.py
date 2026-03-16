#!/usr/bin/env python3
"""Visualise how the Galileo embeddings align with the DEM and snow‑depth raster.

Usage:
    python scripts/visualize_alignment.py <root_dir> [--output path.png]

The script expects the four files per sample in ``<root_dir>``:
    * *_dem.tif – Digital Elevation Model (height)
    * *_sf.tif  – Snow‑depth raster (target)
    * *_emb.pt  – Torch tensor of Galileo embeddings
    * *_rgb.tif – RGB orthomosaic (optional)

It loads the DEM and snowfall rasters, reads the embeddings tensor, and creates an
interactive matplotlib window showing:

* DEM as a gray background image.
* Snow‑depth as a semi‑transparent overlay.
* Embedded features plotted as coloured points based on the embedding vector’s
  first component.
"""

import os
import argparse
import numpy as np
import rasterio
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pyproj import CRS, Geod, Transformer
from rasterio.transform import rowcol
from rasterio.warp import transform, transform_bounds
from pathlib import Path
from sklearn.cluster import KMeans

DATA_DIR = Path.home() / "seagate2tb" / "snow" / "data"
OUTPUT_DIR = Path.home() / "seagate2tb" / "snow" / "out"
UNET_PATCH_SIZE = 224
UNET_PATCH_STRIDE = 224


def polygon_area_m2(xs, ys, src_crs):
    """Return polygon area in m^2 using geodesic area on WGS84."""
    if src_crs is None:
        return np.nan
    try:
        crs_obj = CRS.from_user_input(src_crs)
        if crs_obj.is_geographic:
            lons, lats = xs, ys
        else:
            transformer = Transformer.from_crs(crs_obj, "EPSG:4326", always_xy=True)
            lons, lats = transformer.transform(xs, ys)
        geod = Geod(ellps="WGS84")
        area, _ = geod.polygon_area_perimeter(lons, lats)
        return abs(area)
    except Exception:
        return np.nan


def raster_cell_area_m2(ds):
    """Return average raster cell area in m^2."""
    if ds.crs is not None:
        try:
            crs_obj = CRS.from_user_input(ds.crs)
            if crs_obj.is_projected:
                unit_name = (crs_obj.axis_info[0].unit_name or "").lower() if crs_obj.axis_info else ""
                if "metre" in unit_name or "meter" in unit_name:
                    return abs(ds.transform.a * ds.transform.e - ds.transform.b * ds.transform.d)
        except Exception:
            pass

    # Fallback: geodesic area of one representative pixel.
    x0, y0 = ds.transform * (0, 0)
    x1, y1 = ds.transform * (1, 0)
    x2, y2 = ds.transform * (1, 1)
    x3, y3 = ds.transform * (0, 1)
    return polygon_area_m2([x0, x1, x2, x3, x0], [y0, y1, y2, y3, y0], ds.crs)


def raster_total_area_m2(ds):
    """Return total raster footprint area in m^2."""
    w, h = ds.width, ds.height
    x0, y0 = ds.transform * (0, 0)
    x1, y1 = ds.transform * (w, 0)
    x2, y2 = ds.transform * (w, h)
    x3, y3 = ds.transform * (0, h)
    return polygon_area_m2([x0, x1, x2, x3, x0], [y0, y1, y2, y3, y0], ds.crs)


def raster_pixel_size_m(ds):
    """Return approximate pixel size as (x_size_m, y_size_m)."""
    if ds.crs is not None:
        try:
            crs_obj = CRS.from_user_input(ds.crs)
            if crs_obj.is_projected:
                unit_name = (crs_obj.axis_info[0].unit_name or "").lower() if crs_obj.axis_info else ""
                if "metre" in unit_name or "meter" in unit_name:
                    x_size = float(np.hypot(ds.transform.a, ds.transform.d))
                    y_size = float(np.hypot(ds.transform.b, ds.transform.e))
                    return abs(x_size), abs(y_size)
        except Exception:
            pass

    x0, y0 = ds.transform * (0, 0)
    x1, y1 = ds.transform * (1, 0)
    x2, y2 = ds.transform * (0, 1)
    return (
        np.sqrt(polygon_area_m2([x0, x1, x1, x0, x0], [y0, y1, y0, y0, y0], ds.crs)),
        np.sqrt(polygon_area_m2([x0, x0, x2, x2, x0], [y0, y2, y2, y0, y0], ds.crs)),
    )


def iter_patch_boxes(height, width, patch_size, stride):
    """Yield full patch boxes in image pixel coordinates."""
    if stride <= 0:
        raise ValueError("stride must be a positive integer")
    max_row = height - patch_size + 1
    max_col = width - patch_size + 1
    for row in range(0, max_row, stride):
        for col in range(0, max_col, stride):
            yield col, row, patch_size, patch_size


def replace_large_with_neighbor_mean(data, threshold=3000.0):
    """Replace values above ``threshold`` with the mean of 8 neighboring cells."""
    if data is None:
        return None

    def _filter_2d(arr2d):
        arr = arr2d.astype(np.float32, copy=True)
        invalid_mask = arr > threshold
        if not np.any(invalid_mask):
            return arr

        arr_for_neighbors = arr.copy()
        arr_for_neighbors[invalid_mask] = np.nan

        padded = np.pad(arr_for_neighbors, 1, mode="constant", constant_values=np.nan)
        neighbors = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                neighbors.append(
                    padded[1 + dy : 1 + dy + arr.shape[0], 1 + dx : 1 + dx + arr.shape[1]]
                )

        neighbor_stack = np.stack(neighbors, axis=0)
        valid_counts = np.sum(~np.isnan(neighbor_stack), axis=0)
        neighbor_sum = np.nansum(neighbor_stack, axis=0)
        neighbor_mean = np.divide(
            neighbor_sum,
            valid_counts,
            out=np.full_like(arr, np.nan, dtype=np.float32),
            where=valid_counts > 0,
        )

        arr[invalid_mask] = neighbor_mean[invalid_mask]
        return arr

    if data.ndim == 2:
        return _filter_2d(data)
    if data.ndim == 3:
        return np.stack([_filter_2d(band) for band in data], axis=0)
    return data


def load_raster(path):
    """Return raster data array.
    Gracefully handle read errors and return None.
    """
    try:
        with rasterio.open(path) as ds:
            if ds.count > 1:
                data = ds.read().astype(np.float32)  # shape (bands, H, W)
            else:
                data = ds.read(1).astype(np.float32)  # shape (H, W)
            nodata = ds.nodata
            if nodata is not None:
                data = np.where(data == nodata, np.nan, data)
            return data
    except Exception as e:
        print(f"WARNING: Unable to load raster {path}: {e}")
        return None


def plot_alignment(
    sample_dir,
    out_path=None,
    show_embedding_grid=False,
    unet_patch_size=UNET_PATCH_SIZE,
    unet_patch_stride=UNET_PATCH_STRIDE,
):
    dem_path = os.path.join(sample_dir, "UAV_DEM/HBEF_WS3_2025-04-25_50cmGrid_baseline_m.tiff")
    sf_path = os.path.join(sample_dir, "UAV_snow_depth/HBEF_WS3_2025-01-16_HB_WS3_method_DEMdifBIL_baseline_2025-04-25_50cmGrid_snowdepth_cm.tif")
    rgb_path = os.path.join(sample_dir, "UAV_RGB_optical/HBEF_WS3_2025-01-16_RGB_orthomosaic_miniRanger.tif")
    emb_path = os.path.join(sample_dir, "embeddings/embeddings.tif")

    dem = load_raster(dem_path)
    # load snow‑depth raster, which may have NaNs for no‑data areas
    sf = load_raster(sf_path)
    dem = replace_large_with_neighbor_mean(dem, threshold=3000.0)
    sf = replace_large_with_neighbor_mean(sf, threshold=3000.0)

    # read RGB orthomosaic 
    rgb = load_raster(rgb_path)

    def print_min_max(name, arr):
        if arr is None:
            print(f"{name}: missing")
            return
        finite = np.isfinite(arr)
        if not np.any(finite):
            print(f"{name}: min=nan, max=nan")
            return
        print(f"{name}: min={np.nanmin(arr):.3f}, max={np.nanmax(arr):.3f}")

    print_min_max("DEM", dem)
    print_min_max("Snow Depth", sf)
    print_min_max("RGB", rgb)

    # read embeddings as tif
    emb = load_raster(emb_path)
    if emb is None:
        raise ValueError(f"Embedding not found in {emb_path}")

    # Compute embedding raster footprint in DEM pixel coordinates.
    dem_rect = None
    dem_grid_lines = []
    dem_patch_boxes = []
    try:
        with rasterio.open(dem_path) as dem_ds, rasterio.open(emb_path) as emb_ds:
            dem_patch_boxes = list(
                iter_patch_boxes(dem_ds.height, dem_ds.width, unet_patch_size, unet_patch_stride)
            )
            print(
                f"U-Net patch boxes on DEM: {len(dem_patch_boxes)} "
                f"({unet_patch_size}x{unet_patch_size} pixels each, stride={unet_patch_stride})"
            )
            emb_bounds = emb_ds.bounds
            if dem_ds.crs is not None and emb_ds.crs is not None and dem_ds.crs != emb_ds.crs:
                left, bottom, right, top = transform_bounds(
                    emb_ds.crs, dem_ds.crs, emb_bounds.left, emb_bounds.bottom, emb_bounds.right, emb_bounds.top
                )
            else:
                left, bottom, right, top = emb_bounds.left, emb_bounds.bottom, emb_bounds.right, emb_bounds.top

            xs = [left, right, right, left]
            ys = [top, top, bottom, bottom]
            rows, cols = rowcol(dem_ds.transform, xs, ys, op=lambda v: v)
            x_min, x_max = float(np.min(cols)), float(np.max(cols))
            y_min, y_max = float(np.min(rows)), float(np.max(rows))
            dem_rect = (x_min, y_min, x_max - x_min, y_max - y_min)

            emb_h, emb_w = emb_ds.height, emb_ds.width
            emb_cell_count = emb_h * emb_w
            dem_cells_per_emb_cell = (
                (dem_rect[2] * dem_rect[3]) / emb_cell_count if emb_cell_count > 0 else float("nan")
            )

            dem_cell_area_m2 = raster_cell_area_m2(dem_ds)
            dem_total_area_m2 = raster_total_area_m2(dem_ds)
            emb_cell_area_m2 = raster_cell_area_m2(emb_ds)
            emb_total_area_m2 = raster_total_area_m2(emb_ds)
            dem_px_x_m, dem_px_y_m = raster_pixel_size_m(dem_ds)
            emb_px_x_m, emb_px_y_m = raster_pixel_size_m(emb_ds)
            x_ratio = emb_px_x_m / dem_px_x_m if np.isfinite(dem_px_x_m) and dem_px_x_m > 0 else float("nan")
            y_ratio = emb_px_y_m / dem_px_y_m if np.isfinite(dem_px_y_m) and dem_px_y_m > 0 else float("nan")
            dem_cells_per_emb_cell_area = (
                emb_cell_area_m2 / dem_cell_area_m2
                if np.isfinite(emb_cell_area_m2) and np.isfinite(dem_cell_area_m2) and dem_cell_area_m2 > 0
                else float("nan")
            )

            print(
                f"Embedding grid cells: {emb_cell_count}, "
                f"DEM cells per embedding cell (avg): {dem_cells_per_emb_cell:.3f}"
            )
            print(
                f"DEM pixel size: {dem_px_x_m:.3f} m x {dem_px_y_m:.3f} m, "
                f"Embedding pixel size: {emb_px_x_m:.3f} m x {emb_px_y_m:.3f} m"
            )
            print(
                f"Embedding-to-DEM pixel ratio: {x_ratio:.3f} x {y_ratio:.3f} "
                f"(expected about 30 x 30 if 15 m vs 0.5 m)"
            )
            print(
                f"Expected DEM cells per embedding cell from resolution ratio: {(x_ratio * y_ratio):.3f}"
            )
            print(f"DEM cell area (avg): {dem_cell_area_m2:.3f} m^2, DEM total area: {dem_total_area_m2:.3f} m^2")
            print(
                f"Embedding cell area (avg): {emb_cell_area_m2:.3f} m^2, "
                f"Embedding total area: {emb_total_area_m2:.3f} m^2"
            )
            print(f"DEM cells per embedding cell (area-based): {dem_cells_per_emb_cell_area:.3f}")

            def to_dem_pixels(xs_geo, ys_geo):
                if dem_ds.crs is not None and emb_ds.crs is not None and dem_ds.crs != emb_ds.crs:
                    xs_geo, ys_geo = transform(emb_ds.crs, dem_ds.crs, xs_geo, ys_geo)
                rows_f, cols_f = rowcol(dem_ds.transform, xs_geo, ys_geo, op=lambda v: v)
                return cols_f, rows_f

            # Vertical cell boundaries
            for c in range(emb_w + 1):
                x0, y0 = emb_ds.transform * (c, 0)
                x1, y1 = emb_ds.transform * (c, emb_h)
                cols_f, rows_f = to_dem_pixels([x0, x1], [y0, y1])
                dem_grid_lines.append((cols_f[0], rows_f[0], cols_f[1], rows_f[1]))

            # Horizontal cell boundaries
            for r in range(emb_h + 1):
                x0, y0 = emb_ds.transform * (0, r)
                x1, y1 = emb_ds.transform * (emb_w, r)
                cols_f, rows_f = to_dem_pixels([x0, x1], [y0, y1])
                dem_grid_lines.append((cols_f[0], rows_f[0], cols_f[1], rows_f[1]))
    except Exception as e:
        print(f"WARNING: Unable to compute embedding footprint rectangle: {e}")

    # plot only the first embedding dimension for visualization
    if emb.ndim == 3:
        emb0 = emb[0]
    elif emb.ndim == 4:
        # 4D: likely (batch, something, height, width, features) or similar
        # Take the first element of the first dimension
        emb0 = emb[0]
    else:
        emb0 = emb
    H, W = emb0.shape[-2], emb0.shape[-1]
    
    fig, axes = plt.subplots(1, 5, figsize=(30, 6))
    # DEM plot without overlays
    if dem is not None:
        dem_im = axes[0].imshow(np.clip(dem, 0, None), cmap="gray", origin="upper")
        axes[0].set_title("DEM")
        fig.colorbar(dem_im, ax=axes[0], label="DEM")
    # DEM plot with overlays only
    if dem is not None:
        dem_overlay_im = axes[1].imshow(np.clip(dem, 0, None), cmap="gray", origin="upper")
        axes[1].set_title("DEM + Boxes")
        fig.colorbar(dem_overlay_im, ax=axes[1], label="DEM")
        if dem_rect is not None:
            axes[1].add_patch(
                mpatches.Rectangle(
                    (dem_rect[0], dem_rect[1]),
                    dem_rect[2],
                    dem_rect[3],
                    fill=False,
                    edgecolor="red",
                    linewidth=2,
                )
            )
        if show_embedding_grid and dem_grid_lines:
            for x0, y0, x1, y1 in dem_grid_lines:
                axes[1].plot([x0, x1], [y0, y1], color="red", linewidth=0.6, alpha=0.45)
        if dem_patch_boxes:
            for x, y, w, h in dem_patch_boxes:
                axes[1].add_patch(
                    mpatches.Rectangle(
                        (x, y),
                        w,
                        h,
                        fill=False,
                        edgecolor="yellow",
                        linewidth=0.9,
                        alpha=0.6,
                    )
                )
    # Snow depth plot
    if sf is not None:
        sf_im = axes[2].imshow(np.clip(sf, 0, None), cmap="Blues", alpha=0.6, origin="upper")
        axes[2].set_title("Snow Depth")
        fig.colorbar(sf_im, ax=axes[2], label="Snow Depth")
    # RGB plot
    if rgb is not None:
        if np.ndim(rgb) == 3:
            rgb = rgb.transpose(1, 2, 0)
        if rgb.shape[2] >= 3:
            rgb = rgb[:, :, :3]
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        axes[3].imshow(rgb, origin='upper')
        axes[3].set_title('RGB Orthomosaic')
    else:
        axes[3].text(0.5, 0.5, 'No RGB data', ha='center', transform=axes[3].transAxes)



    # Apply K-means clustering to find similar regions
    # Flatten embeddings properly based on their actual structure
    if emb.ndim >= 3:
        # Extract the relevant spatial dimensions and features
        # assuming format is [batch, time, bands, height, width] or similar
        if emb.ndim == 3:
            # Format: (bands, height, width) or (height, width, bands)
            features = emb.shape[0]
            h, w = emb.shape[1], emb.shape[2]
            # If it's (bands, H, W), transpose to (H, W, bands)
            emb_flat = emb.transpose(1, 2, 0).reshape(-1, features)
        elif emb.ndim == 4:
            # Format: (batch, ?, height, width) or similar
            # Get the last 3 dimensions which should be spatial and features
            features = emb.shape[-1]
            h, w = emb.shape[-2], emb.shape[-3]
            emb_flat = emb.reshape(-1, features)
        else:
            # Generic case: use the last two as spatial, everything else as features
            features = emb.shape[-1]
            h, w = emb.shape[-2], emb.shape[-3]
            emb_flat = emb.reshape(-1, features)
    else:
        # Already flat (H, W)
        h, w = emb.shape
        features = emb.shape[-1]
        emb_flat = emb
    
    labels = KMeans(n_clusters=3, random_state=0).fit_predict(emb_flat)
    labels = labels.reshape(h, w)

    # Plot clustering results in 3rd subplot
    axes[4].imshow(labels, cmap='tab10')
    axes[4].set_title('K-means Clustering (k=3)')
    # No colorbar for the clustering plot
   
    plt.tight_layout()

    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualise Galileo embedding alignment")
    # default to DATA_DIR for convenience, but allow override for testing
    parser.add_argument("root_dir", nargs='?', default=DATA_DIR, help="Directory containing the sample files (default: DATA_DIR)")
    parser.add_argument("-o", "--output", help="Output PNG path (optional)", default=OUTPUT_DIR)
    parser.add_argument(
        "--show-embedding-grid",
        action="store_true",
        help="Draw the dense red embedding cell grid on the DEM subplot",
    )
    parser.add_argument(
        "--unet-patch-size",
        type=int,
        default=UNET_PATCH_SIZE,
        help="Patch size used by the U-Net dataset overlay",
    )
    parser.add_argument(
        "--unet-patch-stride",
        type=int,
        default=UNET_PATCH_STRIDE,
        help="Stride used by the U-Net dataset overlay; values smaller than patch size create overlap",
    )
    args = parser.parse_args()
    plot_alignment(
        args.root_dir,
        args.output,
        show_embedding_grid=args.show_embedding_grid,
        unet_patch_size=args.unet_patch_size,
        unet_patch_stride=args.unet_patch_stride,
    )
