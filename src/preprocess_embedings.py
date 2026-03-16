import os
import numpy as np
import rasterio
from rasterio.windows import from_bounds, Window
from pyproj import Transformer


# -----------------------------
# 1) Overlap (intersection) in embedding CRS
# -----------------------------
def bounds_to_crs(bounds, src_crs, dst_crs):
    """Transform raster bounds into another CRS -> (minx, miny, maxx, maxy)."""
    if src_crs == dst_crs:
        return (bounds.left, bounds.bottom, bounds.right, bounds.top)

    t = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    xs = [bounds.left, bounds.left, bounds.right, bounds.right]
    ys = [bounds.bottom, bounds.top, bounds.bottom, bounds.top]
    x2, y2 = t.transform(xs, ys)

    return (min(x2), min(y2), max(x2), max(y2))


def intersection_bounds_in_ref_crs(paths, ref_crs):
    """Intersection of all rasters' bounds, expressed in ref_crs."""
    inter = None
    for p in paths:
        with rasterio.open(p) as ds:
            b = bounds_to_crs(ds.bounds, ds.crs, ref_crs)
            if inter is None:
                inter = list(b)
            else:
                inter[0] = max(inter[0], b[0])  # minx
                inter[1] = max(inter[1], b[1])  # miny
                inter[2] = min(inter[2], b[2])  # maxx
                inter[3] = min(inter[3], b[3])  # maxy

    if inter is None or inter[0] >= inter[2] or inter[1] >= inter[3]:
        raise ValueError("No spatial overlap among rasters (intersection is empty).")

    return tuple(inter)


# -----------------------------
# 2) Crop each raster to overlap (no resampling)
# -----------------------------
def crop_raster_to_overlap(src_path, dst_path, overlap_bounds_ref, ref_crs):
    """
    Crop src raster to overlap bounds (given in ref_crs).
    Writes cropped raster in src's native CRS/grid.
    """
    with rasterio.open(src_path) as src:
        # Transform overlap bounds from ref CRS -> src CRS
        if src.crs != ref_crs:
            t = Transformer.from_crs(ref_crs, src.crs, always_xy=True)
            minx, miny, maxx, maxy = overlap_bounds_ref
            xs = [minx, minx, maxx, maxx]
            ys = [miny, maxy, miny, maxy]
            x2, y2 = t.transform(xs, ys)
            overlap_in_src = (min(x2), min(y2), max(x2), max(y2))
        else:
            overlap_in_src = overlap_bounds_ref

        # Window in pixel coordinates
        win = from_bounds(*overlap_in_src, transform=src.transform)
        win = win.round_offsets().round_lengths()

        # Clip window to raster extent
        full = Window(0, 0, src.width, src.height)
        win = win.intersection(full)

        if win.width <= 0 or win.height <= 0:
            raise ValueError(f"No overlap after windowing for {src_path}")

        out_profile = src.profile.copy()
        out_profile.update(
            height=int(win.height),
            width=int(win.width),
            transform=rasterio.windows.transform(win, src.transform),
        )

        data = src.read(window=win)

        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        with rasterio.open(dst_path, "w", **out_profile) as dst:
            dst.write(data)

    return dst_path


# -----------------------------
# 3) Collect ALL fine values per embedding pixel (pixel-center inclusion)
# -----------------------------
def fine_values_per_coarse_pixel(embeding_tif, fine_tif, band=1, include_nodata=False):
    """
    For each pixel in embeding_tif, collect ALL values from fine_tif
    whose pixel centers fall inside that embedding pixel.

    Returns:
      buckets_2d: object array (Hc, Wc), each entry is a 1D np.array (ragged)
    """
    with rasterio.open(embeding_tif) as coarse, rasterio.open(fine_tif) as fine:
        Hc, Wc = coarse.height, coarse.width
        n_coarse = Hc * Wc
        buckets = [[] for _ in range(n_coarse)]

        transformer = Transformer.from_crs(fine.crs, coarse.crs, always_xy=True)
        fine_nodata = fine.nodata

        # Pre-extract affine pieces for speed (fine transform)
        a, b, c, d, e, f = fine.transform.a, fine.transform.b, fine.transform.c, fine.transform.d, fine.transform.e, fine.transform.f

        # Iterate over fine raster in blocks/windows (memory-safe)
        for (_bidx, window) in fine.block_windows(band):
            data = fine.read(band, window=window)

            # valid mask
            if not include_nodata and fine_nodata is not None:
                valid_mask = data != fine_nodata
            else:
                if np.issubdtype(data.dtype, np.floating):
                    valid_mask = np.isfinite(data)
                else:
                    valid_mask = np.ones_like(data, dtype=bool)

            if not np.any(valid_mask):
                continue

            rr, cc = np.indices(data.shape)
            rr = rr + window.row_off
            cc = cc + window.col_off

            rr = rr[valid_mask]
            cc = cc[valid_mask]
            vals = data[valid_mask].astype(np.float64, copy=False)

            # Fine pixel centers -> fine CRS coords
            x_f = a * (cc + 0.5) + b * (rr + 0.5) + c
            y_f = d * (cc + 0.5) + e * (rr + 0.5) + f

            # Transform into coarse CRS
            x_c, y_c = transformer.transform(x_f, y_f)

            # Map to coarse row/col
            inv = ~coarse.transform
            col_c, row_c = inv * (x_c, y_c)
            row_c = np.floor(row_c).astype(np.int64)
            col_c = np.floor(col_c).astype(np.int64)

            inside = (row_c >= 0) & (row_c < Hc) & (col_c >= 0) & (col_c < Wc)
            if not np.any(inside):
                continue

            row_c = row_c[inside]
            col_c = col_c[inside]
            vals = vals[inside]

            coarse_flat = row_c * Wc + col_c

            # Append (still per-pixel, but in blocks so it’s manageable)
            for idx, v in zip(coarse_flat, vals):
                buckets[idx].append(v)

        # Convert to 2D object array of numpy arrays
        out = np.empty((Hc, Wc), dtype=object)
        for r in range(Hc):
            base = r * Wc
            for c in range(Wc):
                out[r, c] = np.asarray(buckets[base + c], dtype=np.float64)

        return out


# -----------------------------
# MASTER PIPELINE
# -----------------------------
def preprocess_and_extract_all(
    embeding_tif,
    other_tifs,
    out_dir,
    fine_band=1,
    include_nodata=False,
):
    """
    1) Find overlap across all rasters (in embedding CRS)
    2) Clip all rasters to overlap (no resampling)
    3) For each other_tif, collect ALL fine values per embedding pixel

    Returns:
      clipped_embedding_path
      clipped_other_paths
      results: dict[path -> object array (Hc,Wc) of 1D arrays]
    """
    os.makedirs(out_dir, exist_ok=True)
    all_paths = [embeding_tif] + list(other_tifs)

    with rasterio.open(embeding_tif) as ref:
        ref_crs = ref.crs
        overlap_bounds_ref = intersection_bounds_in_ref_crs(all_paths, ref_crs)

    # Clip embedding
    emb_base = os.path.basename(embeding_tif).replace(".tiff", ".tif")
    clipped_embedding = os.path.join(out_dir, f"clipped_{emb_base}")
    crop_raster_to_overlap(embeding_tif, clipped_embedding, overlap_bounds_ref, ref_crs)

    # Clip others
    clipped_others = []
    for p in other_tifs:
        base = os.path.basename(p).replace(".tiff", ".tif")
        out_p = os.path.join(out_dir, f"clipped_{base}")
        crop_raster_to_overlap(p, out_p, overlap_bounds_ref, ref_crs)
        clipped_others.append(out_p)

    # Extract all fine values within each embedding pixel
    results = {}
    for p in clipped_others:
        results[p] = fine_values_per_coarse_pixel(
            clipped_embedding, p, band=fine_band, include_nodata=include_nodata
        )

    return clipped_embedding, clipped_others, results


# -----------------------------
# DEM -> Embedding (reverse direction)
# -----------------------------
def embeddings_per_dem_pixel(dem_tif, embeding_tif, embedding_band=1, include_nodata=False):
    """
    For each DEM pixel, collect embedding values whose embedding-pixel centers
    fall inside that DEM pixel.
    """
    return fine_values_per_coarse_pixel(
        embeding_tif=dem_tif,
        fine_tif=embeding_tif,
        band=embedding_band,
        include_nodata=include_nodata,
    )


def preprocess_and_extract_dem2emb(
    embeding_tif,
    dem_tifs,
    out_dir,
    embedding_band=1,
    include_nodata=False,
):
    """
    Reverse pipeline:
    1) Find overlap across embedding + DEM rasters (in DEM reference CRS)
    2) Clip all rasters to overlap (no resampling)
    3) For each DEM raster, collect embedding values per DEM pixel

    Returns:
      clipped_embedding_path
      clipped_dem_paths
      results: dict[path -> object array (H_dem, W_dem) of 1D arrays]
    """
    os.makedirs(out_dir, exist_ok=True)
    if isinstance(dem_tifs, (str, os.PathLike)):
        dem_tifs = [str(dem_tifs)]
    else:
        dem_tifs = list(dem_tifs)

    if len(dem_tifs) == 0:
        raise ValueError("dem_tifs is empty.")

    all_paths = [embeding_tif] + dem_tifs

    # Use DEM CRS as overlap reference (reverse direction is DEM-centric).
    with rasterio.open(dem_tifs[0]) as dem_ref:
        ref_crs = dem_ref.crs
        overlap_bounds_ref = intersection_bounds_in_ref_crs(all_paths, ref_crs)

    # Clip embedding
    emb_base = os.path.basename(embeding_tif).replace(".tiff", ".tif")
    clipped_embedding = os.path.join(out_dir, f"clipped_{emb_base}")
    crop_raster_to_overlap(embeding_tif, clipped_embedding, overlap_bounds_ref, ref_crs)

    # Clip DEM rasters
    clipped_dems = []
    for p in dem_tifs:
        base = os.path.basename(p).replace(".tiff", ".tif")
        out_p = os.path.join(out_dir, f"clipped_{base}")
        crop_raster_to_overlap(p, out_p, overlap_bounds_ref, ref_crs)
        clipped_dems.append(out_p)

    # Extract embedding values within each DEM pixel
    results = {}
    for dem_path in clipped_dems:
        results[dem_path] = embeddings_per_dem_pixel(
            dem_tif=dem_path,
            embeding_tif=clipped_embedding,
            embedding_band=embedding_band,
            include_nodata=include_nodata,
        )

    return clipped_embedding, clipped_dems, results


# -----------------------------
# EXAMPLE USAGE
# -----------------------------
if __name__ == "__main__":
    root = "/home/soheil/seagate2tb/snow/data"
    embeding_tif = f"{root}/embeddings/embeddings.tif"
    dem_tifs = [
        f"{root}/UAV_DEM/HBEF_WS3_2025-04-25_50cmGrid_baseline_m.tiff",  # dem
    ]
    out_dir = f"{root}/processed"

    clipped_embedding, clipped_dems, results = preprocess_and_extract_dem2emb(
        embeding_tif=embeding_tif,
        dem_tifs=dem_tifs,
        out_dir=out_dir,
        embedding_band=1,     # embedding band index to query
        include_nodata=False, # usually False
    )

    # Example: get all embedding values inside DEM pixel (r,c)
    r, c = 10, 20
    first_dem = clipped_dems[0]
    vals = results[first_dem][r, c]
    print("n values:", len(vals))
    print("first 10:", vals[:10])
