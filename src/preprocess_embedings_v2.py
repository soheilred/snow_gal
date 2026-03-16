import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window, bounds as window_bounds, transform as window_transform
from shapely.geometry import box
from pyproj import Transformer
import geopandas as gpd


def reproject_bounds(bounds, src_crs, dst_crs):
    if src_crs == dst_crs:
        return bounds

    left, bottom, right, top = bounds
    xs = [left, left, right, right]
    ys = [bottom, top, bottom, top]

    transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    x2, y2 = transformer.transform(xs, ys)

    return (min(x2), min(y2), max(x2), max(y2))


def coarse_search_window(ds, bounds):
    win = ds.window(*bounds).round_offsets().round_lengths()

    row0 = max(0, int(win.row_off) - 1)
    col0 = max(0, int(win.col_off) - 1)
    row1 = min(ds.height, int(win.row_off + win.height) + 1)
    col1 = min(ds.width, int(win.col_off + win.width) + 1)

    return row0, row1, col0, col1


def save_window_as_tif(src_tif, out_tif, row, col, size=240, band=None):
    with rasterio.open(src_tif) as src:
        win = Window(col, row, size, size)
        data = src.read(window=win) if band is None else src.read(band, window=win)

        profile = src.profile.copy()
        if band is not None:
            data = np.expand_dims(data, axis=0)

        profile.update(
            height=int(win.height),
            width=int(win.width),
            transform=window_transform(win, src.transform),
            count=data.shape[0]
        )

        os.makedirs(os.path.dirname(out_tif), exist_ok=True)
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(data)


def save_chunk_footprint(fine_tif, row, col, out_vector, size=240):
    with rasterio.open(fine_tif) as fine:
        win = Window(col, row, size, size)
        b = window_bounds(win, fine.transform)
        geom = box(*b)

        gdf = gpd.GeoDataFrame(
            [{"row": row, "col": col, "geometry": geom}],
            crs=fine.crs
        )
        os.makedirs(os.path.dirname(out_vector), exist_ok=True)
        gdf.to_file(out_vector, driver="GPKG")


def save_selected_coarse_pixels(coarse_tif, selected_pixels, out_vector):
    rows = []
    with rasterio.open(coarse_tif) as coarse:
        for r, c in selected_pixels:
            b = window_bounds(Window(c, r, 1, 1), coarse.transform)
            rows.append({
                "row": r,
                "col": c,
                "geometry": box(*b)
            })

        gdf = gpd.GeoDataFrame(rows, crs=coarse.crs)
        os.makedirs(os.path.dirname(out_vector), exist_ok=True)
        gdf.to_file(out_vector, driver="GPKG")


def save_selected_pixels_csv(selected_pixels, out_csv):
    df = pd.DataFrame(selected_pixels, columns=["row", "col"])
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)


def save_coarse_crop(coarse_tif, selected_pixels, out_tif):
    if not selected_pixels:
        return

    rows = [r for r, c in selected_pixels]
    cols = [c for r, c in selected_pixels]

    row_min, row_max = min(rows), max(rows)
    col_min, col_max = min(cols), max(cols)

    height = row_max - row_min + 1
    width = col_max - col_min + 1

    with rasterio.open(coarse_tif) as src:
        win = Window(col_min, row_min, width, height)
        data = src.read(window=win)

        profile = src.profile.copy()
        profile.update(
            height=int(win.height),
            width=int(win.width),
            transform=window_transform(win, src.transform)
        )

        os.makedirs(os.path.dirname(out_tif), exist_ok=True)
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(data)


def find_overlapping_pixels(fine_tif, coarse_tif, fine_row, fine_col, size=240):
    with rasterio.open(fine_tif) as fine, rasterio.open(coarse_tif) as coarse:
        fine_window = Window(fine_col, fine_row, size, size)
        fine_bounds = window_bounds(fine_window, fine.transform)

        fine_bounds = reproject_bounds(fine_bounds, fine.crs, coarse.crs)
        fine_poly = box(*fine_bounds)

        r0, r1, c0, c1 = coarse_search_window(coarse, fine_bounds)

        selected = []
        for r in range(r0, r1):
            for c in range(c0, c1):
                px_bounds = window_bounds(Window(c, r, 1, 1), coarse.transform)
                px_poly = box(*px_bounds)

                overlap = px_poly.intersection(fine_poly).area
                if overlap > 0.5 * px_poly.area:
                    selected.append((r, c))

        return selected


def sliding_windows(tif_path, size=240, step=240, drop_incomplete=True):
    with rasterio.open(tif_path) as ds:
        height, width = ds.height, ds.width

    for row in range(0, height, step):
        for col in range(0, width, step):
            if drop_incomplete and (row + size > height or col + size > width):
                continue
            yield row, col


def match_dem_windows_to_coarse(
    DEM_tiff,
    coarse_tif,
    size=240,
    step=240,
    debug_dir=None,
    debug_n=3
):
    results = []
    debug_count = 0

    for i, (row, col) in enumerate(sliding_windows(DEM_tiff, size=size, step=step, drop_incomplete=True)):
        selected_pixels = find_overlapping_pixels(
            fine_tif=DEM_tiff,
            coarse_tif=coarse_tif,
            fine_row=row,
            fine_col=col,
            size=size
        )

        result = {
            "fine_row": row,
            "fine_col": col,
            "selected_pixels": selected_pixels
        }
        results.append(result)

        # save a few intermediate products for debugging
        if debug_dir is not None and debug_count < debug_n:
            tag = f"chunk_r{row}_c{col}"

            save_window_as_tif(
                DEM_tiff,
                os.path.join(debug_dir, f"{tag}_dem.tif"),
                row=row,
                col=col,
                size=size
            )

            save_chunk_footprint(
                DEM_tiff,
                row=row,
                col=col,
                out_vector=os.path.join(debug_dir, f"{tag}_footprint.gpkg"),
                size=size
            )

            save_selected_pixels_csv(
                selected_pixels,
                os.path.join(debug_dir, f"{tag}_selected_pixels.csv")
            )

            save_selected_coarse_pixels(
                coarse_tif,
                selected_pixels,
                os.path.join(debug_dir, f"{tag}_selected_pixels.gpkg")
            )

            save_coarse_crop(
                coarse_tif,
                selected_pixels,
                os.path.join(debug_dir, f"{tag}_coarse_crop.tif")
            )

            debug_count += 1

    return results

# use Path library to construct paths more robustly
from pathlib import Path

root_dir=Path("/home/soheil/seagate2tb/snow/data/")
results = match_dem_windows_to_coarse(
    DEM_tiff=root_dir / "UAV_DEM" / "HBEF_WS3_2025-04-25_50cmGrid_baseline_m.tiff",
    coarse_tif=root_dir / "embeddings" / "embeddings.tif",
    size=240,
    step=240,
    debug_dir=root_dir / "processed",
    debug_n=20
)