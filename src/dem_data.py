import os
import ee
import geemap

# -----------------------------
# 1) Your bbox
# -----------------------------
min_lat, min_lon = 43.95150, -71.72872
max_lat, max_lon = 43.96477, -71.71145

# -----------------------------
# 2) Init Earth Engine
# -----------------------------
ee.Authenticate()   # follow OAuth flow
ee.Initialize(project="galileo-478213")     # uses your authenticated user

region = ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat])

# -----------------------------
# 3) Helper: check if 1m tiles exist in region
# -----------------------------
def has_3dep_1m_data(region_geom: ee.Geometry) -> bool:
    col = ee.ImageCollection("USGS/3DEP/1m").filterBounds(region_geom)
    # If size > 0, at least one tile intersects the bbox
    return col.size().getInfo() > 0

# -----------------------------
# 4) Choose DEM source (1m if available, else 10m)
# -----------------------------
out_dir = "dem_download"
os.makedirs(out_dir, exist_ok=True)

if has_3dep_1m_data(region):
    print("Using USGS/3DEP/1m (tiled 1m DEM).")
    dem = ee.ImageCollection("USGS/3DEP/1m").mosaic().select("elevation")
    scale = 1
else:
    print("No 1m 3DEP tiles found in bbox. Falling back to USGS 3DEP 10m seamless.")
    dem = ee.ImageCollection("USGS/3DEP/10m").mosaic().select("elevation")
    scale = 10

# Clip to bbox
dem = dem.clip(region)

# -----------------------------
# 5) Terrain derivatives: slope/aspect
# -----------------------------
terrain = ee.Terrain.products(dem)
slope = terrain.select("slope").clip(region)
aspect = terrain.select("aspect").clip(region)

# Optional: aspect as sin/cos (useful for ML)
aspect_rad = aspect.multiply(3.141592653589793 / 180.0)
aspect_sin = aspect_rad.sin().rename("aspect_sin")
aspect_cos = aspect_rad.cos().rename("aspect_cos")

stack = dem.rename("elevation") \
    .addBands(slope.rename("slope")) \
    .addBands(aspect.rename("aspect")) \
    .addBands(aspect_sin) \
    .addBands(aspect_cos)

# -----------------------------
# 6) Export to GeoTIFF (local)
# -----------------------------
# Note: geemap handles the download via EE "getDownloadURL" under the hood.
# For a small bbox like yours, this should be fine.

out_tif = os.path.join(out_dir, f"dem_stack_{scale}m.tif")
geemap.ee_export_image(
    stack,
    filename=out_tif,
    scale=scale,
    region=region,
    crs="EPSG:32619",  # UTM zone for NH (meters!)
    file_per_band=False,
    # crs="EPSG:4326"          # keep it simple; you can change to UTM later if you prefer
)

print("Saved:", out_tif)
