
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge
from rasterio.warp import (
    calculate_default_transform,
    reproject,
    Resampling,
)
from rasterio.mask import mask
from rasterio.transform import xy
from shapely.geometry import box, mapping


# --------------------------------------------------
# PATHS
# --------------------------------------------------

DEM_DIR = Path("data/raw/DEM")
OUTPUT_DIR = Path("data/processed")
TEMP_DIR = OUTPUT_DIR / "dem_intermediate"

MOSAIC_PATH = TEMP_DIR / "dem_mosaic_source.tif"
PROJECTED_PATH = TEMP_DIR / "dem_utm43n.tif"

OUTPUT_CSV = OUTPUT_DIR / "dem_features.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# STUDY AREA
# --------------------------------------------------

MIN_LAT = 12.75
MAX_LAT = 13.55
MIN_LON = 77.05
MAX_LON = 78.05

STUDY_AREA = box(
    MIN_LON,
    MIN_LAT,
    MAX_LON,
    MAX_LAT
)

TARGET_CRS = "EPSG:32643"


# --------------------------------------------------
# STEP 1: FIND DEM FILES
# --------------------------------------------------

dem_files = sorted(DEM_DIR.glob("*.tif"))

if not dem_files:
    raise FileNotFoundError(
        f"No DEM TIFF files found in {DEM_DIR}"
    )

print("\nDEM FILES")

for file in dem_files:
    print(file)


# --------------------------------------------------
# STEP 2: CREATE MOSAIC
# --------------------------------------------------

print("\nCREATING DEM MOSAIC")

sources = []

try:
    for file in dem_files:
        src = rasterio.open(file)
        sources.append(src)

    mosaic, mosaic_transform = merge(
        sources,
        nodata=-32768,
        dtype="float32"
    )

    profile = sources[0].profile.copy()
    profile.update(
        driver="GTiff",
        height=mosaic.shape[1],
        width=mosaic.shape[2],
        transform=mosaic_transform,
        count=1,
        dtype="float32",
        nodata=-32768,
        compress="lzw"
    )

    with rasterio.open(MOSAIC_PATH, "w", **profile) as dst:
        dst.write(mosaic[0], 1)

finally:
    for src in sources:
        src.close()

print(f"Mosaic saved: {MOSAIC_PATH}")


# --------------------------------------------------
# STEP 3: REPROJECT TO METRIC CRS
# --------------------------------------------------

print("\nREPROJECTING DEM")

with rasterio.open(MOSAIC_PATH) as src:

    transform, width, height = calculate_default_transform(
        src.crs,
        TARGET_CRS,
        src.width,
        src.height,
        *src.bounds
    )

    profile = src.profile.copy()

    profile.update(
        crs=TARGET_CRS,
        transform=transform,
        width=width,
        height=height,
        dtype="float32",
        nodata=-32768,
        compress="lzw"
    )

    with rasterio.open(PROJECTED_PATH, "w", **profile) as dst:

        reproject(
            source=rasterio.band(src, 1),
            destination=rasterio.band(dst, 1),
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=transform,
            dst_crs=TARGET_CRS,
            dst_nodata=-32768,
            resampling=Resampling.bilinear
        )

print(f"Projected DEM saved: {PROJECTED_PATH}")


# --------------------------------------------------
# STEP 4: CLIP TO STUDY AREA
# --------------------------------------------------

print("\nCLIPPING STUDY AREA")

with rasterio.open(PROJECTED_PATH) as src:

    study_geom = rasterio.warp.transform_geom(
        "EPSG:4326",
        src.crs,
        mapping(STUDY_AREA)
    )

    clipped, clipped_transform = mask(
        src,
        [study_geom],
        crop=True,
        filled=False
    )

    elevation_masked = clipped[0]

    elevation = np.asarray(
        elevation_masked.data,
        dtype=np.float64
    )

    valid = (
        ~np.ma.getmaskarray(elevation_masked)
        & np.isfinite(elevation)
        & (elevation != src.nodata)
    )

    # Replace invalid cells temporarily to avoid
    # propagating NoData into the gradient calculation.
    elevation_safe = np.where(valid, elevation, np.nan)

    cell_x = abs(src.transform.a)
    cell_y = abs(src.transform.e)

    print("Clipped raster shape:", elevation.shape)
    print("Valid elevation pixels:", int(valid.sum()))


# --------------------------------------------------
# STEP 5: CALCULATE SLOPE
# --------------------------------------------------

print("\nCALCULATING SLOPE")

# Fill invalid cells temporarily using nearest valid
# values, so gradients near NoData boundaries can be
# calculated without treating NoData as elevation.
from scipy.ndimage import distance_transform_edt

if not valid.any():
    raise RuntimeError("No valid DEM pixels inside the study area.")

invalid = ~valid

if invalid.any():
    nearest_indices = distance_transform_edt(
        invalid,
        return_distances=False,
        return_indices=True
    )

    elevation_filled = elevation_safe.copy()
    elevation_filled[invalid] = elevation[
        tuple(nearest_indices[:, invalid])
    ]
else:
    elevation_filled = elevation.copy()

gradient_y, gradient_x = np.gradient(
    elevation_filled,
    cell_y,
    cell_x
)

slope = np.degrees(
    np.arctan(
        np.sqrt(gradient_x ** 2 + gradient_y ** 2)
    )
)

# Do not export values calculated outside valid DEM cells.
slope[~valid] = np.nan


# --------------------------------------------------
# STEP 6: GET LATITUDE AND LONGITUDE
# --------------------------------------------------

print("\nGENERATING COORDINATES")

rows, cols = np.indices(elevation.shape)

xs, ys = xy(
    clipped_transform,
    rows,
    cols,
    offset="center"
)

xs = np.asarray(xs)
ys = np.asarray(ys)

with rasterio.open(PROJECTED_PATH) as src:
    from rasterio.warp import transform as transform_coordinates

    lon, lat = transform_coordinates(
        src.crs,
        "EPSG:4326",
        xs.ravel().tolist(),
        ys.ravel().tolist()
    )

lon = np.asarray(lon).reshape(elevation.shape)
lat = np.asarray(lat).reshape(elevation.shape)


# --------------------------------------------------
# STEP 7: BUILD CSV
# --------------------------------------------------

print("\nBUILDING CSV")

# Exclude invalid pixels and pixels outside the
# requested geographic bounding box.
valid &= (
    (lat >= MIN_LAT)
    & (lat <= MAX_LAT)
    & (lon >= MIN_LON)
    & (lon <= MAX_LON)
)

df = pd.DataFrame({
    "latitude": lat[valid],
    "longitude": lon[valid],
    "elevation_m": elevation[valid],
    "slope_degrees": slope[valid]
})

df = df.sort_values(
    ["latitude", "longitude"]
).reset_index(drop=True)


# --------------------------------------------------
# STEP 8: SAVE
# --------------------------------------------------

df.to_csv(OUTPUT_CSV, index=False)

print("\n" + "=" * 60)
print("DEM FEATURE EXTRACTION COMPLETED")
print("=" * 60)

print("Output:", OUTPUT_CSV)
print("Total records:", len(df))
print("Columns:", list(df.columns))

print("\nSUMMARY")
print(df.describe())

print("\nMissing values:")
print(df.isna().sum())

print("\nCSV saved successfully.")
