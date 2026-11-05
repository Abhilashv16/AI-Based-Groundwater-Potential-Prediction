
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import rasterio

from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.windows import from_bounds, Window, intersection
from rasterio.warp import transform_bounds, transform
from rasterio.transform import xy


# ============================================================
# 1. CONFIGURATION
# ============================================================

SATELLITE_DIR = Path("data/raw/satellite")

OUTPUT_DIR = Path("data/processed")
OUTPUT_CSV = OUTPUT_DIR / "satellite_features.csv"

# Study area bounding box
MIN_LAT = 12.75
MAX_LAT = 13.55

MIN_LON = 77.05
MAX_LON = 78.05

# Memory management
BLOCK_SIZE = 512

# Satellite bands
BAND_NAMES = [
    "BAND2",
    "BAND3",
    "BAND4",
    "BAND5"
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. READ ACQUISITION METADATA
# ============================================================

def read_metadata(folder):

    metadata_file = folder / "BAND_META.txt"

    if not metadata_file.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_file}"
        )

    metadata = {}

    with open(
        metadata_file,
        "r",
        encoding="utf-8",
        errors="replace"
    ) as file:

        for line in file:

            if "=" in line:

                key, value = line.split("=", 1)
                metadata[key.strip()] = value.strip()

    required_fields = [
        "DateOfPass",
        "ProductID",
        "SatID",
        "Sensor",
        "ScaleFactor",
        "ValidRange"
    ]

    for field in required_fields:

        if field not in metadata:
            raise ValueError(
                f"{field} missing in {metadata_file}"
            )

    acquisition_date = datetime.strptime(
        metadata["DateOfPass"],
        "%d-%b-%Y"
    ).strftime("%Y-%m-%d")

    valid_range = metadata["ValidRange"].split("-")

    if len(valid_range) != 2:
        raise ValueError(
            f"Invalid ValidRange in {metadata_file}: "
            f"{metadata['ValidRange']}"
        )

    scale_factor = float(metadata["ScaleFactor"])
    valid_min = float(valid_range[0])
    valid_max = float(valid_range[1])

    return (
        metadata,
        acquisition_date,
        scale_factor,
        valid_min,
        valid_max
    )


# ============================================================
# 3. FIND SATELLITE ACQUISITIONS
# ============================================================

def find_acquisitions():

    acquisitions = {}

    for file in SATELLITE_DIR.rglob("*.tif"):

        band_name = file.stem.upper()

        if band_name not in BAND_NAMES:
            continue

        folder = file.parent

        if folder not in acquisitions:
            acquisitions[folder] = {}

        if band_name in acquisitions[folder]:
            raise ValueError(
                f"Duplicate {band_name} in {folder}"
            )

        acquisitions[folder][band_name] = file

    return acquisitions


# ============================================================
# 4. PROCESS ONE ACQUISITION
# ============================================================

def process_acquisition(
    folder,
    bands,
    acquisition_number,
    header_written
):

    global_total = 0

    print("\n" + "=" * 65)
    print(f"PROCESSING ACQUISITION {acquisition_number}")
    print("=" * 65)

    # --------------------------------------------------------
    # READ METADATA
    # --------------------------------------------------------

    (
        metadata,
        acquisition_date,
        scale_factor,
        valid_min,
        valid_max
    ) = read_metadata(folder)

    print("Folder:", folder)
    print("Acquisition date:", acquisition_date)
    print("Product ID:", metadata["ProductID"])
    print("Satellite:", metadata["SatID"])
    print("Sensor:", metadata["Sensor"])
    print("Scale factor:", scale_factor)
    print("Valid range:", valid_min, "-", valid_max)

    # --------------------------------------------------------
    # CHECK REQUIRED BANDS
    # --------------------------------------------------------

    missing_bands = set(BAND_NAMES) - set(bands)

    if missing_bands:

        print(
            "Skipping acquisition. Missing bands:",
            sorted(missing_bands)
        )

        return header_written, global_total

    # --------------------------------------------------------
    # OPEN REFERENCE BAND
    # --------------------------------------------------------

    band_datasets = {}
    band_vrts = {}
    reference = None

    try:

        reference = rasterio.open(bands["BAND2"])

        if reference.crs is None:
            raise ValueError(
                f"Reference band has no CRS: {bands['BAND2']}"
            )

        print("\nREFERENCE BAND INFORMATION")
        print("CRS:", reference.crs)
        print(
            "Dimensions:",
            reference.width,
            "x",
            reference.height
        )
        print("Resolution:", reference.res)
        print("Bounds:", reference.bounds)
        print("NoData:", reference.nodata)

        # ----------------------------------------------------
        # CONVERT STUDY AREA TO IMAGE CRS
        # ----------------------------------------------------

        projected_bounds = transform_bounds(
            "EPSG:4326",
            reference.crs,
            MIN_LON,
            MIN_LAT,
            MAX_LON,
            MAX_LAT,
            densify_pts=21
        )

        requested_window = from_bounds(
            *projected_bounds,
            transform=reference.transform
        )

        full_window = Window(
            0,
            0,
            reference.width,
            reference.height
        )

        try:

            extraction_window = intersection(
                requested_window,
                full_window
            )

        except Exception:

            print(
                "No overlap between this acquisition "
                "and the study area."
            )

            return header_written, global_total

        extraction_window = (
            extraction_window
            .round_offsets()
            .round_lengths()
        )

        # Clamp window to raster dimensions
        col_start = max(
            0,
            int(extraction_window.col_off)
        )

        row_start = max(
            0,
            int(extraction_window.row_off)
        )

        col_end = min(
            reference.width,
            col_start + int(extraction_window.width)
        )

        row_end = min(
            reference.height,
            row_start + int(extraction_window.height)
        )

        if col_end <= col_start or row_end <= row_start:

            print("No pixels available. Skipping.")

            return header_written, global_total

        print("\nEXTRACTION WINDOW")
        print("Width:", col_end - col_start)
        print("Height:", row_end - row_start)

        # ----------------------------------------------------
        # OPEN AND ALIGN ALL BANDS
        # ----------------------------------------------------

        for band_name in BAND_NAMES:

            dataset = rasterio.open(bands[band_name])

            band_datasets[band_name] = dataset

            if dataset.crs is None:
                raise ValueError(
                    f"Missing CRS in {bands[band_name]}"
                )

            vrt_options = {
                "crs": reference.crs,
                "transform": reference.transform,
                "width": reference.width,
                "height": reference.height,
                "resampling": Resampling.bilinear
            }

            # Only pass NoData arguments when defined.
            if dataset.nodata is not None:
                vrt_options["src_nodata"] = dataset.nodata
                vrt_options["nodata"] = dataset.nodata

            vrt = WarpedVRT(
                dataset,
                **vrt_options
            )

            band_vrts[band_name] = vrt

        # ----------------------------------------------------
        # PROCESS RASTER IN BLOCKS
        # ----------------------------------------------------

        acquisition_records = 0

        for row in range(
            row_start,
            row_end,
            BLOCK_SIZE
        ):

            height = min(
                BLOCK_SIZE,
                row_end - row
            )

            for col in range(
                col_start,
                col_end,
                BLOCK_SIZE
            ):

                width = min(
                    BLOCK_SIZE,
                    col_end - col
                )

                window = Window(
                    col,
                    row,
                    width,
                    height
                )

                # --------------------------------------------
                # READ FOUR BANDS
                # --------------------------------------------

                band_arrays = {}

                for band_name in BAND_NAMES:

                    data = band_vrts[band_name].read(
                        1,
                        window=window,
                        masked=True
                    )

                    band_arrays[band_name] = data

                # --------------------------------------------
                # IDENTIFY VALID PIXELS
                # --------------------------------------------

                valid = np.ones(
                    (height, width),
                    dtype=bool
                )

                for band_name in BAND_NAMES:

                    data = band_arrays[band_name]

                    raw_values = data.data

                    valid &= ~np.ma.getmaskarray(data)

                    valid &= np.isfinite(raw_values)

                    valid &= raw_values >= valid_min

                    valid &= raw_values <= valid_max

                if not valid.any():
                    continue

                # --------------------------------------------
                # GENERATE PIXEL COORDINATES
                # --------------------------------------------

                rows, cols = np.indices(
                    (height, width)
                )

                rows += row
                cols += col

                xs, ys = xy(
                    reference.transform,
                    rows,
                    cols,
                    offset="center"
                )

                # IMPORTANT:
                # Rasterio may return flattened coordinate
                # arrays. Reshape them to match the 2D mask.

                xs = np.asarray(xs).reshape(height, width)
                ys = np.asarray(ys).reshape(height, width)

                # Extract coordinates of valid pixels.
                valid_x = xs[valid]
                valid_y = ys[valid]

                # --------------------------------------------
                # CONVERT TO LATITUDE AND LONGITUDE
                # --------------------------------------------

                lon, lat = transform(
                    reference.crs,
                    "EPSG:4326",
                    valid_x.tolist(),
                    valid_y.tolist()
                )

                lon = np.asarray(lon)
                lat = np.asarray(lat)

                # --------------------------------------------
                # APPLY STUDY AREA BOUNDARY
                # --------------------------------------------

                geographic_valid = (
                    (lat >= MIN_LAT)
                    & (lat <= MAX_LAT)
                    & (lon >= MIN_LON)
                    & (lon <= MAX_LON)
                )

                if not geographic_valid.any():
                    continue

                # --------------------------------------------
                # BUILD DATAFRAME
                # --------------------------------------------

                record_count = int(
                    geographic_valid.sum()
                )

                data_dict = {

                    "acquisition_date": [
                        acquisition_date
                    ] * record_count,

                    "product_id": [
                        metadata["ProductID"]
                    ] * record_count,

                    "satellite": [
                        metadata["SatID"]
                    ] * record_count,

                    "sensor": [
                        metadata["Sensor"]
                    ] * record_count,

                    "coverage_status": [
                        "PARTIAL_STUDY_AREA_COVERAGE"
                    ] * record_count,

                    "latitude": lat[geographic_valid],

                    "longitude": lon[geographic_valid]
                }

                # --------------------------------------------
                # EXTRACT AND SCALE BAND VALUES
                # --------------------------------------------

                for band_name in BAND_NAMES:

                    # This produces a 1D array in exactly
                    # the same order as valid_x and valid_y.

                    raw_values = (
                        band_arrays[band_name].data[valid]
                    )

                    scaled_values = (
                        raw_values * scale_factor
                    )

                    data_dict[
                        band_name.lower()
                    ] = scaled_values[geographic_valid]

                df = pd.DataFrame(data_dict)

                # --------------------------------------------
                # SAVE INCREMENTALLY
                # --------------------------------------------

                df.to_csv(
                    OUTPUT_CSV,
                    mode="a",
                    index=False,
                    header=not header_written
                )

                header_written = True

                records = len(df)

                acquisition_records += records
                global_total += records

            processed_rows = min(
                row + BLOCK_SIZE,
                row_end
            ) - row_start

            print(
                f"\rProcessed rows: "
                f"{processed_rows}/{row_end - row_start}",
                end="",
                flush=True
            )

        print(
            f"\nRecords extracted: "
            f"{acquisition_records:,}"
        )

    finally:

        for vrt in band_vrts.values():
            vrt.close()

        for dataset in band_datasets.values():
            dataset.close()

        if reference is not None:
            reference.close()

    return header_written, global_total


# ============================================================
# 5. MAIN FUNCTION
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("IRS-R2 SATELLITE DATA EXTRACTION")
    print("=" * 65)

    if not SATELLITE_DIR.exists():

        raise FileNotFoundError(
            f"Satellite directory not found: {SATELLITE_DIR}"
        )

    acquisitions = find_acquisitions()

    if not acquisitions:

        raise FileNotFoundError(
            "No satellite TIFF files found."
        )

    print(
        f"\nAcquisitions detected: {len(acquisitions)}"
    )

    # Start a new CSV.
    if OUTPUT_CSV.exists():
        OUTPUT_CSV.unlink()

    header_written = False
    total_records = 0

    # --------------------------------------------------------
    # PROCESS ALL ACQUISITIONS
    # --------------------------------------------------------

    for acquisition_number, (folder, bands) in enumerate(
        sorted(acquisitions.items()),
        start=1
    ):

        header_written, records = process_acquisition(
            folder,
            bands,
            acquisition_number,
            header_written
        )

        total_records += records

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("SATELLITE EXTRACTION SUMMARY")
    print("=" * 65)

    if not OUTPUT_CSV.exists():

        raise RuntimeError(
            "Satellite CSV was not generated."
        )

    if total_records == 0:

        raise RuntimeError(
            "No valid satellite pixels were found "
            "inside the study area."
        )

    print("Output file:", OUTPUT_CSV)

    print(
        "Total records:",
        f"{total_records:,}"
    )

    print(
        "File size (MB):",
        round(
            OUTPUT_CSV.stat().st_size / (1024 * 1024),
            2
        )
    )

    # --------------------------------------------------------
    # VALIDATE CSV IN CHUNKS
    # --------------------------------------------------------

    print("\nVALIDATING CSV")

    date_counts = {}

    min_lat = float("inf")
    max_lat = float("-inf")

    min_lon = float("inf")
    max_lon = float("-inf")

    missing_values = {}

    for chunk in pd.read_csv(
        OUTPUT_CSV,
        chunksize=100000
    ):

        counts = chunk["acquisition_date"].value_counts()

        for date, count in counts.items():

            date_counts[date] = (
                date_counts.get(date, 0) + int(count)
            )

        min_lat = min(
            min_lat,
            chunk["latitude"].min()
        )

        max_lat = max(
            max_lat,
            chunk["latitude"].max()
        )

        min_lon = min(
            min_lon,
            chunk["longitude"].min()
        )

        max_lon = max(
            max_lon,
            chunk["longitude"].max()
        )

        for column in chunk.columns:

            missing_values[column] = (
                missing_values.get(column, 0)
                + int(chunk[column].isna().sum())
            )

    print("\nRECORDS BY ACQUISITION")

    for date, count in sorted(date_counts.items()):
        print(f"{date}: {count:,}")

    print("\nGEOGRAPHIC COVERAGE")

    print("Latitude:", min_lat, "to", max_lat)
    print("Longitude:", min_lon, "to", max_lon)

    print("\nMISSING VALUES")

    for column, count in missing_values.items():
        print(f"{column}: {count}")

    print("\nCSV COLUMNS")

    print([
        "acquisition_date",
        "product_id",
        "satellite",
        "sensor",
        "coverage_status",
        "latitude",
        "longitude",
        "band2",
        "band3",
        "band4",
        "band5"
    ])

    print("\n" + "=" * 65)
    print("EXTRACTION COMPLETED SUCCESSFULLY")
    print("=" * 65)


# ============================================================
# 6. EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
