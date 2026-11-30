
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

GROUNDWATER_FILE = ROOT / "data/processed/groundwater_dem.csv"
RAINFALL_DIR = ROOT / "data/processed/rainfall"
SATELLITE_FILE = ROOT / "data/processed/satellite_features.csv"

OUTPUT_FILE = ROOT / "data/processed/groundwater_integrated_2025.csv"
SUMMARY_FILE = ROOT / "data/processed/integration_summary.txt"

# UTM Zone 43N, suitable for the Bengaluru study area.
transformer = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:32643",
    always_xy=True
)

# Rainfall windows end at the groundwater measurement date.
RAIN_WINDOWS = {
    "7d": 7 * 24,
    "30d": 30 * 24,
}

# Satellite pixel matching tolerance.
# Increase only after checking the raster resolution and pixel coordinates.
SATELLITE_MAX_DISTANCE_M = 50.0

# A rainfall aggregate is only reported when the entire window
# has valid hourly observations. Missing hours are never treated as zero.
RAIN_MIN_COVERAGE = 1.0


# ============================================================
# COMMON FUNCTIONS
# ============================================================

def project_coordinates(longitude, latitude):
    return transformer.transform(longitude, latitude)


def require_columns(df, columns, dataset_name):
    missing = [c for c in columns if c not in df.columns]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing required columns: {missing}"
        )


def print_section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# ============================================================
# 1. LOAD GROUNDWATER + DEM DATA
# ============================================================

def load_groundwater():

    print_section("1. LOADING GROUNDWATER + DEM DATA")

    if not GROUNDWATER_FILE.exists():
        raise FileNotFoundError(GROUNDWATER_FILE)

    df = pd.read_csv(GROUNDWATER_FILE)

    required = [
        "Station Code",
        "Latitude",
        "Longitude",
        "Monitoring Date",
        "Ground Water Level",
        "elevation_m",
        "slope_degrees",
        "dem_match_distance_m",
        "dem_match_status",
    ]

    require_columns(df, required, "Groundwater + DEM dataset")

    df["Monitoring Date"] = pd.to_datetime(
        df["Monitoring Date"],
        errors="coerce"
    ).dt.normalize()

    for col in [
        "Latitude",
        "Longitude",
        "Ground Water Level",
        "elevation_m",
        "slope_degrees",
        "dem_match_distance_m",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df["Monitoring Date"].isna().any():
        raise ValueError("Invalid Monitoring Date values found.")

    if df.duplicated(
        subset=["Station Code", "Monitoring Date"]
    ).any():
        raise ValueError(
            "Duplicate Station Code + Monitoring Date records found. "
            "Resolve these before integration."
        )

    print("Groundwater observations:", len(df))
    print("Unique stations:", df["Station Code"].nunique())
    print("DEM-matched observations:", df["elevation_m"].notna().sum())

    return df


# ============================================================
# 2. LOAD AND PREPARE RAINFALL DATA
# ============================================================

def load_rainfall():

    print_section("2. LOADING RAINFALL DATA")

    files = sorted(RAINFALL_DIR.rglob("rainfall.csv"))

    if not files:
        raise FileNotFoundError(
            f"No rainfall.csv files found under {RAINFALL_DIR}"
        )

    frames = []

    for file in files:

        print("Reading:", file.relative_to(ROOT))

        part = pd.read_csv(file)

        required = [
            "timestamp",
            "latitude",
            "longitude",
            "rainfall_rate_mm_hr",
        ]

        require_columns(part, required, str(file))

        part = part[required].copy()

        part["timestamp"] = pd.to_datetime(
            part["timestamp"],
            format="mixed",
            errors="coerce"
        )

        for col in [
            "latitude",
            "longitude",
            "rainfall_rate_mm_hr",
        ]:
            part[col] = pd.to_numeric(part[col], errors="coerce")

        part = part.dropna(
            subset=["timestamp", "latitude", "longitude"]
        )

        frames.append(part)

    rainfall = pd.concat(frames, ignore_index=True)

    # Keep only the 2025 observations.
    rainfall = rainfall[
        rainfall["timestamp"].dt.year == 2025
    ].copy()

    # Invalid negative rates are not valid rainfall observations.
    rainfall.loc[
        rainfall["rainfall_rate_mm_hr"] < 0,
        "rainfall_rate_mm_hr"
    ] = np.nan

    # Identify grid cells.
    cells = (
        rainfall[["latitude", "longitude"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    cells["cell_id"] = np.arange(len(cells))

    rainfall = rainfall.merge(
        cells,
        on=["latitude", "longitude"],
        how="left",
        validate="many_to_one"
    )

    # Remove duplicate cell/timestamp records.
    # If duplicates exist, average their valid rates.
    rainfall = (
        rainfall.groupby(
            ["cell_id", "timestamp"],
            as_index=False
        )["rainfall_rate_mm_hr"]
        .mean()
    )

    print("Rainfall records:", len(rainfall))
    print("Rainfall grid cells:", len(cells))
    print("Unique timestamps:", rainfall["timestamp"].nunique())
    print(
        "Rainfall date range:",
        rainfall["timestamp"].min(),
        "to",
        rainfall["timestamp"].max()
    )

    return rainfall, cells


# ============================================================
# 3. MATCH GROUNDWATER STATIONS TO RAINFALL GRID CELLS
# ============================================================

def match_rainfall_cells(groundwater, cells):

    print_section("3. MATCHING RAINFALL GRID CELLS")

    stations = (
        groundwater[
            ["Station Code", "Latitude", "Longitude"]
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    cell_x, cell_y = project_coordinates(
        cells["longitude"].to_numpy(),
        cells["latitude"].to_numpy()
    )

    station_x, station_y = project_coordinates(
        stations["Longitude"].to_numpy(),
        stations["Latitude"].to_numpy()
    )

    tree = cKDTree(np.column_stack([cell_x, cell_y]))

    distances, indices = tree.query(
        np.column_stack([station_x, station_y]),
        k=1
    )

    stations["rainfall_cell_id"] = (
        cells.iloc[indices]["cell_id"].to_numpy()
    )

    stations["rainfall_grid_distance_m"] = distances

    print("Stations matched to nearest rainfall cell:", len(stations))
    print(
        "Mean station-to-grid distance (m):",
        round(float(np.mean(distances)), 2)
    )
    print(
        "Maximum station-to-grid distance (m):",
        round(float(np.max(distances)), 2)
    )

    return stations[
        [
            "Station Code",
            "Latitude",
            "Longitude",
            "rainfall_cell_id",
            "rainfall_grid_distance_m",
        ]
    ]


# ============================================================
# 4. CALCULATE ANTECEDENT RAINFALL FEATURES
# ============================================================

def calculate_rainfall_features(groundwater, rainfall, stations):

    print_section("4. CALCULATING RAINFALL FEATURES")

    rainfall_groups = {}

    for cell_id, group in rainfall.groupby("cell_id"):

        group = group.sort_values("timestamp")

        rainfall_groups[int(cell_id)] = (
            group["timestamp"].astype("int64").to_numpy(),
            group["rainfall_rate_mm_hr"].to_numpy(dtype=float)
        )

    station_cells = stations.set_index(
        "Station Code"
    )["rainfall_cell_id"].to_dict()

    station_distances = stations.set_index(
        "Station Code"
    )["rainfall_grid_distance_m"].to_dict()

    records = []

    for row in groundwater.itertuples(index=False):

        station_code = getattr(row, "_0", None)

        # Use named column access rather than relying on tuple positions.
        # The source column contains a space, so access it through the
        # original dataframe below.
        records.append(None)

    records = []

    for _, row in groundwater.iterrows():

        station_code = row["Station Code"]
        measurement_date = row["Monitoring Date"]

        cell_id = station_cells.get(station_code)

        result = {
            "rainfall_grid_distance_m":
                station_distances.get(station_code, np.nan),
        }

        if cell_id not in rainfall_groups:

            for window in RAIN_WINDOWS:
                result[f"rainfall_{window}_total_mm"] = np.nan
                result[f"rainfall_{window}_mean_mm_hr"] = np.nan
                result[f"rainfall_{window}_max_mm_hr"] = np.nan
                result[f"rainfall_{window}_observed_hours"] = 0
                result[f"rainfall_{window}_coverage"] = 0.0

            result["rainfall_data_status"] = "NO_GRID_DATA"

        else:

            timestamps_ns, rates = rainfall_groups[cell_id]

            # Midnight on measurement date.
            end_ns = measurement_date.value

            for window, expected_hours in RAIN_WINDOWS.items():

                start_ns = end_ns - expected_hours * 60 * 60 * 1_000_000_000

                left = np.searchsorted(
                    timestamps_ns,
                    start_ns,
                    side="left"
                )

                right = np.searchsorted(
                    timestamps_ns,
                    end_ns,
                    side="left"
                )

                window_rates = rates[left:right]

                valid_rates = window_rates[
                    np.isfinite(window_rates)
                ]

                observed_hours = len(valid_rates)
                coverage = observed_hours / expected_hours

                result[f"rainfall_{window}_observed_hours"] = (
                    observed_hours
                )

                result[f"rainfall_{window}_coverage"] = coverage

                if (
                    coverage >= RAIN_MIN_COVERAGE
                    and observed_hours == expected_hours
                ):

                    # GSMaP field is hourly precipitation rate in mm/hr.
                    # Assumption: each timestamp represents one hourly interval.
                    rainfall_depth = valid_rates * 1.0

                    result[f"rainfall_{window}_total_mm"] = (
                        float(np.sum(rainfall_depth))
                    )

                    result[f"rainfall_{window}_mean_mm_hr"] = (
                        float(np.mean(valid_rates))
                    )

                    result[f"rainfall_{window}_max_mm_hr"] = (
                        float(np.max(valid_rates))
                    )

                else:

                    result[f"rainfall_{window}_total_mm"] = np.nan
                    result[f"rainfall_{window}_mean_mm_hr"] = np.nan
                    result[f"rainfall_{window}_max_mm_hr"] = np.nan

            result["rainfall_data_status"] = (
                "COMPLETE"
                if (
                    result["rainfall_7d_coverage"] == 1.0
                    and result["rainfall_30d_coverage"] == 1.0
                )
                else "INCOMPLETE_TEMPORAL_COVERAGE"
            )

        result["Station Code"] = station_code
        result["Monitoring Date"] = measurement_date

        records.append(result)

    features = pd.DataFrame(records)

    print("Rainfall feature rows:", len(features))

    for col in [
        "rainfall_7d_total_mm",
        "rainfall_30d_total_mm",
    ]:
        print(
            col,
            "available:",
            features[col].notna().sum(),
            "/",
            len(features)
        )

    return features


# ============================================================
# 5. LOAD AND PREPARE SATELLITE FEATURES
# ============================================================

def load_satellite():

    print_section("5. LOADING SATELLITE DATA")

    if not SATELLITE_FILE.exists():
        raise FileNotFoundError(SATELLITE_FILE)

    satellite = pd.read_csv(SATELLITE_FILE)

    required = [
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
        "band5",
    ]

    require_columns(satellite, required, "Satellite dataset")

    satellite["acquisition_date"] = pd.to_datetime(
        satellite["acquisition_date"],
        errors="coerce"
    ).dt.normalize()

    for col in [
        "latitude",
        "longitude",
        "band2",
        "band3",
        "band4",
        "band5",
    ]:
        satellite[col] = pd.to_numeric(
            satellite[col],
            errors="coerce"
        )

    satellite = satellite.dropna(
        subset=[
            "acquisition_date",
            "latitude",
            "longitude",
            "band2",
            "band3",
            "band4",
            "band5",
        ]
    ).copy()

    satellite = satellite[
        satellite["acquisition_date"].dt.year == 2025
    ].copy()

    print("Satellite records:", len(satellite))
    print(
        "Acquisition dates:",
        sorted(satellite["acquisition_date"].dt.strftime("%Y-%m-%d").unique())
    )
    print(
        "Coverage status values:",
        satellite["coverage_status"].value_counts(dropna=False).to_dict()
    )

    return satellite


# ============================================================
# 6. MATCH SATELLITE PIXELS TO GROUNDWATER STATIONS
# ============================================================

def match_satellite(groundwater, satellite):

    print_section("6. MATCHING SATELLITE FEATURES")

    stations = (
        groundwater[
            ["Station Code", "Latitude", "Longitude"]
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    station_x, station_y = project_coordinates(
        stations["Longitude"].to_numpy(),
        stations["Latitude"].to_numpy()
    )

    station_xy = np.column_stack([station_x, station_y])

    satellite_groups = {}

    for acquisition_date, group in satellite.groupby(
        "acquisition_date"
    ):

        group = group.reset_index(drop=True)

        x, y = project_coordinates(
            group["longitude"].to_numpy(),
            group["latitude"].to_numpy()
        )

        tree = cKDTree(np.column_stack([x, y]))

        satellite_groups[acquisition_date] = {
            "data": group,
            "tree": tree,
        }

    records = []

    for _, row in groundwater.iterrows():

        station_code = row["Station Code"]
        measurement_date = row["Monitoring Date"]

        result = {
            "Station Code": station_code,
            "Monitoring Date": measurement_date,
            "satellite_acquisition_date": pd.NaT,
            "satellite_product_id": np.nan,
            "satellite_name": np.nan,
            "satellite_sensor": np.nan,
            "satellite_coverage_status": np.nan,
            "satellite_match_distance_m": np.nan,
            "satellite_match_status": "NO_PRIOR_SCENE",
        }

        for band in ["band2", "band3", "band4", "band5"]:
            result[band] = np.nan

        result["NDVI"] = np.nan
        result["NDWI"] = np.nan
        result["NDMI"] = np.nan

        available_dates = [
            date
            for date in satellite_groups
            if date <= measurement_date
        ]

        if not available_dates:
            records.append(result)
            continue

        # Use the most recent scene available on or before measurement.
        selected_date = max(available_dates)

        scene = satellite_groups[selected_date]

        station_index = stations.index[
            stations["Station Code"] == station_code
        ][0]

        distance, pixel_index = scene["tree"].query(
            station_xy[station_index],
            k=1
        )

        result["satellite_acquisition_date"] = selected_date
        result["satellite_match_distance_m"] = float(distance)

        if distance > SATELLITE_MAX_DISTANCE_M:
            result["satellite_match_status"] = "OUTSIDE_PIXEL_TOLERANCE"
            records.append(result)
            continue

        pixel = scene["data"].iloc[int(pixel_index)]

        result["satellite_product_id"] = pixel["product_id"]
        result["satellite_name"] = pixel["satellite"]
        result["satellite_sensor"] = pixel["sensor"]
        result["satellite_coverage_status"] = pixel["coverage_status"]

        for band in ["band2", "band3", "band4", "band5"]:
            result[band] = float(pixel[band])

        b2 = result["band2"]
        b3 = result["band3"]
        b4 = result["band4"]
        b5 = result["band5"]

        # Scale factor cancels in normalized difference indices.
        # Zero values are retained because their NoData meaning has
        # not yet been independently confirmed from source metadata.

        if b4 + b3 != 0:
            result["NDVI"] = (b4 - b3) / (b4 + b3)

        if b2 + b4 != 0:
            result["NDWI"] = (b2 - b4) / (b2 + b4)

        if b4 + b5 != 0:
            result["NDMI"] = (b4 - b5) / (b4 + b5)

        result["satellite_match_status"] = "MATCHED"

        records.append(result)

    features = pd.DataFrame(records)

    print(
        "Satellite matched observations:",
        (features["satellite_match_status"] == "MATCHED").sum()
    )

    print(
        "Satellite unavailable/outside tolerance:",
        (features["satellite_match_status"] != "MATCHED").sum()
    )

    return features


# ============================================================
# 7. INTEGRATE ALL FEATURES
# ============================================================

def integrate_all():

    groundwater = load_groundwater()

    rainfall, rainfall_cells = load_rainfall()

    rainfall_stations = match_rainfall_cells(
        groundwater,
        rainfall_cells
    )

    rainfall_features = calculate_rainfall_features(
        groundwater,
        rainfall,
        rainfall_stations
    )

    satellite = load_satellite()

    satellite_features = match_satellite(
        groundwater,
        satellite
    )

    print_section("7. MERGING ALL DATASETS")

    final = groundwater.merge(
        rainfall_features,
        on=["Station Code", "Monitoring Date"],
        how="left",
        validate="one_to_one"
    )

    final = final.merge(
        satellite_features,
        on=["Station Code", "Monitoring Date"],
        how="left",
        validate="one_to_one"
    )

    # Explicit coverage indicators.
    final["dem_available"] = (
        final["elevation_m"].notna()
        & final["slope_degrees"].notna()
    ).astype(int)

    final["rainfall_7d_available"] = (
        final["rainfall_7d_total_mm"].notna()
    ).astype(int)

    final["rainfall_30d_available"] = (
        final["rainfall_30d_total_mm"].notna()
    ).astype(int)

    final["satellite_available"] = (
        final["satellite_match_status"] == "MATCHED"
    ).astype(int)

    final = final.sort_values(
        ["Station Code", "Monitoring Date"]
    ).reset_index(drop=True)

    if len(final) != len(groundwater):
        raise AssertionError(
            "Final row count differs from original groundwater row count."
        )

    if final.duplicated(
        subset=["Station Code", "Monitoring Date"]
    ).any():
        raise AssertionError("Duplicate station/date records in final file.")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    final.to_csv(OUTPUT_FILE, index=False, float_format="%.8f")

    print("Final integrated dataset saved:")
    print(OUTPUT_FILE)

    # ========================================================
    # 8. VALIDATION AND SUMMARY
    # ========================================================

    print_section("8. FINAL INTEGRATION SUMMARY")

    print("Rows:", len(final))
    print("Columns:", len(final.columns))
    print("Unique stations:", final["Station Code"].nunique())

    print("\nFEATURE AVAILABILITY:")

    availability_columns = [
        "dem_available",
        "rainfall_7d_available",
        "rainfall_30d_available",
        "satellite_available",
    ]

    for col in availability_columns:
        count = int(final[col].sum())
        percentage = count / len(final) * 100

        print(
            f"{col}: {count}/{len(final)} "
            f"({percentage:.2f}%)"
        )

    print("\nMISSING VALUES:")

    missing = final.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    print(missing.to_string() if len(missing) else "No missing values.")

    print("\nGROUNDWATER + DEM TERRAIN STATISTICS:")

    print(
        final[
            ["Ground Water Level", "elevation_m", "slope_degrees"]
        ].describe().round(4)
    )

    print("\nRAINFALL STATISTICS:")

    rainfall_columns = [
        "rainfall_7d_total_mm",
        "rainfall_30d_total_mm",
        "rainfall_7d_coverage",
        "rainfall_30d_coverage",
    ]

    print(final[rainfall_columns].describe().round(4))

    print("\nSATELLITE MATCH STATUS:")

    print(final["satellite_match_status"].value_counts(dropna=False))

    summary_lines = [
        "GROUNDWATER POTENTIAL PROJECT - DATA INTEGRATION SUMMARY",
        "=" * 65,
        f"Total observations: {len(final)}",
        f"Unique stations: {final['Station Code'].nunique()}",
        f"Total features/columns: {len(final.columns)}",
        "",
        "FEATURE AVAILABILITY:",
    ]

    for col in availability_columns:
        count = int(final[col].sum())
        percentage = count / len(final) * 100

        summary_lines.append(
            f"{col}: {count}/{len(final)} ({percentage:.2f}%)"
        )

    summary_lines.extend([
        "",
        "MISSING VALUES:",
        missing.to_string() if len(missing) else "None",
        "",
        "SATELLITE MATCH STATUS:",
        final["satellite_match_status"].value_counts(
            dropna=False
        ).to_string(),
        "",
        "IMPORTANT ASSUMPTIONS:",
        "1. Monitoring Date is the actual groundwater measurement date.",
        "2. Measurement time is assumed to be 00:00 because only dates are available.",
        "3. Rainfall timestamps represent hourly intervals.",
        "4. Rainfall totals are calculated only for complete 7-day/30-day windows.",
        "5. Satellite scenes after the measurement date are not used.",
        "6. Satellite zero values have not been classified as NoData.",
        "7. Missing values are preserved; no artificial imputation is performed.",
    ])

    SUMMARY_FILE.write_text(
        "\n".join(summary_lines),
        encoding="utf-8"
    )

    print("\nSummary saved:", SUMMARY_FILE)

    print_section("INTEGRATION COMPLETED")


if __name__ == "__main__":

    warnings.filterwarnings(
        "ignore",
        category=RuntimeWarning
    )

    integrate_all()
