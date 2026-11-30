
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "data/processed/groundwater_integrated_2025.csv"
)

RAINFALL_DIR = (
    ROOT / "data/processed/rainfall"
)

OUTPUT_DIR = (
    ROOT / "data/processed/feature_engineering"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ENGINEERED_FILE = (
    OUTPUT_DIR / "groundwater_feature_engineered_2025.csv"
)

MISSING_REPORT = (
    OUTPUT_DIR / "missing_values_report.csv"
)

AVAILABILITY_REPORT = (
    OUTPUT_DIR / "feature_availability.csv"
)

CORRELATION_REPORT = (
    OUTPUT_DIR / "correlation_matrix.csv"
)

TARGET_CORRELATION_REPORT = (
    OUTPUT_DIR / "target_correlations.csv"
)

QUALITY_REPORT = (
    OUTPUT_DIR / "data_quality_report.txt"
)

TARGET = "Ground Water Level"
STATION = "Station Code"
DATE = "Monitoring Date"
LAT = "Latitude"
LON = "Longitude"

# Rainfall windows in hours.
RAIN_WINDOWS = {
    "1d": 24,
    "3d": 72,
    "7d": 168,
    "30d": 720,
}

# Require complete hourly observations for an aggregate.
REQUIRE_COMPLETE_RAINFALL = True

# Projected coordinate system for the study region.
TRANSFORMER = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:32643",
    always_xy=True
)


# ============================================================
# 2. COMMON FUNCTIONS
# ============================================================

def print_section(title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def require_columns(df, columns, dataset_name):

    missing = [
        col for col in columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing columns: {missing}"
        )


def convert_numeric(df, columns):

    for col in columns:

        if col in df.columns:

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )


def safe_divide(numerator, denominator):

    result = numerator.div(
        denominator.replace(0, np.nan)
    )

    return result.replace(
        [np.inf, -np.inf],
        np.nan
    )


def project_coordinates(longitude, latitude):

    return TRANSFORMER.transform(
        longitude,
        latitude
    )


# ============================================================
# 3. LOAD AND VALIDATE INTEGRATED DATASET
# ============================================================

def load_integrated_data():

    print_section("1. LOADING INTEGRATED DATASET")

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Integrated dataset not found:\n{INPUT_FILE}\n\n"
            "Run integrate_all_data.py first."
        )

    df = pd.read_csv(INPUT_FILE)

    required = [
        STATION,
        DATE,
        LAT,
        LON,
        TARGET,
    ]

    require_columns(
        df,
        required,
        "Integrated groundwater dataset"
    )

    df[DATE] = pd.to_datetime(
        df[DATE],
        errors="coerce"
    ).dt.normalize()

    convert_numeric(
        df,
        [
            LAT,
            LON,
            TARGET,
        ]
    )

    if df[DATE].isna().any():

        raise ValueError(
            "Invalid or missing Monitoring Date values found."
        )

    if df[[LAT, LON, TARGET]].isna().any().any():

        raise ValueError(
            "Groundwater coordinates or target contain missing values."
        )

    if df.duplicated(
        subset=[STATION, DATE]
    ).any():

        raise ValueError(
            "Duplicate Station Code + Monitoring Date records found."
        )

    # Each station must have one consistent coordinate pair.
    coordinate_counts = (
        df.groupby(STATION)[[LAT, LON]]
        .nunique(dropna=True)
    )

    inconsistent = coordinate_counts[
        (coordinate_counts[LAT] > 1)
        | (coordinate_counts[LON] > 1)
    ]

    if not inconsistent.empty:

        raise ValueError(
            "Some stations have inconsistent coordinates:\n"
            f"{inconsistent.head(20)}"
        )

    df = df.sort_values(
        [STATION, DATE]
    ).reset_index(drop=True)

    print("Observations:", len(df))
    print("Unique stations:", df[STATION].nunique())
    print("Original columns:", len(df.columns))
    print("Date range:", df[DATE].min(), "to", df[DATE].max())

    return df


# ============================================================
# 4. INITIAL DATA ANALYSIS
# ============================================================

def analyse_initial_data(df):

    print_section("2. INITIAL MISSING-VALUE ANALYSIS")

    report = pd.DataFrame({

        "feature": df.columns,

        "data_type": [
            str(df[col].dtype)
            for col in df.columns
        ],

        "missing_count": [
            int(df[col].isna().sum())
            for col in df.columns
        ],

        "missing_percentage": [
            float(df[col].isna().mean() * 100)
            for col in df.columns
        ],

        "available_count": [
            int(df[col].notna().sum())
            for col in df.columns
        ],

        "unique_values": [
            int(df[col].nunique(dropna=True))
            for col in df.columns
        ],
    })

    report = report.sort_values(
        "missing_percentage",
        ascending=False
    )

    report.to_csv(
        MISSING_REPORT,
        index=False
    )

    print(
        report.head(30).to_string(index=False)
    )

    return report


# ============================================================
# 5. LOAD HOURLY RAINFALL SOURCE DATA
# ============================================================

def load_rainfall_data():

    print_section("3. LOADING RAINFALL SOURCE DATA")

    files = sorted(
        RAINFALL_DIR.rglob("rainfall.csv")
    )

    if not files:

        print(
            "No rainfall source files found. "
            "Existing rainfall columns will be retained."
        )

        return None, None

    frames = []

    required = [
        "timestamp",
        "latitude",
        "longitude",
        "rainfall_rate_mm_hr",
    ]

    for file in files:

        print("Reading:", file.relative_to(ROOT))

        part = pd.read_csv(file)

        require_columns(
            part,
            required,
            str(file)
        )

        part = part[required].copy()

        part["timestamp"] = pd.to_datetime(
            part["timestamp"],
            format="mixed",
            errors="coerce"
        )

        convert_numeric(
            part,
            [
                "latitude",
                "longitude",
                "rainfall_rate_mm_hr",
            ]
        )

        part = part.dropna(
            subset=[
                "timestamp",
                "latitude",
                "longitude",
            ]
        )

        part = part[
            part["timestamp"].dt.year == 2025
        ].copy()

        # Negative precipitation rates are invalid.
        part.loc[
            part["rainfall_rate_mm_hr"] < 0,
            "rainfall_rate_mm_hr"
        ] = np.nan

        frames.append(part)

    rainfall = pd.concat(
        frames,
        ignore_index=True
    )

    if rainfall.empty:

        raise ValueError(
            "Rainfall files were found, but no valid 2025 records exist."
        )

    # Create unique grid-cell IDs.
    cells = (
        rainfall[
            ["latitude", "longitude"]
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    cells["cell_id"] = np.arange(
        len(cells),
        dtype=int
    )

    rainfall = rainfall.merge(
        cells,
        on=["latitude", "longitude"],
        how="left",
        validate="many_to_one"
    )

    # Average duplicate measurements for the same grid cell and timestamp.
    rainfall = (
        rainfall.groupby(
            ["cell_id", "timestamp"],
            as_index=False
        )["rainfall_rate_mm_hr"]
        .mean()
    )

    print("Rainfall records:", len(rainfall))
    print("Rainfall grid cells:", len(cells))
    print(
        "Unique timestamps:",
        rainfall["timestamp"].nunique()
    )
    print(
        "Date range:",
        rainfall["timestamp"].min(),
        "to",
        rainfall["timestamp"].max()
    )

    return rainfall, cells


# ============================================================
# 6. MATCH GROUNDWATER STATIONS TO RAINFALL CELLS
# ============================================================

def match_rainfall_stations(df, cells):

    print_section("4. MATCHING RAINFALL GRID CELLS")

    stations = (
        df[
            [STATION, LAT, LON]
        ]
        .drop_duplicates(subset=[STATION])
        .reset_index(drop=True)
    )

    cell_x, cell_y = project_coordinates(
        cells["longitude"].to_numpy(),
        cells["latitude"].to_numpy()
    )

    station_x, station_y = project_coordinates(
        stations[LON].to_numpy(),
        stations[LAT].to_numpy()
    )

    tree = cKDTree(
        np.column_stack([cell_x, cell_y])
    )

    distances, indices = tree.query(
        np.column_stack([station_x, station_y]),
        k=1
    )

    stations["rainfall_cell_id"] = (
        cells.iloc[indices]["cell_id"].to_numpy()
    )

    stations["rainfall_grid_distance_m"] = distances

    print(
        "Matched stations:",
        len(stations)
    )

    print(
        "Mean grid distance (m):",
        round(float(np.mean(distances)), 2)
    )

    print(
        "Maximum grid distance (m):",
        round(float(np.max(distances)), 2)
    )

    return stations


# ============================================================
# 7. CALCULATE RAINFALL FEATURES
# ============================================================

def calculate_rainfall_features(df, rainfall, cells):

    print_section("5. CALCULATING RAINFALL FEATURES")

    stations = match_rainfall_stations(
        df,
        cells
    )

    station_to_cell = (
        stations.set_index(STATION)["rainfall_cell_id"]
        .to_dict()
    )

    station_to_distance = (
        stations.set_index(STATION)["rainfall_grid_distance_m"]
        .to_dict()
    )

    rainfall_lookup = {}

    for cell_id, group in rainfall.groupby("cell_id"):

        group = group.sort_values(
            "timestamp"
        )

        rainfall_lookup[int(cell_id)] = (group["timestamp"].to_numpy(dtype="datetime64[ns]")
        .astype("int64"),

        group["rainfall_rate_mm_hr"]
        .to_numpy(dtype=float))

    records = []

    for station_code, measurement_date in df[
        [STATION, DATE]
    ].itertuples(index=False, name=None):

        cell_id = station_to_cell.get(
            station_code
        )

        result = {
            STATION: station_code,
            DATE: measurement_date,
            "rainfall_grid_distance_m":
                station_to_distance.get(station_code, np.nan),
        }

        if cell_id not in rainfall_lookup:

            for window in RAIN_WINDOWS:

                result[f"rainfall_{window}_total_mm"] = np.nan
                result[f"rainfall_{window}_mean_mm_hr"] = np.nan
                result[f"rainfall_{window}_max_mm_hr"] = np.nan
                result[f"rainfall_{window}_observed_hours"] = 0
                result[f"rainfall_{window}_coverage"] = 0.0

            result["rainfall_data_status"] = "NO_GRID_DATA"

            records.append(result)
            continue

        timestamps, rates = rainfall_lookup[
            int(cell_id)
        ]

        # Monitoring date is treated as midnight.
        # Only timestamps strictly before the measurement date are used.
        end_ns = measurement_date.value

        all_windows_complete = True

        for window, expected_hours in RAIN_WINDOWS.items():

            start_ns = (
                end_ns
                - expected_hours * 60 * 60 * 1_000_000_000
            )

            left = np.searchsorted(
                timestamps,
                start_ns,
                side="left"
            )

            right = np.searchsorted(
                timestamps,
                end_ns,
                side="left"
            )

            values = rates[left:right]

            valid_values = values[
                np.isfinite(values)
            ]

            observed_hours = len(valid_values)

            coverage = (
                observed_hours / expected_hours
            )

            result[
                f"rainfall_{window}_observed_hours"
            ] = observed_hours

            result[
                f"rainfall_{window}_coverage"
            ] = coverage

            complete = (
                observed_hours == expected_hours
            )

            if REQUIRE_COMPLETE_RAINFALL and not complete:

                result[
                    f"rainfall_{window}_total_mm"
                ] = np.nan

                result[
                    f"rainfall_{window}_mean_mm_hr"
                ] = np.nan

                result[
                    f"rainfall_{window}_max_mm_hr"
                ] = np.nan

                all_windows_complete = False

            elif observed_hours > 0:

                # Assumes each value is the average rate for one hour.
                # One hour × mm/hour = mm.
                result[
                    f"rainfall_{window}_total_mm"
                ] = float(
                    np.sum(valid_values)
                )

                result[
                    f"rainfall_{window}_mean_mm_hr"
                ] = float(
                    np.mean(valid_values)
                )

                result[
                    f"rainfall_{window}_max_mm_hr"
                ] = float(
                    np.max(valid_values)
                )

                if not complete:
                    all_windows_complete = False

            else:

                result[
                    f"rainfall_{window}_total_mm"
                ] = np.nan

                result[
                    f"rainfall_{window}_mean_mm_hr"
                ] = np.nan

                result[
                    f"rainfall_{window}_max_mm_hr"
                ] = np.nan

                all_windows_complete = False

        result["rainfall_data_status"] = (
            "COMPLETE"
            if all_windows_complete
            else "INCOMPLETE_TEMPORAL_COVERAGE"
        )

        records.append(result)

    features = pd.DataFrame(records)

    if features.duplicated(
        [STATION, DATE]
    ).any():

        raise AssertionError(
            "Duplicate rainfall feature keys detected."
        )

    # Replace old rainfall-derived columns consistently.
    rainfall_columns = [
        col for col in df.columns
        if col.startswith("rainfall_")
        or col == "rainfall_grid_distance_m"
        or col == "rainfall_data_status"
    ]

    df = df.drop(
        columns=rainfall_columns,
        errors="ignore"
    )

    df = df.merge(
        features,
        on=[STATION, DATE],
        how="left",
        validate="one_to_one"
    )

    print(
        "Rainfall features calculated for:",
        len(features),
        "observations"
    )

    for window in RAIN_WINDOWS:

        col = f"rainfall_{window}_total_mm"

        print(
            col,
            "available:",
            int(df[col].notna().sum()),
            "/",
            len(df)
        )

    return df


# ============================================================
# 8. SATELLITE FEATURE ENGINEERING
# ============================================================

def engineer_satellite_features(df):

    print_section("6. SATELLITE FEATURE ENGINEERING")

    bands = [
        "band2",
        "band3",
        "band4",
        "band5",
    ]

    if not all(
        col in df.columns
        for col in bands
    ):

        print(
            "Satellite bands are unavailable. "
            "Satellite feature engineering skipped."
        )

        return df

    convert_numeric(
        df,
        bands
    )

    b2 = df["band2"]
    b3 = df["band3"]
    b4 = df["band4"]
    b5 = df["band5"]

    all_zero = (
        df[bands].notna().all(axis=1)
        & df[bands].eq(0).all(axis=1)
    )

    # Use existing match status when available.
    if "satellite_match_status" in df.columns:

        matched = (
            df["satellite_match_status"]
            .eq("MATCHED")
        )

    else:

        matched = df[bands].notna().all(axis=1)

    valid = (
        matched
        & df[bands].notna().all(axis=1)
        & ~all_zero
    )

    df["satellite_bands_all_zero"] = (
        all_zero.astype(int)
    )

    df["satellite_bands_valid"] = (
        valid.astype(int)
    )

    # Band interpretation:
    # BAND2 = Green
    # BAND3 = Red
    # BAND4 = Near Infrared
    # BAND5 = Shortwave Infrared
    #
    # Verify against the actual product metadata before final modelling.

    def normalized_difference(a, b):

        denominator = a + b

        result = pd.Series(
            np.nan,
            index=df.index,
            dtype=float
        )

        mask = (
            valid
            & denominator.notna()
            & denominator.ne(0)
        )

        result.loc[mask] = (
            (a.loc[mask] - b.loc[mask])
            / denominator.loc[mask]
        )

        return result

    # NDVI = (NIR - Red) / (NIR + Red)
    df["NDVI"] = normalized_difference(
        b4,
        b3
    )

    # McFeeters NDWI = (Green - NIR) / (Green + NIR)
    df["NDWI"] = normalized_difference(
        b2,
        b4
    )

    # NDMI = (NIR - SWIR) / (NIR + SWIR)
    df["NDMI"] = normalized_difference(
        b4,
        b5
    )

    # Band ratios.
    df["green_red_ratio"] = (
        safe_divide(b2, b3).where(valid)
    )

    df["nir_red_ratio"] = (
        safe_divide(b4, b3).where(valid)
    )

    df["nir_swir_ratio"] = (
        safe_divide(b4, b5).where(valid)
    )

    # Spectral differences.
    df["nir_minus_red"] = (
        (b4 - b3).where(valid)
    )

    df["nir_minus_swir"] = (
        (b4 - b5).where(valid)
    )

    print(
        "Valid satellite band observations:",
        int(valid.sum())
    )

    print(
        "All-zero satellite observations:",
        int(all_zero.sum())
    )

    print(
        "Valid NDVI observations:",
        int(df["NDVI"].notna().sum())
    )

    return df


# ============================================================
# 9. TERRAIN FEATURE ENGINEERING
# ============================================================

def engineer_terrain_features(df):

    print_section("7. TERRAIN FEATURE ENGINEERING")

    if "elevation_m" in df.columns:

        convert_numeric(
            df,
            ["elevation_m"]
        )

        df["elevation_km"] = (
            df["elevation_m"] / 1000.0
        )

        elevation_mean = df["elevation_m"].mean()

        df["elevation_centered_m"] = (
            df["elevation_m"] - elevation_mean
        )

    if "slope_degrees" in df.columns:

        convert_numeric(
            df,
            ["slope_degrees"]
        )

        slope = df["slope_degrees"]

        df["slope_radians"] = np.deg2rad(
            slope
        )

        df["slope_tangent"] = np.tan(
            df["slope_radians"]
        )

        df["slope_log1p"] = np.log1p(
            slope.where(slope >= 0)
        )

        df["slope_class"] = pd.cut(
            slope,
            bins=[
                -np.inf,
                2,
                5,
                np.inf
            ],
            labels=[
                "gentle",
                "moderate",
                "steep"
            ]
        ).astype("string")

    if (
        "elevation_m" in df.columns
        and "slope_degrees" in df.columns
    ):

        df["elevation_slope_interaction"] = (
            df["elevation_m"]
            * df["slope_degrees"]
        )

    print("Terrain features calculated.")

    return df


# ============================================================
# 10. TEMPORAL FEATURE ENGINEERING
# ============================================================

def engineer_temporal_features(df):

    print_section("8. TEMPORAL FEATURE ENGINEERING")

    date = df[DATE]

    df["year"] = date.dt.year
    df["month"] = date.dt.month
    df["day_of_year"] = date.dt.dayofyear
    df["quarter"] = date.dt.quarter

    # Cyclical month representation.
    df["month_sin"] = np.sin(
        2 * np.pi * df["month"] / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * df["month"] / 12
    )

    # Cyclical day-of-year representation.
    df["day_of_year_sin"] = np.sin(
        2 * np.pi * df["day_of_year"] / 365.25
    )

    df["day_of_year_cos"] = np.cos(
        2 * np.pi * df["day_of_year"] / 365.25
    )

    print("Temporal features calculated.")

    return df


# ============================================================
# 11. SPATIAL FEATURE ENGINEERING
# ============================================================

def engineer_spatial_features(df):

    print_section("9. SPATIAL FEATURE ENGINEERING")

    easting, northing = project_coordinates(
        df[LON].to_numpy(),
        df[LAT].to_numpy()
    )

    df["utm_easting_m"] = easting
    df["utm_northing_m"] = northing

    # Relative geographic position.
    df["latitude_centered"] = (
        df[LAT] - df[LAT].mean()
    )

    df["longitude_centered"] = (
        df[LON] - df[LON].mean()
    )

    # Coordinate interaction.
    df["latitude_longitude_interaction"] = (
        df[LAT] * df[LON]
    )

    print("Spatial features calculated.")

    return df


# ============================================================
# 12. HISTORICAL GROUNDWATER FEATURES
# ============================================================

def engineer_groundwater_history(df):

    print_section("10. HISTORICAL GROUNDWATER FEATURES")

    df = df.sort_values(
        [STATION, DATE]
    ).copy()

    grouped = df.groupby(
        STATION,
        sort=False
    )[TARGET]

    # Previous groundwater measurements only.
    df["gw_level_lag_1"] = grouped.shift(1)
    df["gw_level_lag_2"] = grouped.shift(2)
    df["gw_level_lag_3"] = grouped.shift(3)

    # Change between two previous measurements.
    df["gw_level_previous_change"] = (
        df["gw_level_lag_1"]
        - df["gw_level_lag_2"]
    )

    # Rolling features are shifted by one observation.
    df["gw_rolling_mean_3"] = (
        df.groupby(STATION)[TARGET]
        .transform(
            lambda s: (
                s.shift(1)
                .rolling(
                    window=3,
                    min_periods=2
                )
                .mean()
            )
        )
    )

    df["gw_rolling_mean_6"] = (
        df.groupby(STATION)[TARGET]
        .transform(
            lambda s: (
                s.shift(1)
                .rolling(
                    window=6,
                    min_periods=3
                )
                .mean()
            )
        )
    )

    df["gw_rolling_std_3"] = (
        df.groupby(STATION)[TARGET]
        .transform(
            lambda s: (
                s.shift(1)
                .rolling(
                    window=3,
                    min_periods=2
                )
                .std()
            )
        )
    )

    previous_date = (
        df.groupby(STATION)[DATE]
        .shift(1)
    )

    df["days_since_previous_measurement"] = (
        df[DATE] - previous_date
    ).dt.days

    print(
        "Historical features calculated using previous observations."
    )

    return df


# ============================================================
# 13. MISSINGNESS INDICATORS
# ============================================================

def add_missingness_features(df):

    print_section("11. ADDING MISSINGNESS INDICATORS")

    candidates = [
        "elevation_m",
        "slope_degrees",
        "NDVI",
        "NDWI",
        "NDMI",
        "rainfall_1d_total_mm",
        "rainfall_3d_total_mm",
        "rainfall_7d_total_mm",
        "rainfall_30d_total_mm",
    ]

    for col in candidates:

        if col in df.columns:

            indicator = f"{col}_missing"

            df[indicator] = (
                df[col].isna().astype(int)
            )

    if "elevation_m" in df.columns:

        df["dem_available"] = (
            df["elevation_m"].notna().astype(int)
        )

    if "slope_degrees" in df.columns:

        df["slope_available"] = (
            df["slope_degrees"].notna().astype(int)
        )

    if all(
        col in df.columns
        for col in ["NDVI", "NDWI", "NDMI"]
    ):

        df["satellite_indices_available"] = (
            df[["NDVI", "NDWI", "NDMI"]]
            .notna()
            .all(axis=1)
            .astype(int)
        )

    for window in RAIN_WINDOWS:

        col = f"rainfall_{window}_total_mm"

        if col in df.columns:

            df[f"rainfall_{window}_available"] = (
                df[col].notna().astype(int)
            )

    return df


# ============================================================
# 14. FINAL FEATURE AVAILABILITY REPORT
# ============================================================

def generate_analysis_reports(df):

    print_section("12. GENERATING ANALYSIS REPORTS")

    availability = pd.DataFrame({

        "feature": df.columns,

        "data_type": [
            str(df[col].dtype)
            for col in df.columns
        ],

        "available_count": [
            int(df[col].notna().sum())
            for col in df.columns
        ],

        "missing_count": [
            int(df[col].isna().sum())
            for col in df.columns
        ],

        "missing_percentage": [
            float(df[col].isna().mean() * 100)
            for col in df.columns
        ],

        "unique_values": [
            int(df[col].nunique(dropna=True))
            for col in df.columns
        ],
    })

    availability = availability.sort_values(
        "missing_percentage",
        ascending=False
    )

    availability.to_csv(
        AVAILABILITY_REPORT,
        index=False
    )

    # Numeric correlation analysis.
    # Station Code is excluded because it is an identifier.
    numeric_df = df.select_dtypes(
        include=[np.number]
    ).drop(
        columns=[STATION],
        errors="ignore"
    )

    correlation = numeric_df.corr(
        method="spearman",
        min_periods=10
    )

    correlation.to_csv(
        CORRELATION_REPORT
    )

    # Correlation with the target.
    if TARGET in correlation.columns:

        target_corr = (
            correlation[TARGET]
            .drop(labels=[TARGET], errors="ignore")
            .dropna()
        )

        target_corr = target_corr.reindex(
            target_corr.abs().sort_values(
                ascending=False
            ).index
        )

        target_corr.rename(
            "spearman_correlation_with_groundwater_level"
        ).to_csv(
            TARGET_CORRELATION_REPORT,
            header=True
        )

        print(
            "\nTop correlations with groundwater level:"
        )

        print(
            target_corr.head(20).round(4).to_string()
        )

    print("\nFeatures with highest missing percentages:")

    print(
        availability.head(25).to_string(index=False)
    )

    return availability


# ============================================================
# 15. FINAL VALIDATION AND SAVE
# ============================================================

def save_final_dataset(df):

    print_section("13. FINAL VALIDATION")

    df = df.sort_values(
        [STATION, DATE]
    ).reset_index(drop=True)

    if df.empty:

        raise ValueError(
            "Final dataset is empty."
        )

    if df[TARGET].isna().any():

        raise ValueError(
            "Groundwater target contains missing values."
        )

    if df.duplicated(
        subset=[STATION, DATE]
    ).any():

        raise ValueError(
            "Duplicate station/date records found."
        )

    # Replace infinite values, but preserve genuine NaNs.
    numeric_columns = df.select_dtypes(
        include=[np.number]
    ).columns

    df[numeric_columns] = df[
        numeric_columns
    ].replace(
        [np.inf, -np.inf],
        np.nan
    )

    df.to_csv(
        ENGINEERED_FILE,
        index=False,
        float_format="%.8f"
    )

    # Generate a readable quality report.
    missing = (
        df.isna()
        .sum()
        .loc[lambda x: x > 0]
        .sort_values(ascending=False)
    )

    report_lines = [

        "GROUNDWATER FEATURE ENGINEERING REPORT",

        "=" * 70,

        f"Observations: {len(df)}",

        f"Unique stations: {df[STATION].nunique()}",

        f"Total columns: {len(df.columns)}",

        f"Date range: {df[DATE].min()} to {df[DATE].max()}",

        f"Duplicate station/date records: "
        f"{df.duplicated([STATION, DATE]).sum()}",

        f"Missing target values: {df[TARGET].isna().sum()}",

        "",

        "MISSING VALUES BY FEATURE:",

        missing.to_string()
        if not missing.empty
        else "No missing values.",

        "",

        "MODELLING NOTES:",

        "1. No arbitrary imputation has been performed.",

        "2. Missing source coverage remains missing.",

        "3. Historical groundwater features use earlier observations only.",

        "4. Ground Water Level is the prediction target.",

        "5. Exclude current target-derived columns from predictors.",

        "6. Station Code is an identifier, not a numeric predictor.",

        "7. Use spatial/grouped and chronological validation.",

        "8. Fit imputers and scalers on training data only.",

        "9. Verify satellite band mapping and NoData metadata.",

        "10. Verify rainfall hourly interval semantics.",

        "",

        f"Output file: {ENGINEERED_FILE}",
    ]

    QUALITY_REPORT.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    print("Final observations:", len(df))
    print("Final features/columns:", len(df.columns))
    print("Unique stations:", df[STATION].nunique())

    print("\nOutput files:")

    print(ENGINEERED_FILE)
    print(MISSING_REPORT)
    print(AVAILABILITY_REPORT)
    print(CORRELATION_REPORT)
    print(TARGET_CORRELATION_REPORT)
    print(QUALITY_REPORT)

    return df


# ============================================================
# 16. MAIN PIPELINE
# ============================================================

def main():

    print_section(
        "GROUNDWATER DATA ANALYSIS AND FEATURE ENGINEERING"
    )

    # Step 1: Load existing integrated dataset.
    df = load_integrated_data()

    # Step 2: Analyse original missing values.
    analyse_initial_data(df)

    # Step 3: Load rainfall source files.
    rainfall, cells = load_rainfall_data()

    # Step 4: Recalculate rainfall features.
    if rainfall is not None:

        df = calculate_rainfall_features(
            df,
            rainfall,
            cells
        )

    # Step 5: Satellite indices and band ratios.
    df = engineer_satellite_features(df)

    # Step 6: Terrain features.
    df = engineer_terrain_features(df)

    # Step 7: Calendar features.
    df = engineer_temporal_features(df)

    # Step 8: Spatial features.
    df = engineer_spatial_features(df)

    # Step 9: Historical groundwater features.
    df = engineer_groundwater_history(df)

    # Step 10: Missingness indicators.
    df = add_missingness_features(df)

    # Step 11: Generate reports.
    generate_analysis_reports(df)

    # Step 12: Validate and save.
    df = save_final_dataset(df)

    print_section(
        "FEATURE ENGINEERING COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":

    warnings.filterwarnings(
        "ignore",
        category=RuntimeWarning
    )

    main()
