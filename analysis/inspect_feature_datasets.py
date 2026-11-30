
from pathlib import Path
import pandas as pd

# ============================================================
# DATASET PATHS
# ============================================================

DATASETS = {
    "GROUNDWATER": [
        Path("data/processed/groundwater2025.csv")
    ],
    "DEM": [
        Path("data/processed/dem_features.csv")
    ],
    "SATELLITE": [
        Path("data/processed/satellite_features.csv")
    ]
}

RAINFALL_DIR = Path("data/processed/rainfall")


# ============================================================
# INSPECTION FUNCTION
# ============================================================

def inspect_csv(name, file):

    print("\n" + "=" * 75)
    print(name)
    print("FILE:", file)
    print("=" * 75)

    if not file.exists():
        print("FILE NOT FOUND")
        return

    print(
        "File size:",
        round(file.stat().st_size / (1024 ** 2), 2),
        "MB"
    )

    # Read only the header and first five rows.
    df = pd.read_csv(file, nrows=5)

    print("\nCOLUMNS:")
    print(df.columns.tolist())

    print("\nDATA TYPES:")
    print(df.dtypes.to_string())

    print("\nFIRST FIVE ROWS:")
    print(df.to_string(index=False))


# ============================================================
# INSPECT GROUNDWATER, DEM AND SATELLITE
# ============================================================

for name, files in DATASETS.items():

    for file in files:
        inspect_csv(name, file)


# ============================================================
# INSPECT MONTHLY RAINFALL FILES
# ============================================================

print("\n" + "=" * 75)
print("RAINFALL DATASETS")
print("=" * 75)

if not RAINFALL_DIR.exists():

    print("Rainfall directory not found:", RAINFALL_DIR)

else:

    rainfall_files = sorted(
        RAINFALL_DIR.glob("*/rainfall.csv")
    )

    print("Monthly files found:", len(rainfall_files))

    for file in rainfall_files:
        inspect_csv(
            f"RAINFALL - {file.parent.name}",
            file
        )

print("\n" + "=" * 75)
print("SCHEMA INSPECTION COMPLETED")
print("=" * 75)
